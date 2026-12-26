//! Streaming, parallelized GGUF (`Q4_0` / `Q4_K`) -> `Q4_XDNA2` weight repacker
//! with zero RAM duplication (`madvise(..., MADV_DONTNEED)`) and optional `.q4x` disk cache.

pub mod bfp16;
pub mod cache;
mod cache_flush;
pub mod mxfp4;
pub mod q2;
pub mod q4v3;

use q4_xdna2_abi::{
    group_index, qweight_byte_offset, tile_count, tiles_k, tiles_n, Q4Xdna2Tile, Q4_XDNA2_TILE_K,
    Q4_XDNA2_TILE_N,
};
use rayon::prelude::*;
use thiserror::Error;

/// GGUF `block_q4_0` byte size (2-byte f16 scale + 16-byte nibbles = 32 elements).
pub const Q4_0_BLOCK_SIZE: usize = 32;
pub const Q4_0_BLOCK_BYTES: usize = 18;

/// GGUF `block_q4_K` byte size (2-byte d + 2-byte dmin + 12-byte scales + 128-byte qs = 256 elements).
pub const Q4_K_BLOCK_SIZE: usize = 256;
pub const Q4_K_BLOCK_BYTES: usize = 144;

#[derive(Debug, Error)]
pub enum RepackError {
    #[error("K={k} must be a multiple of {block_size} for {fmt}")]
    InvalidK {
        fmt: &'static str,
        k: usize,
        block_size: usize,
    },
    #[error("source slice too small: got {got} bytes, need {need} bytes")]
    SourceTooSmall { got: usize, need: usize },
    #[error("destination tile slice too small: got {got} tiles, need {need} tiles")]
    DestTooSmall { got: usize, need: usize },
}

pub type Result<T> = std::result::Result<T, RepackError>;

use std::sync::Mutex;

static FILE_BACKED_VMAS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

fn refresh_file_backed_vmas(vmas: &mut Vec<(usize, usize)>) {
    vmas.clear();
    let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else {
        return;
    };
    for line in maps.lines() {
        // Format: start-end perms offset dev inode pathname
        let mut parts = line.split_whitespace();
        let Some(range) = parts.next() else { continue };
        let Some(perms) = parts.next() else { continue };
        let _offset = parts.next();
        let _dev = parts.next();
        let Some(inode_str) = parts.next() else {
            continue;
        };
        let inode: u64 = inode_str.parse().unwrap_or(0);
        // Only drop pages from read-only file-backed mappings (e.g. mmap'd GGUF files).
        // Never call MADV_DONTNEED on anonymous heap memory (which zeroes the caller's buffer).
        if inode == 0 || perms.as_bytes().get(1) == Some(&b'w') {
            continue;
        }
        if let Some((s, e)) = range.split_once('-') {
            if let (Ok(start), Ok(end)) =
                (usize::from_str_radix(s, 16), usize::from_str_radix(e, 16))
            {
                vmas.push((start, end));
            }
        }
    }
}

fn is_file_backed_readonly(start: usize, end: usize) -> bool {
    let Ok(mut vmas) = FILE_BACKED_VMAS.lock() else {
        return false;
    };
    if vmas.iter().any(|&(vs, ve)| start >= vs && end <= ve) {
        return true;
    }
    refresh_file_backed_vmas(&mut vmas);
    vmas.iter().any(|&(vs, ve)| start >= vs && end <= ve)
}

/// Immediately releases page-aligned mmap pages of the source GGUF tensor back to the OS
/// so GGUF and repacked `Q4_XDNA2` weights are never simultaneously resident in RAM.
///
/// Only drops pages belonging to read-only file-backed mappings (mmap'd GGUF files) so
/// anonymous heap buffers (e.g. unit tests / `test-backend-ops`) are never destructively zeroed.
///
/// # Safety
/// `ptr` must point to a valid memory mapping of at least `len` bytes (or be null/len==0).
pub unsafe fn madvise_dontneed(ptr: *const u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    let page_size = libc::sysconf(libc::_SC_PAGESIZE);
    if page_size <= 0 {
        return;
    }
    let page_size = page_size as usize;
    let start = ptr as usize;
    let end = start.saturating_add(len);
    let aligned_start = (start + page_size - 1) & !(page_size - 1);
    let aligned_end = end & !(page_size - 1);
    if aligned_end > aligned_start && is_file_backed_readonly(aligned_start, aligned_end) {
        let _ = libc::madvise(
            aligned_start as *mut libc::c_void,
            aligned_end - aligned_start,
            libc::MADV_DONTNEED,
        );
    }
}

/// Unpacks 6-bit `(scale, min)` for sub-block `j` (`0..8`) from GGUF `block_q4_K::scales[12]`.
#[inline]
pub fn get_scale_min_k4(j: usize, q: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

// GGUF puts the two halves of a row in the low and high nibbles, respectively.
// The shared tile stores adjacent weights together.
fn repack_nibble_pairs(tile: &mut Q4Xdna2Tile, row: usize, k_base: usize, qs: &[u8]) {
    for (pair, bytes) in qs.as_chunks::<2>().0.iter().enumerate() {
        let col = k_base + pair * 2;
        tile.qweights[qweight_byte_offset(row, col)] = (bytes[0] & 0x0F) | (bytes[1] << 4);
        tile.qweights[qweight_byte_offset(row, col + qs.len())] =
            (bytes[0] >> 4) | (bytes[1] & 0xF0);
    }
}

/// Repacks a GGUF `Q4_0` weight matrix `[n, k]` into `Q4Xdna2Tile` super-tiles in parallel.
///
/// Trailing rows/columns when `n % 64 != 0` or `k % 64 != 0` are zero-padded.
pub fn repack_q4_0_to_xdna2(src: &[u8], dst: &mut [Q4Xdna2Tile], n: usize, k: usize) -> Result<()> {
    repack_q4_0(src, dst, n, k, None)
}

fn repack_q4_0(
    src: &[u8],
    dst: &mut [Q4Xdna2Tile],
    n: usize,
    k: usize,
    flush: Option<cache_flush::CacheFlush>,
) -> Result<()> {
    if !k.is_multiple_of(Q4_0_BLOCK_SIZE) {
        return Err(RepackError::InvalidK {
            fmt: "Q4_0",
            k,
            block_size: Q4_0_BLOCK_SIZE,
        });
    }
    let blocks_per_row = k / Q4_0_BLOCK_SIZE;
    let row_bytes = blocks_per_row * Q4_0_BLOCK_BYTES;
    let need_src = n * row_bytes;
    if src.len() < need_src {
        return Err(RepackError::SourceTooSmall {
            got: src.len(),
            need: need_src,
        });
    }
    let nt = tiles_n(n);
    let kt = tiles_k(k);
    let need_tiles = nt * kt;
    if dst.len() < need_tiles {
        return Err(RepackError::DestTooSmall {
            got: dst.len(),
            need: need_tiles,
        });
    }

    dst[..need_tiles]
        .par_chunks_mut(kt)
        .enumerate()
        .for_each(|(tn, row_tiles)| {
            let n_base = tn * Q4_XDNA2_TILE_N;
            let n_valid = (n - n_base).min(Q4_XDNA2_TILE_N);

            for (tk, dst_tile) in row_tiles.iter_mut().enumerate() {
                // Assemble one tile in cached stack memory, then write the shared slab sequentially.
                let mut tile = Q4Xdna2Tile::zeroed();
                let k_base = tk * Q4_XDNA2_TILE_K;

                for local_n in 0..n_valid {
                    let row_src = &src[(n_base + local_n) * row_bytes..];

                    // Up to 2 Q4_0 blocks (32 elements each) per 64-wide K tile.
                    for g_k in 0..2 {
                        let elem_k = k_base + g_k * Q4_0_BLOCK_SIZE;
                        if elem_k >= k {
                            break;
                        }
                        let blk_idx = elem_k / Q4_0_BLOCK_SIZE;
                        let blk = &row_src[blk_idx * Q4_0_BLOCK_BYTES..];

                        let d_bits = u16::from_le_bytes([blk[0], blk[1]]);
                        tile.set_q4_0_scale(local_n, g_k, d_bits);

                        repack_nibble_pairs(&mut tile, local_n, g_k * Q4_0_BLOCK_SIZE, &blk[2..18]);
                    }
                }
                *dst_tile = tile;
                if let Some(flush) = flush {
                    flush.tile(dst_tile);
                }
            }
        });

    Ok(())
}

/// Repacks a GGUF `Q4_K` weight matrix `[n, k]` into `Q4Xdna2Tile` super-tiles in parallel.
///
/// Trailing rows when `n % 64 != 0` are zero-padded.
pub fn repack_q4_k_to_xdna2(src: &[u8], dst: &mut [Q4Xdna2Tile], n: usize, k: usize) -> Result<()> {
    repack_q4_k(src, dst, n, k, None)
}

fn repack_q4_k(
    src: &[u8],
    dst: &mut [Q4Xdna2Tile],
    n: usize,
    k: usize,
    flush: Option<cache_flush::CacheFlush>,
) -> Result<()> {
    if !k.is_multiple_of(Q4_K_BLOCK_SIZE) {
        return Err(RepackError::InvalidK {
            fmt: "Q4_K",
            k,
            block_size: Q4_K_BLOCK_SIZE,
        });
    }
    let blocks_per_row = k / Q4_K_BLOCK_SIZE;
    let row_bytes = blocks_per_row * Q4_K_BLOCK_BYTES;
    let need_src = n * row_bytes;
    if src.len() < need_src {
        return Err(RepackError::SourceTooSmall {
            got: src.len(),
            need: need_src,
        });
    }
    let nt = tiles_n(n);
    let kt = tiles_k(k);
    let need_tiles = nt * kt;
    if dst.len() < need_tiles {
        return Err(RepackError::DestTooSmall {
            got: dst.len(),
            need: need_tiles,
        });
    }

    dst[..need_tiles]
        .par_chunks_mut(kt)
        .enumerate()
        .for_each(|(tn, row_tiles)| {
            let n_base = tn * Q4_XDNA2_TILE_N;
            let n_valid = (n - n_base).min(Q4_XDNA2_TILE_N);

            // Each Q4_K super-block has 256 elements = 4 consecutive 64-wide K tiles.
            for (tk, dst_tile) in row_tiles.iter_mut().enumerate() {
                let mut tile = Q4Xdna2Tile::zeroed();
                let sb_idx = tk / 4;
                let chunk_idx = tk % 4; // 0..4, each covers 64 elements (32 bytes of qs)

                for local_n in 0..n_valid {
                    let row_src = &src[(n_base + local_n) * row_bytes..];
                    let blk = &row_src[sb_idx * Q4_K_BLOCK_BYTES..];

                    let d = u16::from_le_bytes([blk[0], blk[1]]);
                    let dmin = u16::from_le_bytes([blk[2], blk[3]]);
                    let scales: &[u8; 12] = blk[4..16].try_into().unwrap();
                    let qs_chunk = &blk[16 + chunk_idx * 32..16 + (chunk_idx + 1) * 32];

                    let j0 = chunk_idx * 2;
                    let j1 = j0 + 1;
                    let (sc0, m0) = get_scale_min_k4(j0, scales);
                    let (sc1, m1) = get_scale_min_k4(j1, scales);

                    tile.set_q4_k_row(local_n, d, dmin, [sc0, sc1], [m0, m1]);

                    repack_nibble_pairs(&mut tile, local_n, 0, qs_chunk);
                }
                *dst_tile = tile;
                if let Some(flush) = flush {
                    flush.tile(dst_tile);
                }
            }
        });

    Ok(())
}

/// Packs 8 6-bit `(sc, m)` pairs into GGUF `block_q4_K::scales[12]`.
#[inline]
pub(crate) fn pack_scale_min_k4(sc: &[u8; 8], m: &[u8; 8]) -> [u8; 12] {
    let mut q = [0u8; 12];
    for j in 0..4 {
        q[j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
        q[j + 4] = (m[j] & 63) | ((m[j + 4] >> 4) << 6);
        q[j + 8] = (sc[j + 4] & 0x0F) | ((m[j + 4] & 0x0F) << 4);
    }
    q
}

/// Unpacks `Q4Xdna2Tile` super-tiles back into GGUF `Q4_0` format (bit-exact).
pub fn unpack_xdna2_to_q4_0(
    tiles: &[Q4Xdna2Tile],
    dst: &mut [u8],
    n: usize,
    k: usize,
) -> Result<()> {
    if !k.is_multiple_of(Q4_0_BLOCK_SIZE) {
        return Err(RepackError::InvalidK {
            fmt: "Q4_0",
            k,
            block_size: Q4_0_BLOCK_SIZE,
        });
    }
    let blocks_per_row = k / Q4_0_BLOCK_SIZE;
    let row_bytes = blocks_per_row * Q4_0_BLOCK_BYTES;
    if dst.len() < n * row_bytes {
        return Err(RepackError::SourceTooSmall {
            got: dst.len(),
            need: n * row_bytes,
        });
    }
    let kt = tiles_k(k);
    dst[..n * row_bytes]
        .par_chunks_mut(row_bytes)
        .enumerate()
        .for_each(|(row, dst_row)| {
            let tn = row / Q4_XDNA2_TILE_N;
            let local_n = row % Q4_XDNA2_TILE_N;
            for b in 0..blocks_per_row {
                let elem_k = b * Q4_0_BLOCK_SIZE;
                let tk = elem_k / Q4_XDNA2_TILE_K;
                let g_k = (elem_k % Q4_XDNA2_TILE_K) / Q4_0_BLOCK_SIZE;
                let tile = &tiles[tn * kt + tk];
                let d_bits = tile.scales[group_index(local_n, g_k)];
                let blk = &mut dst_row[b * Q4_0_BLOCK_BYTES..(b + 1) * Q4_0_BLOCK_BYTES];
                blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                let k_off = g_k * 32;
                for i in 0..16 {
                    let lo = tile.get_q(local_n, k_off + i);
                    let hi = tile.get_q(local_n, k_off + i + 16);
                    blk[2 + i] = lo | (hi << 4);
                }
            }
        });
    Ok(())
}

/// Unpacks `Q4Xdna2Tile` super-tiles back into GGUF `Q4_K` format (bit-exact).
pub fn unpack_xdna2_to_q4_k(
    tiles: &[Q4Xdna2Tile],
    dst: &mut [u8],
    n: usize,
    k: usize,
) -> Result<()> {
    if !k.is_multiple_of(Q4_K_BLOCK_SIZE) {
        return Err(RepackError::InvalidK {
            fmt: "Q4_K",
            k,
            block_size: Q4_K_BLOCK_SIZE,
        });
    }
    let blocks_per_row = k / Q4_K_BLOCK_SIZE;
    let row_bytes = blocks_per_row * Q4_K_BLOCK_BYTES;
    if dst.len() < n * row_bytes {
        return Err(RepackError::SourceTooSmall {
            got: dst.len(),
            need: n * row_bytes,
        });
    }
    let kt = tiles_k(k);
    dst[..n * row_bytes]
        .par_chunks_mut(row_bytes)
        .enumerate()
        .for_each(|(row, dst_row)| {
            let tn = row / Q4_XDNA2_TILE_N;
            let local_n = row % Q4_XDNA2_TILE_N;
            for sb in 0..blocks_per_row {
                let mut sc_vals = [0u8; 8];
                let mut mn_vals = [0u8; 8];
                let blk = &mut dst_row[sb * Q4_K_BLOCK_BYTES..(sb + 1) * Q4_K_BLOCK_BYTES];
                let block_tiles = &tiles[tn * kt + sb * 4..tn * kt + sb * 4 + 4];
                let group_start = group_index(local_n, 0);
                blk[0..2].copy_from_slice(&block_tiles[0].scales[group_start].to_le_bytes());
                blk[2..4].copy_from_slice(&block_tiles[0].scales[group_start + 1].to_le_bytes());
                for (chunk, tile) in block_tiles.iter().enumerate() {
                    for group in 0..2 {
                        let group_idx = chunk * 2 + group;
                        (sc_vals[group_idx], mn_vals[group_idx]) =
                            tile.q4_k_multipliers(local_n, group);
                    }
                    for i in 0..32 {
                        let lo = tile.get_q(local_n, i);
                        let hi = tile.get_q(local_n, 32 + i);
                        blk[16 + chunk * 32 + i] = lo | (hi << 4);
                    }
                }
                let packed = pack_scale_min_k4(&sc_vals, &mn_vals);
                blk[4..16].copy_from_slice(&packed);
            }
        });
    Ok(())
}

/// C ABI entry point to unpack `Q4_XDNA2` tiles back into GGUF `Q4_0` (for `get_tensor()`).
///
/// # Safety
/// Non-null pointers must reference valid, non-overlapping buffers of `src_tiles`
/// aligned tiles and `dst_len` writable bytes for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn xdna_unpack_xdna2_to_q4_0(
    src: *const Q4Xdna2Tile,
    src_tiles: usize,
    dst: *mut u8,
    dst_len: usize,
    n: usize,
    k: usize,
) -> bool {
    if src.is_null() || dst.is_null() || src_tiles < tile_count(n, k) {
        return false;
    }
    let src_slice = core::slice::from_raw_parts(src, src_tiles);
    let dst_slice = core::slice::from_raw_parts_mut(dst, dst_len);
    unpack_xdna2_to_q4_0(src_slice, dst_slice, n, k).is_ok()
}

/// C ABI entry point to unpack `Q4_XDNA2` tiles back into GGUF `Q4_K` (for `get_tensor()`).
///
/// # Safety
/// Non-null pointers must reference valid, non-overlapping buffers of `src_tiles`
/// aligned tiles and `dst_len` writable bytes for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn xdna_unpack_xdna2_to_q4_k(
    src: *const Q4Xdna2Tile,
    src_tiles: usize,
    dst: *mut u8,
    dst_len: usize,
    n: usize,
    k: usize,
) -> bool {
    if src.is_null() || dst.is_null() || src_tiles < tile_count(n, k) {
        return false;
    }
    let src_slice = core::slice::from_raw_parts(src, src_tiles);
    let dst_slice = core::slice::from_raw_parts_mut(dst, dst_len);
    unpack_xdna2_to_q4_k(src_slice, dst_slice, n, k).is_ok()
}

/// Dequantizes a `Q4_XDNA2` tiled matrix back to row-major `[n, k]` `f32` values.
pub fn dequantize_q4_xdna2(tiles: &[Q4Xdna2Tile], n: usize, k: usize) -> Vec<f32> {
    let kt = tiles_k(k);
    let mut out = vec![0.0f32; n * k];
    out.par_chunks_mut(k)
        .enumerate()
        .for_each(|(row, out_row)| {
            let tn = row / Q4_XDNA2_TILE_N;
            let local_n = row % Q4_XDNA2_TILE_N;
            for (col, out) in out_row.iter_mut().enumerate() {
                let tk = col / Q4_XDNA2_TILE_K;
                let local_k = col % Q4_XDNA2_TILE_K;
                *out = tiles[tn * kt + tk].dequantize_elem(local_n, local_k);
            }
        });
    out
}

/// C ABI entry point to repack `Q4_0` tensors directly
/// into `Vulkan_XDNA_Shared` slabs and optionally release source GGUF mmap pages.
///
/// # Safety
/// `src` must be valid for `src_len` bytes, and `dst` must be valid for `dst_tiles` tiles.
#[no_mangle]
pub unsafe extern "C" fn xdna_repack_q4_0_to_xdna2(
    src: *const u8,
    src_len: usize,
    dst: *mut Q4Xdna2Tile,
    dst_tiles: usize,
    n: usize,
    k: usize,
    release_src_pages: bool,
) -> bool {
    repack_ffi(
        src,
        src_len,
        dst,
        dst_tiles,
        n,
        k,
        false,
        release_src_pages,
        None,
    )
}

/// C ABI entry point to repack `Q4_K` tensors directly
/// into `Vulkan_XDNA_Shared` slabs and optionally release source GGUF mmap pages.
///
/// # Safety
/// `src` must be valid for `src_len` bytes, and `dst` must be valid for `dst_tiles` tiles.
#[no_mangle]
pub unsafe extern "C" fn xdna_repack_q4_k_to_xdna2(
    src: *const u8,
    src_len: usize,
    dst: *mut Q4Xdna2Tile,
    dst_tiles: usize,
    n: usize,
    k: usize,
    release_src_pages: bool,
) -> bool {
    repack_ffi(
        src,
        src_len,
        dst,
        dst_tiles,
        n,
        k,
        true,
        release_src_pages,
        None,
    )
}

/// Repacks shared Vulkan weights and reports whether the repacked bytes have
/// been flushed to memory. `is_q4_k` selects Q4_K; false selects Q4_0.
///
/// # Safety
/// `src` must be valid for `src_len` bytes, `dst` for `dst_tiles` tiles, and
/// `flushed` must point to a writable bool. The regions must not overlap.
#[no_mangle]
pub unsafe extern "C" fn xdna_repack_shared_q4_to_xdna2(
    src: *const u8,
    src_len: usize,
    dst: *mut Q4Xdna2Tile,
    dst_tiles: usize,
    n: usize,
    k: usize,
    is_q4_k: bool,
    flushed: *mut bool,
) -> bool {
    let flush = cache_flush::CacheFlush::detect();
    let ok = repack_ffi(src, src_len, dst, dst_tiles, n, k, is_q4_k, true, flush);
    *flushed = ok && flush.is_some();
    ok
}

#[allow(clippy::too_many_arguments)]
unsafe fn repack_ffi(
    src: *const u8,
    src_len: usize,
    dst: *mut Q4Xdna2Tile,
    dst_tiles: usize,
    n: usize,
    k: usize,
    is_q4_k: bool,
    release_src_pages: bool,
    flush: Option<cache_flush::CacheFlush>,
) -> bool {
    let need = tile_count(n, k);
    if src.is_null() || dst.is_null() || dst_tiles < need {
        return false;
    }
    let src_slice = core::slice::from_raw_parts(src, src_len);
    let dst_slice = core::slice::from_raw_parts_mut(dst, need);

    let format = u32::from(is_q4_k);
    let repack = if is_q4_k { repack_q4_k } else { repack_q4_0 };
    let dir = cache::cache_enabled()
        .then(cache::default_cache_dir)
        .flatten();
    let ok = if let Some(dir) = dir {
        let fp = cache::tensor_fingerprint(format, n, k, src_slice);
        if cache::try_load_cached(&dir, format, n, k, fp, dst_slice) {
            if let Some(flush) = flush {
                dst_slice.par_iter().for_each(|tile| flush.tile(tile));
            }
            true
        } else {
            let ok = repack(src_slice, dst_slice, n, k, flush).is_ok();
            if ok {
                let _ = cache::save_cached(&dir, format, n, k, fp, dst_slice);
            }
            ok
        }
    } else {
        repack(src_slice, dst_slice, n, k, flush).is_ok()
    };

    if ok {
        if release_src_pages {
            madvise_dontneed(src, src_len);
        }
        if let Some(flush) = flush {
            flush.finish();
        }
    }
    ok
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use half::f16;

    fn ref_dequant_q4_0(src: &[u8], n: usize, k: usize) -> Vec<f32> {
        let blocks_per_row = k / Q4_0_BLOCK_SIZE;
        let row_bytes = blocks_per_row * Q4_0_BLOCK_BYTES;
        let mut out = vec![0.0f32; n * k];
        for r in 0..n {
            for b in 0..blocks_per_row {
                let blk = &src[r * row_bytes + b * Q4_0_BLOCK_BYTES..];
                let d = f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
                let qs = &blk[2..18];
                for i in 0..16 {
                    out[r * k + b * 32 + i] = ((qs[i] & 0x0F) as i32 - 8) as f32 * d;
                    out[r * k + b * 32 + i + 16] = (((qs[i] >> 4) & 0x0F) as i32 - 8) as f32 * d;
                }
            }
        }
        out
    }

    pub(crate) fn ref_dequant_q4_k(src: &[u8], n: usize, k: usize) -> Vec<f32> {
        let blocks_per_row = k / Q4_K_BLOCK_SIZE;
        let row_bytes = blocks_per_row * Q4_K_BLOCK_BYTES;
        let mut out = vec![0.0f32; n * k];
        for r in 0..n {
            for b in 0..blocks_per_row {
                let blk = &src[r * row_bytes + b * Q4_K_BLOCK_BYTES..];
                let d = f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
                let dmin = f16::from_bits(u16::from_le_bytes([blk[2], blk[3]])).to_f32();
                let scales: &[u8; 12] = blk[4..16].try_into().unwrap();
                let qs = &blk[16..144];
                for chunk in 0..4 {
                    let (sc0, m0) = get_scale_min_k4(chunk * 2, scales);
                    let (sc1, m1) = get_scale_min_k4(chunk * 2 + 1, scales);
                    let d1 = d * (sc0 as f32);
                    let m1_val = dmin * (m0 as f32);
                    let d2 = d * (sc1 as f32);
                    let m2_val = dmin * (m1 as f32);
                    for i in 0..32 {
                        let byte = qs[chunk * 32 + i];
                        out[r * k + b * 256 + chunk * 64 + i] =
                            d1 * ((byte & 0x0F) as f32) - m1_val;
                        out[r * k + b * 256 + chunk * 64 + 32 + i] =
                            d2 * (((byte >> 4) & 0x0F) as f32) - m2_val;
                    }
                }
            }
        }
        out
    }

    fn make_synthetic_q4_0(n: usize, k: usize) -> Vec<u8> {
        let blocks_per_row = k / Q4_0_BLOCK_SIZE;
        let row_bytes = blocks_per_row * Q4_0_BLOCK_BYTES;
        let mut buf = vec![0u8; n * row_bytes];
        let scales = [0x1409u16, 0x8801, 0x0001, 0x7BFF, 0xFBFF];
        for r in 0..n {
            for b in 0..blocks_per_row {
                let blk = &mut buf[r * row_bytes + b * Q4_0_BLOCK_BYTES..];
                let d = scales[(r + b) % scales.len()];
                blk[0..2].copy_from_slice(&d.to_le_bytes());
                for i in 0..16 {
                    let lo = ((r * 3 + b * 5 + i) % 16) as u8;
                    let hi = ((r * 7 + b * 11 + i + 3) % 16) as u8;
                    blk[2 + i] = lo | (hi << 4);
                }
            }
        }
        buf
    }

    pub(crate) fn make_synthetic_q4_k(n: usize, k: usize) -> Vec<u8> {
        let blocks_per_row = k / Q4_K_BLOCK_SIZE;
        let row_bytes = blocks_per_row * Q4_K_BLOCK_BYTES;
        let mut buf = vec![0u8; n * row_bytes];
        // The products of these factors and six-bit multipliers can round in binary16.
        let ds = [0x1409u16, 0x1801, 0x1C01, 0x1005];
        for r in 0..n {
            for b in 0..blocks_per_row {
                let blk = &mut buf[r * row_bytes + b * Q4_K_BLOCK_BYTES..];
                let d = ds[(r + b) % ds.len()];
                let dmin = ds[(r + b + 1) % ds.len()];
                blk[0..2].copy_from_slice(&d.to_le_bytes());
                blk[2..4].copy_from_slice(&dmin.to_le_bytes());
                for s in 0..12 {
                    blk[4 + s] = ((r * 13 + b * 17 + s * 29) % 251) as u8;
                }
                for i in 0..128 {
                    let lo = ((r + b * 3 + i) % 16) as u8;
                    let hi = ((r * 5 + b + i * 3) % 16) as u8;
                    blk[16 + i] = lo | (hi << 4);
                }
            }
        }
        buf
    }

    fn max_repack_error(
        tiles: &[Q4Xdna2Tile],
        src: &[u8],
        row_bytes: usize,
        k: usize,
        reference: fn(&[u8], usize, usize) -> Vec<f32>,
    ) -> f32 {
        let kt = tiles_k(k);
        src.par_chunks_exact(row_bytes)
            .enumerate()
            .map(|(row, row_src)| {
                let tn = row / Q4_XDNA2_TILE_N;
                let local_n = row % Q4_XDNA2_TILE_N;
                reference(row_src, 1, k)
                    .into_iter()
                    .enumerate()
                    .map(|(col, expected)| {
                        let tile = &tiles[tn * kt + col / Q4_XDNA2_TILE_K];
                        let got = tile.dequantize_elem(local_n, col % Q4_XDNA2_TILE_K);
                        (got - expected).abs()
                    })
                    .fold(0.0f32, f32::max)
            })
            .reduce(|| 0.0, f32::max)
    }

    #[test]
    fn test_q4_0_padding_and_transformer_shapes() {
        for &(n, k) in &[(70, 96), (4096, 4096), (14336, 4096)] {
            let src = make_synthetic_q4_0(n, k);
            let mut tiles = vec![Q4Xdna2Tile::zeroed(); tile_count(n, k)];
            repack_q4_0_to_xdna2(&src, &mut tiles, n, k).unwrap();
            let row_bytes = (k / Q4_0_BLOCK_SIZE) * Q4_0_BLOCK_BYTES;
            let max_err = max_repack_error(&tiles, &src, row_bytes, k, ref_dequant_q4_0);
            println!("Q4_0 {n}x{k} max_err={max_err}");
            assert!(max_err <= 1e-5, "Q4_0 ({n}x{k}) max_err={max_err}");
            let mut round_trip = vec![0; src.len()];
            unpack_xdna2_to_q4_0(&tiles, &mut round_trip, n, k).unwrap();
            assert_eq!(round_trip, src);

            let last_tile = tiles.last().unwrap();
            let valid_rows = (n - 1) % Q4_XDNA2_TILE_N + 1;
            let valid_cols = (k - 1) % Q4_XDNA2_TILE_K + 1;
            for local_n in 0..Q4_XDNA2_TILE_N {
                for local_k in 0..Q4_XDNA2_TILE_K {
                    if local_n >= valid_rows || local_k >= valid_cols {
                        assert_eq!(last_tile.dequantize_elem(local_n, local_k), 0.0);
                    }
                }
            }
        }
    }

    #[test]
    fn test_q4_0_repack_with_k_not_aligned_to_q4_k_blocks() {
        let (n, k) = (512, 192);
        let src = make_synthetic_q4_0(n, k);
        let mut tiles = vec![Q4Xdna2Tile::zeroed(); tile_count(n, k)];

        // Keep anonymous test data resident for the byte-for-byte comparison.
        assert!(unsafe {
            xdna_repack_q4_0_to_xdna2(
                src.as_ptr(),
                src.len(),
                tiles.as_mut_ptr(),
                tiles.len(),
                n,
                k,
                false,
            )
        });

        let mut round_trip = vec![0; src.len()];
        unpack_xdna2_to_q4_0(&tiles, &mut round_trip, n, k).unwrap();
        assert_eq!(round_trip, src);
        let row_bytes = k / Q4_0_BLOCK_SIZE * Q4_0_BLOCK_BYTES;
        assert_eq!(
            max_repack_error(&tiles, &src, row_bytes, k, ref_dequant_q4_0),
            0.0
        );
    }

    #[test]
    fn test_q4_k_non_aligned_and_transformer_shapes() {
        for &(n, k) in &[(70, 256), (4096, 4096), (14336, 4096)] {
            let src = make_synthetic_q4_k(n, k);
            let mut tiles = vec![Q4Xdna2Tile::zeroed(); tile_count(n, k)];
            repack_q4_k_to_xdna2(&src, &mut tiles, n, k).unwrap();

            let row_bytes = (k / Q4_K_BLOCK_SIZE) * Q4_K_BLOCK_BYTES;
            let max_err = max_repack_error(&tiles, &src, row_bytes, k, ref_dequant_q4_k);
            println!("Q4_K {n}x{k} max_err={max_err}");
            assert!(max_err <= 1e-5, "Q4_K ({n}x{k}) max_err={max_err}");
            let mut round_trip = vec![0; src.len()];
            unpack_xdna2_to_q4_k(&tiles, &mut round_trip, n, k).unwrap();
            assert_eq!(round_trip, src);
        }
    }

    #[test]
    fn test_q4_k_unpadded_expert_slices() {
        let experts = 3;
        for (k, n) in [(2048, 768), (768, 2048)] {
            let src = make_synthetic_q4_k(n * experts, k);
            let slice_tiles = tile_count(n, k);
            let mut tiles = vec![Q4Xdna2Tile::zeroed(); slice_tiles * experts];
            repack_q4_k_to_xdna2(&src, &mut tiles, n * experts, k).unwrap();

            let slice_bytes = src.len() / experts;
            let mut decoded = vec![0; slice_bytes];
            for (expert, (packed, original)) in tiles
                .chunks_exact(slice_tiles)
                .zip(src.chunks_exact(slice_bytes))
                .enumerate()
            {
                unpack_xdna2_to_q4_k(packed, &mut decoded, n, k).unwrap();
                assert!(
                    decoded.as_slice() == original,
                    "K={k} N={n} expert {expert}"
                );
            }
        }
    }
}
