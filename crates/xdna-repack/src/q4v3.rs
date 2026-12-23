//! Streaming, parallelized GGUF `Q4_K` -> compact `Q4_XDNA2` v3 (`Q4Xdna2SuperBlock`, 4.500 bpw)
//! weight repacker and exact range unpacker with zero RAM duplication (`madvise(..., MADV_DONTNEED)`).

use q4_xdna2_abi::{
    qweight_byte_offset, tiles_n, Q4Xdna2SuperBlock, Q4_XDNA2_QWEIGHTS_BYTES, Q4_XDNA2_TILE_N,
    Q4_XDNA2_V3_TILE_K,
};
use rayon::prelude::*;

use crate::{
    cache_flush::CacheFlush, get_scale_min_k4, madvise_dontneed, pack_scale_min_k4, RepackError,
    Result, Q4_K_BLOCK_BYTES, Q4_K_BLOCK_SIZE,
};

/// Number of `64x256` super-blocks along `k`.
#[inline]
pub const fn superblocks_k(k: usize) -> usize {
    k / Q4_XDNA2_V3_TILE_K
}

/// Total number of `Q4Xdna2SuperBlock` entries for a `[n, k]` weight matrix.
#[inline]
pub const fn superblock_count(n: usize, k: usize) -> usize {
    tiles_n(n) * superblocks_k(k)
}

fn repack_quarter_nibbles(qweights: &mut [u8], quarter: usize, row: usize, qs: &[u8]) {
    let base = quarter * Q4_XDNA2_QWEIGHTS_BYTES;
    for (pair, bytes) in qs.as_chunks::<2>().0.iter().enumerate() {
        let col = pair * 2;
        qweights[base + qweight_byte_offset(row, col)] = (bytes[0] & 0x0F) | (bytes[1] << 4);
        qweights[base + qweight_byte_offset(row, col + qs.len())] =
            (bytes[0] >> 4) | (bytes[1] & 0xF0);
    }
}

/// Repacks a GGUF `Q4_K` weight matrix `[n, k]` into compact `Q4Xdna2SuperBlock` (4.500 bpw).
pub fn repack_q4_k_to_v3(
    src: &[u8],
    dst: &mut [Q4Xdna2SuperBlock],
    n: usize,
    k: usize,
) -> Result<()> {
    repack_q4_k_v3_inner(src, dst, n, k, None)
}

fn repack_q4_k_v3_inner(
    src: &[u8],
    dst: &mut [Q4Xdna2SuperBlock],
    n: usize,
    k: usize,
    flush: Option<CacheFlush>,
) -> Result<()> {
    if !k.is_multiple_of(Q4_K_BLOCK_SIZE) {
        return Err(RepackError::InvalidK {
            fmt: "Q4_K_V3",
            k,
            block_size: Q4_K_BLOCK_SIZE,
        });
    }
    let blocks_per_row = superblocks_k(k);
    let row_bytes = blocks_per_row * Q4_K_BLOCK_BYTES;
    let need_src = n * row_bytes;
    if src.len() < need_src {
        return Err(RepackError::SourceTooSmall {
            got: src.len(),
            need: need_src,
        });
    }
    let nt = tiles_n(n);
    let need_sbs = nt * blocks_per_row;
    if dst.len() < need_sbs {
        return Err(RepackError::DestTooSmall {
            got: dst.len(),
            need: need_sbs,
        });
    }

    dst[..need_sbs]
        .par_chunks_mut(blocks_per_row)
        .enumerate()
        .for_each(|(tn, row_sbs)| {
            let n_base = tn * Q4_XDNA2_TILE_N;
            let n_valid = (n - n_base).min(Q4_XDNA2_TILE_N);

            for (sb_idx, dst_sb) in row_sbs.iter_mut().enumerate() {
                let mut sb = Q4Xdna2SuperBlock::zeroed();
                for local_n in 0..n_valid {
                    let row_src = &src[(n_base + local_n) * row_bytes..];
                    let blk = &row_src[sb_idx * Q4_K_BLOCK_BYTES..];

                    let d = u16::from_le_bytes([blk[0], blk[1]]);
                    let dmin = u16::from_le_bytes([blk[2], blk[3]]);
                    let scales: &[u8; 12] = blk[4..16].try_into().unwrap();

                    let mut sc = [0u8; 8];
                    let mut m = [0u8; 8];
                    for g in 0..8 {
                        (sc[g], m[g]) = get_scale_min_k4(g, scales);
                    }
                    sb.set_row_params(local_n, d, dmin, &sc, &m);

                    for quarter in 0..4 {
                        let qs_chunk = &blk[16 + quarter * 32..16 + (quarter + 1) * 32];
                        repack_quarter_nibbles(&mut sb.qweights, quarter, local_n, qs_chunk);
                    }
                }
                *dst_sb = sb;
                if let Some(flush) = flush {
                    flush.tile(dst_sb);
                }
            }
        });

    Ok(())
}

fn unpack_block(
    sbs: &[Q4Xdna2SuperBlock],
    blocks_per_row: usize,
    block_index: usize,
) -> [u8; Q4_K_BLOCK_BYTES] {
    let row = block_index / blocks_per_row;
    let sb_idx = block_index % blocks_per_row;
    let tn = row / Q4_XDNA2_TILE_N;
    let local_n = row % Q4_XDNA2_TILE_N;
    let sb = &sbs[tn * blocks_per_row + sb_idx];

    let mut blk = [0u8; Q4_K_BLOCK_BYTES];
    let (d, dmin) = sb.row_factors_bits(local_n);
    blk[0..2].copy_from_slice(&d.to_le_bytes());
    blk[2..4].copy_from_slice(&dmin.to_le_bytes());

    let mut sc_vals = [0u8; 8];
    let mut m_vals = [0u8; 8];
    for g in 0..8 {
        (sc_vals[g], m_vals[g]) = sb.row_group_multipliers(local_n, g);
    }
    blk[4..16].copy_from_slice(&pack_scale_min_k4(&sc_vals, &m_vals));

    for quarter in 0..4 {
        let k_base = quarter * 64;
        for i in 0..32 {
            let lo = sb.get_q(local_n, k_base + i);
            let hi = sb.get_q(local_n, k_base + 32 + i);
            blk[16 + quarter * 32 + i] = lo | (hi << 4);
        }
    }
    blk
}

/// Unpacks `Q4Xdna2SuperBlock` back into GGUF `Q4_K` format (bit-exact).
pub fn unpack_v3_to_q4_k(
    sbs: &[Q4Xdna2SuperBlock],
    dst: &mut [u8],
    n: usize,
    k: usize,
) -> Result<()> {
    if !k.is_multiple_of(Q4_K_BLOCK_SIZE) {
        return Err(RepackError::InvalidK {
            fmt: "Q4_K_V3",
            k,
            block_size: Q4_K_BLOCK_SIZE,
        });
    }
    let blocks_per_row = superblocks_k(k);
    let row_bytes = blocks_per_row * Q4_K_BLOCK_BYTES;
    if dst.len() < n * row_bytes {
        return Err(RepackError::SourceTooSmall {
            got: dst.len(),
            need: n * row_bytes,
        });
    }
    let need_sbs = superblock_count(n, k);
    if sbs.len() < need_sbs {
        return Err(RepackError::DestTooSmall {
            got: sbs.len(),
            need: need_sbs,
        });
    }
    dst[..n * row_bytes]
        .par_chunks_mut(row_bytes)
        .enumerate()
        .for_each(|(row, dst_row)| {
            for sb in 0..blocks_per_row {
                let blk = unpack_block(sbs, blocks_per_row, row * blocks_per_row + sb);
                dst_row[sb * Q4_K_BLOCK_BYTES..(sb + 1) * Q4_K_BLOCK_BYTES].copy_from_slice(&blk);
            }
        });
    Ok(())
}

/// C ABI entry point to repack `Q4_K` tensors directly into shared `Q4Xdna2SuperBlock` slabs
/// (4.500 bpw), flush CPU cachelines, and release source GGUF mmap pages.
///
/// # Safety
/// `src` must be valid for `src_len` bytes, `dst` for `dst_superblocks` super-blocks, and
/// `flushed` must point to a writable bool. Regions must not overlap.
#[no_mangle]
pub unsafe extern "C" fn xdna_repack_shared_q4_k_v3(
    src: *const u8,
    src_len: usize,
    dst: *mut Q4Xdna2SuperBlock,
    dst_superblocks: usize,
    n: usize,
    k: usize,
    flushed: *mut bool,
) -> bool {
    if src.is_null() || dst.is_null() || flushed.is_null() || !k.is_multiple_of(Q4_K_BLOCK_SIZE) {
        return false;
    }
    let need = superblock_count(n, k);
    if dst_superblocks < need {
        return false;
    }
    let flush = CacheFlush::detect();
    let src_slice = core::slice::from_raw_parts(src, src_len);
    let dst_slice = core::slice::from_raw_parts_mut(dst, need);
    let ok = repack_q4_k_v3_inner(src_slice, dst_slice, n, k, flush).is_ok();
    if ok {
        madvise_dontneed(src, src_len);
        if let Some(flush) = flush {
            flush.finish();
        }
    }
    *flushed = ok && flush.is_some();
    ok
}

/// Reconstructs an arbitrary byte range of the original `Q4_K` tensor without a second copy.
///
/// # Safety
/// Both ranges must be valid and non-overlapping, and `src` must be aligned to `Q4Xdna2SuperBlock`.
#[no_mangle]
pub unsafe extern "C" fn xdna_unpack_q4_k_v3_range(
    src: *const Q4Xdna2SuperBlock,
    output: *mut u8,
    n: usize,
    k: usize,
    mut offset: usize,
    mut bytes: usize,
) -> bool {
    if src.is_null() || output.is_null() || !k.is_multiple_of(Q4_K_BLOCK_SIZE) {
        return false;
    }
    let blocks_per_row = superblocks_k(k);
    let Some(total_bytes) = n
        .checked_mul(blocks_per_row)
        .and_then(|b| b.checked_mul(Q4_K_BLOCK_BYTES))
    else {
        return false;
    };
    if offset > total_bytes || bytes > total_bytes - offset {
        return false;
    }
    let sbs = core::slice::from_raw_parts(src, superblock_count(n, k));
    let mut written = 0;
    while bytes != 0 {
        let blk = unpack_block(sbs, blocks_per_row, offset / Q4_K_BLOCK_BYTES);
        let start = offset % Q4_K_BLOCK_BYTES;
        let count = bytes.min(Q4_K_BLOCK_BYTES - start);
        core::ptr::copy_nonoverlapping(blk[start..].as_ptr(), output.add(written), count);
        offset += count;
        written += count;
        bytes -= count;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{make_synthetic_q4_k, ref_dequant_q4_k};

    #[test]
    fn q4_k_v3_roundtrip_byte_exact_and_fp32_exact() {
        for &(n, k) in &[(70, 256), (512, 2048), (1024, 5120)] {
            let src = make_synthetic_q4_k(n, k);
            let mut sbs = vec![Q4Xdna2SuperBlock::zeroed(); superblock_count(n, k)];
            repack_q4_k_to_v3(&src, &mut sbs, n, k).unwrap();

            // Verify byte-exact GGUF Q4_K recovery (full + partial range).
            let mut round_trip = vec![0u8; src.len()];
            unpack_v3_to_q4_k(&sbs, &mut round_trip, n, k).unwrap();
            assert_eq!(round_trip, src, "full unpack mismatch for {n}x{k}");

            let sub_off = 37usize.min(src.len());
            let sub_len = 513usize.min(src.len() - sub_off);
            let mut sub = vec![0u8; sub_len];
            assert!(unsafe {
                xdna_unpack_q4_k_v3_range(sbs.as_ptr(), sub.as_mut_ptr(), n, k, sub_off, sub_len)
            });
            assert_eq!(sub.as_slice(), &src[sub_off..sub_off + sub_len]);

            // Verify bit-exact FP32 dequantization (cosine 1.000000000, max_err == 0.0).
            let expected = ref_dequant_q4_k(&src, n, k);
            let blocks_per_row = superblocks_k(k);
            let mut max_err = 0.0f32;
            for r in 0..n {
                let tn = r / Q4_XDNA2_TILE_N;
                let local_n = r % Q4_XDNA2_TILE_N;
                for c in 0..k {
                    let sb = &sbs[tn * blocks_per_row + c / Q4_XDNA2_V3_TILE_K];
                    let got = sb.dequantize_elem(local_n, c % Q4_XDNA2_V3_TILE_K);
                    max_err = max_err.max((got - expected[r * k + c]).abs());
                }
            }
            assert_eq!(max_err, 0.0, "FP32 mismatch for {n}x{k}: max_err={max_err}");
        }
    }
}
