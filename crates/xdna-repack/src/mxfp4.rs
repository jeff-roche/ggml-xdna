//! Streaming, parallelized GGUF `MXFP4` -> zero-overhead `MXFP4_XDNA2` (`Mxfp4Xdna2SuperBlock`,
//! 4.250 bpw) weight repacker and exact range unpacker with zero RAM duplication
//! (`madvise(..., MADV_DONTNEED)`).

use q4_xdna2_abi::{
    qweight_byte_offset, tiles_n, Mxfp4Xdna2SuperBlock, MXFP4_XDNA2_TILE_K,
    Q4_XDNA2_QWEIGHTS_BYTES, Q4_XDNA2_TILE_N,
};
use rayon::prelude::*;

use crate::{cache_flush::CacheFlush, madvise_dontneed, RepackError, Result};

/// GGUF `block_mxfp4` element count (32 elements per E8M0 scale).
pub const MXFP4_BLOCK_SIZE: usize = 32;
/// GGUF `block_mxfp4` byte size (1-byte E8M0 scale `e` + 16-byte packed nibbles `qs`).
pub const MXFP4_BLOCK_BYTES: usize = 17;

/// Number of `64x256` super-blocks along `k`.
#[inline]
pub const fn superblocks_k(k: usize) -> usize {
    k / MXFP4_XDNA2_TILE_K
}

/// Total number of `Mxfp4Xdna2SuperBlock` entries for a `[n, k]` weight matrix.
#[inline]
pub const fn superblock_count(n: usize, k: usize) -> usize {
    tiles_n(n) * superblocks_k(k)
}

#[inline]
fn repack_subgroup_nibbles(
    qweights: &mut [u8],
    quarter: usize,
    sub_group: usize,
    row: usize,
    qs: &[u8],
) {
    let base = quarter * Q4_XDNA2_QWEIGHTS_BYTES;
    let k_off = sub_group * MXFP4_BLOCK_SIZE;
    for (pair, bytes) in qs.as_chunks::<2>().0.iter().enumerate() {
        let col = k_off + pair * 2;
        qweights[base + qweight_byte_offset(row, col)] = (bytes[0] & 0x0F) | (bytes[1] << 4);
        qweights[base + qweight_byte_offset(row, col + 16)] = (bytes[0] >> 4) | (bytes[1] & 0xF0);
    }
}

/// Repacks a GGUF `MXFP4` weight matrix `[n, k]` into `Mxfp4Xdna2SuperBlock` (4.250 bpw).
///
/// Raw E8M0 scale bytes (including `e >= 253`) are preserved verbatim so `unpack_xdna2_to_mxfp4`
/// is 100% byte-exact; the AIE2P kernel checks `max(e) < 253` and writes the NaN sentinel for
/// Vulkan fallback on extreme/NaN E8M0 scales.
pub fn repack_mxfp4_to_xdna2(
    src: &[u8],
    dst: &mut [Mxfp4Xdna2SuperBlock],
    n: usize,
    k: usize,
) -> Result<()> {
    repack_mxfp4_inner(src, dst, n, k, None)
}

fn repack_mxfp4_inner(
    src: &[u8],
    dst: &mut [Mxfp4Xdna2SuperBlock],
    n: usize,
    k: usize,
    flush: Option<CacheFlush>,
) -> Result<()> {
    if !k.is_multiple_of(MXFP4_XDNA2_TILE_K) {
        return Err(RepackError::InvalidK {
            fmt: "MXFP4_XDNA2",
            k,
            block_size: MXFP4_XDNA2_TILE_K,
        });
    }
    let blocks_per_row = k / MXFP4_BLOCK_SIZE;
    let row_bytes = blocks_per_row * MXFP4_BLOCK_BYTES;
    let need_src = n * row_bytes;
    if src.len() < need_src {
        return Err(RepackError::SourceTooSmall {
            got: src.len(),
            need: need_src,
        });
    }
    let nt = tiles_n(n);
    let sbs_per_row = superblocks_k(k);
    let need_sbs = nt * sbs_per_row;
    if dst.len() < need_sbs {
        return Err(RepackError::DestTooSmall {
            got: dst.len(),
            need: need_sbs,
        });
    }

    dst[..need_sbs]
        .par_chunks_mut(sbs_per_row)
        .enumerate()
        .for_each(|(tn, row_sbs)| {
            let n_base = tn * Q4_XDNA2_TILE_N;
            let n_valid = (n - n_base).min(Q4_XDNA2_TILE_N);

            for (sb_idx, dst_sb) in row_sbs.iter_mut().enumerate() {
                let mut sb = Mxfp4Xdna2SuperBlock::zeroed();
                let blk_base = sb_idx * 8;
                for local_n in 0..n_valid {
                    let row_src = &src[(n_base + local_n) * row_bytes..];
                    for g in 0..8 {
                        let blk = &row_src[(blk_base + g) * MXFP4_BLOCK_BYTES..];
                        sb.set_scale(local_n, g, blk[0]);
                        repack_subgroup_nibbles(
                            &mut sb.qweights,
                            g / 2,
                            g % 2,
                            local_n,
                            &blk[1..17],
                        );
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
    sbs: &[Mxfp4Xdna2SuperBlock],
    blocks_per_row: usize,
    block_index: usize,
) -> [u8; MXFP4_BLOCK_BYTES] {
    let row = block_index / blocks_per_row;
    let blk_in_row = block_index % blocks_per_row;
    let sbs_per_row = blocks_per_row / 8;
    let sb_idx = blk_in_row / 8;
    let g = blk_in_row % 8;
    let tn = row / Q4_XDNA2_TILE_N;
    let local_n = row % Q4_XDNA2_TILE_N;
    let sb = &sbs[tn * sbs_per_row + sb_idx];

    let mut blk = [0u8; MXFP4_BLOCK_BYTES];
    blk[0] = sb.get_scale(local_n, g);
    let k_base = g * MXFP4_BLOCK_SIZE;
    for i in 0..16 {
        let lo = sb.get_q(local_n, k_base + i);
        let hi = sb.get_q(local_n, k_base + 16 + i);
        blk[1 + i] = lo | (hi << 4);
    }
    blk
}

/// Unpacks `Mxfp4Xdna2SuperBlock` back into GGUF `MXFP4` format (byte-exact).
pub fn unpack_xdna2_to_mxfp4(
    sbs: &[Mxfp4Xdna2SuperBlock],
    dst: &mut [u8],
    n: usize,
    k: usize,
) -> Result<()> {
    if !k.is_multiple_of(MXFP4_XDNA2_TILE_K) {
        return Err(RepackError::InvalidK {
            fmt: "MXFP4_XDNA2",
            k,
            block_size: MXFP4_XDNA2_TILE_K,
        });
    }
    let blocks_per_row = k / MXFP4_BLOCK_SIZE;
    let row_bytes = blocks_per_row * MXFP4_BLOCK_BYTES;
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
            for b in 0..blocks_per_row {
                let blk = unpack_block(sbs, blocks_per_row, row * blocks_per_row + b);
                dst_row[b * MXFP4_BLOCK_BYTES..(b + 1) * MXFP4_BLOCK_BYTES].copy_from_slice(&blk);
            }
        });
    Ok(())
}

/// C ABI entry point to repack `MXFP4` tensors directly into shared `Mxfp4Xdna2SuperBlock` slabs
/// (4.250 bpw), flush CPU cachelines, and release source GGUF mmap pages.
///
/// # Safety
/// `src` must be valid for `src_len` bytes, `dst` for `dst_superblocks` super-blocks, and
/// `flushed` must point to a writable bool. Regions must not overlap.
#[no_mangle]
pub unsafe extern "C" fn xdna_repack_shared_mxfp4_to_xdna2(
    src: *const u8,
    src_len: usize,
    dst: *mut Mxfp4Xdna2SuperBlock,
    dst_superblocks: usize,
    n: usize,
    k: usize,
    flushed: *mut bool,
) -> bool {
    if src.is_null() || dst.is_null() || flushed.is_null() || !k.is_multiple_of(MXFP4_XDNA2_TILE_K)
    {
        return false;
    }
    let need = superblock_count(n, k);
    if dst_superblocks < need {
        return false;
    }
    let flush = CacheFlush::detect();
    let src_slice = core::slice::from_raw_parts(src, src_len);
    let dst_slice = core::slice::from_raw_parts_mut(dst, need);
    let ok = repack_mxfp4_inner(src_slice, dst_slice, n, k, flush).is_ok();
    if ok {
        madvise_dontneed(src, src_len);
        if let Some(flush) = flush {
            flush.finish();
        }
    }
    *flushed = ok && flush.is_some();
    ok
}

/// Reconstructs an arbitrary byte range of the original `MXFP4` tensor without a second copy.
///
/// # Safety
/// Both ranges must be valid and non-overlapping, and `src` must be aligned to
/// `Mxfp4Xdna2SuperBlock`.
#[no_mangle]
pub unsafe extern "C" fn xdna_unpack_xdna2_to_mxfp4(
    src: *const Mxfp4Xdna2SuperBlock,
    output: *mut u8,
    n: usize,
    k: usize,
    mut offset: usize,
    mut bytes: usize,
) -> bool {
    if src.is_null() || output.is_null() || !k.is_multiple_of(MXFP4_XDNA2_TILE_K) {
        return false;
    }
    let blocks_per_row = k / MXFP4_BLOCK_SIZE;
    let Some(total_bytes) = n
        .checked_mul(blocks_per_row)
        .and_then(|b| b.checked_mul(MXFP4_BLOCK_BYTES))
    else {
        return false;
    };
    if offset > total_bytes || bytes > total_bytes - offset {
        return false;
    }
    let sbs = core::slice::from_raw_parts(src, superblock_count(n, k));
    let mut written = 0;
    while bytes != 0 {
        let blk = unpack_block(sbs, blocks_per_row, offset / MXFP4_BLOCK_BYTES);
        let start = offset % MXFP4_BLOCK_BYTES;
        let count = bytes.min(MXFP4_BLOCK_BYTES - start);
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
    use q4_xdna2_abi::{mxfp4_e8m0_to_fp32_half, MXFP4_KVALUES};

    fn make_synthetic_mxfp4(n: usize, k: usize) -> Vec<u8> {
        let blocks_per_row = k / MXFP4_BLOCK_SIZE;
        let row_bytes = blocks_per_row * MXFP4_BLOCK_BYTES;
        let mut buf = vec![0u8; n * row_bytes];
        // Exercise subnormals (0, 1), normal scales around 120..136, and high edge 252.
        let scales = [0u8, 1, 118, 124, 127, 128, 131, 136, 252];
        for r in 0..n {
            for b in 0..blocks_per_row {
                let blk = &mut buf[r * row_bytes + b * MXFP4_BLOCK_BYTES..];
                blk[0] = scales[(r * 3 + b * 5) % scales.len()];
                for i in 0..16 {
                    let lo = ((r * 7 + b * 11 + i) % 16) as u8;
                    let hi = ((r * 13 + b * 3 + i * 5 + 1) % 16) as u8;
                    blk[1 + i] = lo | (hi << 4);
                }
            }
        }
        buf
    }

    fn ref_dequant_mxfp4(src: &[u8], n: usize, k: usize) -> Vec<f32> {
        let blocks_per_row = k / MXFP4_BLOCK_SIZE;
        let row_bytes = blocks_per_row * MXFP4_BLOCK_BYTES;
        let mut out = vec![0.0f32; n * k];
        for r in 0..n {
            for b in 0..blocks_per_row {
                let blk = &src[r * row_bytes + b * MXFP4_BLOCK_BYTES..];
                let d = mxfp4_e8m0_to_fp32_half(blk[0]);
                for j in 0..16 {
                    let x0 = MXFP4_KVALUES[usize::from(blk[1 + j] & 0x0F)];
                    let x1 = MXFP4_KVALUES[usize::from(blk[1 + j] >> 4)];
                    out[r * k + b * 32 + j] = f32::from(x0) * d;
                    out[r * k + b * 32 + j + 16] = f32::from(x1) * d;
                }
            }
        }
        out
    }

    #[test]
    fn mxfp4_roundtrip_byte_exact_and_fp32_exact() {
        for &(n, k) in &[(70, 256), (512, 2048), (1024, 5120)] {
            let src = make_synthetic_mxfp4(n, k);
            let mut sbs = vec![Mxfp4Xdna2SuperBlock::zeroed(); superblock_count(n, k)];
            repack_mxfp4_to_xdna2(&src, &mut sbs, n, k).unwrap();

            // Byte-exact full unpack.
            let mut round_trip = vec![0u8; src.len()];
            unpack_xdna2_to_mxfp4(&sbs, &mut round_trip, n, k).unwrap();
            assert_eq!(round_trip, src, "full unpack mismatch for {n}x{k}");

            // Byte-exact arbitrary sub-range unpack (crossing 17-byte block boundaries).
            let sub_off = 23usize.min(src.len());
            let sub_len = 517usize.min(src.len() - sub_off);
            let mut sub = vec![0u8; sub_len];
            assert!(unsafe {
                xdna_unpack_xdna2_to_mxfp4(sbs.as_ptr(), sub.as_mut_ptr(), n, k, sub_off, sub_len)
            });
            assert_eq!(sub.as_slice(), &src[sub_off..sub_off + sub_len]);

            // Bit-exact FP32 dequantization (max_abs_diff == 0.0).
            let expected = ref_dequant_mxfp4(&src, n, k);
            let sbs_per_row = superblocks_k(k);
            let mut max_err = 0.0f32;
            for r in 0..n {
                let tn = r / Q4_XDNA2_TILE_N;
                let local_n = r % Q4_XDNA2_TILE_N;
                for c in 0..k {
                    let sb = &sbs[tn * sbs_per_row + c / MXFP4_XDNA2_TILE_K];
                    let got = sb.dequantize_elem(local_n, c % MXFP4_XDNA2_TILE_K);
                    max_err = max_err.max((got - expected[r * k + c]).abs());
                }
            }
            assert_eq!(max_err, 0.0, "FP32 mismatch for {n}x{k}: max_err={max_err}");
        }
    }
}
