//! Stream higher-precision GGUF blocks into native AIE2P BFP16 weights.

use crate::{cache_flush::CacheFlush, get_scale_min_k4, madvise_dontneed};
use half::f16;
use q4_xdna2_abi::{Bfp16Xdna2Tile, Q4Xdna2Bfp16Block, Q4_XDNA2_TILE_K, Q4_XDNA2_TILE_N};
use rayon::prelude::*;
use thiserror::Error;

#[derive(Clone, Copy, Debug)]
pub enum SourceQuant {
    Q8_0,
    Q6K,
    Q5K,
    Q4_1,
}

impl SourceQuant {
    fn block(self) -> (usize, usize) {
        match self {
            Self::Q8_0 => (32, 34),
            Self::Q6K => (256, 210),
            Self::Q5K => (256, 176),
            Self::Q4_1 => (32, 20),
        }
    }

    fn decode_tile_row(self, src: &[u8], k_base: usize, out: &mut [f32; Q4_XDNA2_TILE_K]) {
        match self {
            Self::Q8_0 => {
                let start = k_base / 32 * 34;
                for (values, block) in out
                    .as_chunks_mut::<32>()
                    .0
                    .iter_mut()
                    .zip(src[start..].as_chunks::<34>().0)
                {
                    let scale = decode_f16(block);
                    for (value, &q) in values.iter_mut().zip(&block[2..]) {
                        *value = scale * f32::from(q as i8);
                    }
                }
            }
            Self::Q6K => {
                let block = &src[k_base / 256 * 210..][..210];
                let base = k_base % 256;
                let low = &block[base / 128 * 64..][..64];
                let high = &block[128 + base / 128 * 32..][..32];
                let scale = decode_f16(&block[208..]);
                for (i, value) in out.iter_mut().enumerate() {
                    let x = base % 128 + i;
                    let lo = (low[x % 64] >> (x / 64 * 4)) & 15;
                    let hi = (high[x % 32] >> (x / 32 * 2)) & 3;
                    let q = (lo | hi << 4) as i32 - 32;
                    let subscale = block[192 + (base + i) / 16] as i8;
                    *value = scale * f32::from(subscale) * q as f32;
                }
            }
            Self::Q5K => {
                let block = &src[k_base / 256 * 176..][..176];
                let group = k_base % 256 / 32;
                let scale = decode_f16(block);
                let min = decode_f16(&block[2..]);
                let factors = block[4..16].try_into().unwrap();
                let low = &block[48 + group / 2 * 32..][..32];
                let high = &block[16..48];
                for half in 0..2 {
                    let (sc, m) = get_scale_min_k4(group + half, factors);
                    let d = scale * f32::from(sc);
                    let min = min * f32::from(m);
                    for i in 0..32 {
                        let q = ((low[i] >> (half * 4)) & 15)
                            | (((high[i] >> (group + half)) & 1) << 4);
                        out[half * 32 + i] = d * f32::from(q) - min;
                    }
                }
            }
            Self::Q4_1 => {
                let start = k_base / 32 * 20;
                for (values, block) in out
                    .as_chunks_mut::<32>()
                    .0
                    .iter_mut()
                    .zip(src[start..].as_chunks::<20>().0)
                {
                    let scale = decode_f16(block);
                    let min = decode_f16(&block[2..]);
                    for (i, &qs) in block[4..].iter().enumerate() {
                        values[i] = scale * f32::from(qs & 15) + min;
                        values[16 + i] = scale * f32::from(qs >> 4) + min;
                    }
                }
            }
        }
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum RepackError {
    #[error("invalid BFP16_XDNA2 matrix dimensions: K={k}, N={n}")]
    Shape { k: usize, n: usize },
    #[error("BFP16_XDNA2 repack buffer sizes do not match the matrix")]
    Size,
    #[error("GGUF block contains a non-finite weight")]
    Nonfinite,
}

fn decode_f16(bytes: &[u8]) -> f32 {
    f16::from_le_bytes([bytes[0], bytes[1]]).to_f32()
}

/// Repack directly into the weight slab. A failed call does not publish the
/// destination; callers must discard or overwrite it before use.
pub fn repack(
    src: &[u8],
    dst: &mut [Bfp16Xdna2Tile],
    n: usize,
    k: usize,
    quant: SourceQuant,
) -> Result<(), RepackError> {
    repack_tiles(src, dst, n, k, quant, None)
}

fn repack_tiles(
    src: &[u8],
    dst: &mut [Bfp16Xdna2Tile],
    n: usize,
    k: usize,
    quant: SourceQuant,
    flush: Option<CacheFlush>,
) -> Result<(), RepackError> {
    let (block_elems, block_bytes) = quant.block();
    if n == 0
        || k == 0
        || !n.is_multiple_of(Q4_XDNA2_TILE_N)
        || !k.is_multiple_of(Q4_XDNA2_TILE_K)
        || !k.is_multiple_of(block_elems)
    {
        return Err(RepackError::Shape { k, n });
    }
    let kt = k / Q4_XDNA2_TILE_K;
    let row_bytes = (k / block_elems)
        .checked_mul(block_bytes)
        .ok_or(RepackError::Size)?;
    if row_bytes.checked_mul(n) != Some(src.len())
        || kt.checked_mul(n / Q4_XDNA2_TILE_N) != Some(dst.len())
    {
        return Err(RepackError::Size);
    }
    dst.par_iter_mut()
        .enumerate()
        .try_for_each(|(index, tile)| {
            let k_base = index % kt * Q4_XDNA2_TILE_K;
            let row_base = index / kt * Q4_XDNA2_TILE_N;
            let mut decoded = [0.0; Q4_XDNA2_TILE_K];
            for row in 0..Q4_XDNA2_TILE_N {
                let offset = (row_base + row) * row_bytes;
                quant.decode_tile_row(&src[offset..offset + row_bytes], k_base, &mut decoded);
                for (kb, group) in decoded.as_chunks::<8>().0.iter().enumerate() {
                    tile.blocks[Bfp16Xdna2Tile::block_index(row, kb)] =
                        Q4Xdna2Bfp16Block::pack(group).ok_or(RepackError::Nonfinite)?;
                }
            }
            if let Some(flush) = flush {
                flush.tile(tile);
            }
            Ok(())
        })
}

/// Repack a full GGUF tensor identified by its GGML type into shared BFP16 tiles.
///
/// # Safety
/// `src` and `dst` must be non-overlapping and valid for their stated lengths;
/// the caller must only publish the destination on success. `flushed` must be writable.
#[no_mangle]
pub unsafe extern "C" fn xdna_repack_shared_to_bfp16(
    src: *const u8,
    src_len: usize,
    dst: *mut Bfp16Xdna2Tile,
    dst_tiles: usize,
    n: usize,
    k: usize,
    ggml_type: u32,
    flushed: *mut bool,
) -> bool {
    let quant = match ggml_type {
        3 => SourceQuant::Q4_1,
        8 => SourceQuant::Q8_0,
        13 => SourceQuant::Q5K,
        14 => SourceQuant::Q6K,
        _ => return false,
    };
    if src.is_null() || dst.is_null() || flushed.is_null() {
        return false;
    }
    let flush = CacheFlush::detect();
    let ok = repack_tiles(
        std::slice::from_raw_parts(src, src_len),
        std::slice::from_raw_parts_mut(dst, dst_tiles),
        n,
        k,
        quant,
        flush,
    )
    .is_ok();
    if ok {
        madvise_dontneed(src, src_len);
    }
    // Complete even if one worker found a rejected source block.
    if let Some(flush) = flush {
        flush.finish();
    }
    *flushed = ok && flush.is_some();
    ok
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(quant: SourceQuant, n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
        let (elements, bytes) = quant.block();
        let mut packed = vec![0; n * (k / elements) * bytes];
        let mut reference = vec![0.0; n * k];
        for (block, (src, expected)) in packed
            .chunks_exact_mut(bytes)
            .zip(reference.chunks_exact_mut(elements))
            .enumerate()
        {
            let d = f16::from_f32(0.002 * (1 + block % 31) as f32);
            let q = |i| i * 31 + i / 7 + block * 3;
            match quant {
                SourceQuant::Q8_0 => {
                    src[..2].copy_from_slice(&d.to_le_bytes());
                    for (i, x) in expected.iter_mut().enumerate() {
                        let value = q(i) as i8;
                        src[2 + i] = value as u8;
                        *x = d.to_f32() * f32::from(value);
                    }
                }
                SourceQuant::Q6K => {
                    src[208..210].copy_from_slice(&d.to_le_bytes());
                    for group in 0..16 {
                        let sc = (group as i16 * 13 - 103) as i8;
                        src[192 + group] = sc as u8;
                        for i in 0..16 {
                            let col = group * 16 + i;
                            let value = (q(col) % 64) as u8;
                            let half = col / 128;
                            let sub = col % 128 / 32;
                            let lane = col % 32;
                            src[half * 64 + (sub % 2) * 32 + lane] |= (value & 15) << (sub / 2 * 4);
                            src[128 + half * 32 + lane] |= (value >> 4) << (sub * 2);
                            expected[col] = d.to_f32() * f32::from(sc) * (f32::from(value) - 32.0);
                        }
                    }
                }
                SourceQuant::Q5K => {
                    let dmin = f16::from_f32(0.005);
                    src[..2].copy_from_slice(&d.to_le_bytes());
                    src[2..4].copy_from_slice(&dmin.to_le_bytes());
                    for group in 0..8 {
                        let sc = (11 * group + 5) as u8 & 63;
                        let min = (19 * group + 2) as u8 & 63;
                        if group < 4 {
                            src[4 + group] = sc;
                            src[8 + group] = min;
                        } else {
                            src[group] |= (sc >> 4) << 6;
                            src[group + 4] |= (min >> 4) << 6;
                            src[group + 8] = (sc & 15) | (min << 4);
                        }
                        for i in 0..32 {
                            let col = group * 32 + i;
                            let value = (q(col) % 32) as u8;
                            src[48 + group / 2 * 32 + i] |= (value & 15) << (group % 2 * 4);
                            src[16 + i] |= (value >> 4) << group;
                            expected[col] = d.to_f32() * f32::from(sc) * f32::from(value)
                                - dmin.to_f32() * f32::from(min);
                        }
                    }
                }
                SourceQuant::Q4_1 => {
                    let min = f16::from_f32(d.to_f32() * (block % 17) as f32 - 0.32);
                    src[..2].copy_from_slice(&d.to_le_bytes());
                    src[2..4].copy_from_slice(&min.to_le_bytes());
                    for (i, x) in expected.iter_mut().enumerate() {
                        let value = (q(i) % 16) as u8;
                        src[4 + i % 16] |= value << (i / 16 * 4);
                        *x = d.to_f32() * f32::from(value) + min.to_f32();
                    }
                }
            }
        }
        (packed, reference)
    }

    #[test]
    fn native_block_order_and_cosine() {
        let (n, k) = (512, 512);
        for quant in [
            SourceQuant::Q8_0,
            SourceQuant::Q6K,
            SourceQuant::Q5K,
            SourceQuant::Q4_1,
        ] {
            let (src, reference) = fixture(quant, n, k);
            let mut tiles = Vec::new();
            tiles.resize_with(n / 64 * (k / 64), || Bfp16Xdna2Tile {
                blocks: core::array::from_fn(|_| Q4Xdna2Bfp16Block {
                    exponent: 0,
                    mantissas: [0; 8],
                }),
            });
            repack(&src, &mut tiles, n, k, quant).unwrap();
            let (mut dot, mut sum_ref, mut sum_packed) = (0.0, 0.0, 0.0);
            for (index, tile) in tiles.iter().enumerate() {
                let (tn, tk) = (index / (k / 64), index % (k / 64));
                for (index, block) in tile.blocks.iter().enumerate() {
                    let row = tn * 64 + index / 128 * 16 + index % 16;
                    let col = tk * 64 + index % 128 / 16 * 8;
                    let step = f64::exp2(f64::from(block.exponent) - 133.0);
                    for (i, &mantissa) in block.mantissas.iter().enumerate() {
                        let expected = f64::from(reference[row * k + col + i]);
                        let actual = step * f64::from(mantissa);
                        dot += expected * actual;
                        sum_ref += expected * expected;
                        sum_packed += actual * actual;
                    }
                }
            }
            let cosine = dot / f64::sqrt(sum_ref * sum_packed);
            println!("{quant:?}: cosine {cosine:.9}");
            let threshold = match quant {
                SourceQuant::Q4_1 => 0.9999,
                _ => 0.9995,
            };
            assert!(cosine >= threshold, "{quant:?}: cosine {cosine}");
        }
    }
}
