//! Exact transposition of GGUF Q2_K blocks into shared affine tiles.

use crate::{cache_flush::CacheFlush, madvise_dontneed};
use q4_xdna2_abi::{Q2Xdna2Tile, Q4_XDNA2_TILE_K, Q4_XDNA2_TILE_N};
use rayon::prelude::*;

const GGUF_VALUES: usize = 256;
const GGUF_BYTES: usize = 84;

fn geometry(n: usize, k: usize) -> Option<(usize, usize, usize)> {
    if n == 0 || k == 0 || !k.is_multiple_of(GGUF_VALUES) || !n.is_multiple_of(Q4_XDNA2_TILE_N) {
        return None;
    }
    let blocks_per_row = k / GGUF_VALUES;
    let source_bytes = n.checked_mul(blocks_per_row)?.checked_mul(GGUF_BYTES)?;
    let tiles_k = k / Q4_XDNA2_TILE_K;
    let tiles = (n / Q4_XDNA2_TILE_N).checked_mul(tiles_k)?;
    Some((source_bytes, tiles_k, tiles))
}

/// The Q2_K quant planes are interleaved in 128-element halves.
fn quant_plane(group: usize) -> (usize, usize) {
    (16 + group / 8 * 32 + group % 2 * 16, group % 8 / 2 * 2)
}

pub fn repack(src: &[u8], dst: &mut [Q2Xdna2Tile], n: usize, k: usize) -> bool {
    repack_tiles(src, dst, n, k, None)
}

fn repack_tiles(
    src: &[u8],
    dst: &mut [Q2Xdna2Tile],
    n: usize,
    k: usize,
    flush: Option<CacheFlush>,
) -> bool {
    let Some((source_bytes, tiles_k, tiles)) = geometry(n, k) else {
        return false;
    };
    if src.len() != source_bytes || dst.len() != tiles {
        return false;
    }
    let row_bytes = source_bytes / n;
    dst.par_iter_mut().enumerate().for_each(|(i, tile)| {
        let tile_k = i % tiles_k;
        let first_row = i / tiles_k * Q4_XDNA2_TILE_N;
        let first_group = tile_k % 4 * 4;
        for row in 0..Q4_XDNA2_TILE_N {
            let offset = (first_row + row) * row_bytes + tile_k / 4 * GGUF_BYTES;
            let block = &src[offset..offset + GGUF_BYTES];
            tile.factors[row] = u32::from_ne_bytes(block[80..84].try_into().unwrap());
            for group in 0..4 {
                let g = first_group + group;
                let index = Q2Xdna2Tile::group_index(row, group);
                let (base, shift) = quant_plane(g);
                let mut word = 0;
                for (lane, &byte) in block[base..base + 16].iter().enumerate() {
                    word |= u32::from((byte >> shift) & 3) << (lane * 2);
                }
                tile.quants[index] = word.to_le();
                tile.coefficients[index] = block[g];
            }
        }
        if let Some(flush) = flush {
            flush.tile(tile);
        }
    });
    true
}

fn unpack_block(tiles: &[Q2Xdna2Tile], tiles_k: usize, index: usize) -> [u8; GGUF_BYTES] {
    let blocks_per_row = tiles_k / 4;
    let row = index / blocks_per_row;
    let tile_base = row / Q4_XDNA2_TILE_N * tiles_k + index % blocks_per_row * 4;
    let row = row % Q4_XDNA2_TILE_N;
    let mut block = [0; GGUF_BYTES];
    block[80..].copy_from_slice(&tiles[tile_base].factors[row].to_ne_bytes());
    for (g, tile) in tiles[tile_base..tile_base + 4].iter().enumerate() {
        for group in 0..4 {
            let source = Q2Xdna2Tile::group_index(row, group);
            let group = g * 4 + group;
            block[group] = tile.coefficients[source];
            let word = u32::from_le(tile.quants[source]);
            let (base, shift) = quant_plane(group);
            for lane in 0..16 {
                block[base + lane] |= (((word >> (2 * lane)) & 3) as u8) << shift;
            }
        }
    }
    block
}

/// Write a complete tensor directly to its shared slab.
///
/// # Safety
/// The buffers must be valid, aligned, and non-overlapping for the given sizes,
/// and `flushed` must be writable.
#[no_mangle]
pub unsafe extern "C" fn xdna_repack_shared_q2_k(
    src: *const u8,
    src_bytes: usize,
    dst: *mut Q2Xdna2Tile,
    dst_tiles: usize,
    n: usize,
    k: usize,
    flushed: *mut bool,
) -> bool {
    if src.is_null() || dst.is_null() || flushed.is_null() {
        return false;
    }
    let flush = CacheFlush::detect();
    let ok = repack_tiles(
        std::slice::from_raw_parts(src, src_bytes),
        std::slice::from_raw_parts_mut(dst, dst_tiles),
        n,
        k,
        flush,
    );
    if ok {
        madvise_dontneed(src, src_bytes);
        if let Some(flush) = flush {
            flush.finish();
        }
    }
    *flushed = ok && flush.is_some();
    ok
}

/// Reconstruct a byte range of the original Q2_K tensor without a second copy.
///
/// # Safety
/// Both ranges must be valid and non-overlapping, and the tile range must be aligned.
#[no_mangle]
pub unsafe extern "C" fn xdna_unpack_q2_k_range(
    tiles: *const Q2Xdna2Tile,
    output: *mut u8,
    n: usize,
    k: usize,
    mut offset: usize,
    mut bytes: usize,
) -> bool {
    let Some((length, tiles_k, tile_count)) = geometry(n, k) else {
        return false;
    };
    if tiles.is_null() || output.is_null() || offset > length || bytes > length - offset {
        return false;
    }
    let tiles = std::slice::from_raw_parts(tiles, tile_count);
    let mut written = 0;
    while bytes != 0 {
        let block = unpack_block(tiles, tiles_k, offset / GGUF_BYTES);
        let start = offset % GGUF_BYTES;
        let count = bytes.min(GGUF_BYTES - start);
        std::ptr::copy_nonoverlapping(block[start..].as_ptr(), output.add(written), count);
        offset += count;
        written += count;
        bytes -= count;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;
    use q4_xdna2_abi::Q2_XDNA2_TILE_BYTES;

    #[test]
    fn affine_tiles_preserve_gguf_bits_and_fp32_values() {
        let (n, k) = (64, 512);
        let (length, tiles_k, tile_count) = geometry(n, k).unwrap();
        let mut source = vec![0; length];
        for (b, block) in source
            .as_chunks_mut::<GGUF_BYTES>()
            .0
            .iter_mut()
            .enumerate()
        {
            for (i, value) in block[..80].iter_mut().enumerate() {
                *value = (b * 37 + i * 53 / 3) as u8;
            }
            let scale_bits: [u16; 5] = [0x0001, 0x0400, 0x3557, 0x3c00, 0x7bff];
            let min = if b % 3 == 0 {
                0
            } else {
                scale_bits[(b + 2) % 5]
            };
            block[80..82].copy_from_slice(&scale_bits[b % 5].to_le_bytes());
            block[82..84].copy_from_slice(&min.to_le_bytes());
        }
        let mut tiles: Vec<_> = (0..tile_count)
            .map(|_| unsafe { std::mem::zeroed() })
            .collect();
        assert!(repack(&source, &mut tiles, n, k));
        for (b, block) in source.as_chunks::<GGUF_BYTES>().0.iter().enumerate() {
            assert_eq!(unpack_block(&tiles, tiles_k, b), *block);
            let d = f16::from_bits(u16::from_le_bytes([block[80], block[81]])).to_f32();
            let dm = f16::from_bits(u16::from_le_bytes([block[82], block[83]])).to_f32();
            let row = b / 2;
            let mut col = b % 2 * 256;
            for half in 0..2 {
                for plane in 0..4 {
                    for sub in 0..2 {
                        let coeff = block[half * 8 + plane * 2 + sub];
                        for lane in 0..16 {
                            let q = (block[16 + half * 32 + sub * 16 + lane] >> (2 * plane)) & 3;
                            let expected = (d * f32::from(coeff & 15)) * f32::from(q)
                                - dm * f32::from(coeff >> 4);
                            assert_eq!(tiles[col / 64].dequantize(row, col % 64), expected);
                            col += 1;
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn target_shape_strides_and_sizes() {
        for (k, n, size) in [
            (1536, 1024, 589_824),
            (5120, 5120, 9_830_400),
            (5120, 17408, 33_423_360),
            (2560, 10240, 9_830_400),
        ] {
            let (_, tiles_k, tiles) = geometry(n, k).unwrap();
            let offset =
                |row: usize, col: usize| (row / 64 * tiles_k + col / 64) * Q2_XDNA2_TILE_BYTES;
            assert_eq!(tiles * Q2_XDNA2_TILE_BYTES, size);
            assert_eq!(offset(0, 64), 1536);
            assert_eq!(offset(64, 0), k * 24);
            assert_eq!(offset(n - 1, k - 1), size - 1536);
        }
        assert!(geometry(512, 64).is_none());
    }
}
