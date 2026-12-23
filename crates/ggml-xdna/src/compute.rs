//! Dynamic INT8 activation quantization, Q4_XDNA2 tiled affine GEMM execution,
//! and NaN/Inf watchdog (Non-Negotiable Architectural Invariant #4).

use half::{bf16, f16};
use q4_xdna2_abi::{
    tiles_k, tiles_n, ActivationFormat, Q4Xdna2ActivationTile, Q4Xdna2Bfp16Block, Q4Xdna2Tile,
    Q4_XDNA2_GROUP_SIZE, Q4_XDNA2_TILE_K, Q4_XDNA2_TILE_N,
};
use rayon::prelude::*;

pub const TILE_M: usize = 64;

/// Pack a block of contiguous F32 activation rows into the NPU's K-tile order.
/// Q8_1 rounds `d` and `d * sum(q)` independently to binary16, as on Vulkan.
pub fn pack_activations_q8_1(rows: &[f32], k: usize, tiles: &mut [Q4Xdna2ActivationTile]) {
    tiles.par_iter_mut().enumerate().for_each(|(tk, tile)| {
        let k_offset = tk * Q4_XDNA2_TILE_K;
        for (row, values) in rows.chunks_exact(k).enumerate() {
            let tile_row = &values[k_offset..k_offset + Q4_XDNA2_TILE_K];
            for (group, src) in tile_row
                .as_chunks::<Q4_XDNA2_GROUP_SIZE>()
                .0
                .iter()
                .enumerate()
            {
                let group_idx = row * (Q4_XDNA2_TILE_K / Q4_XDNA2_GROUP_SIZE) + group;
                let begin = group_idx * Q4_XDNA2_GROUP_SIZE;
                let dst = &mut tile.values[begin..begin + Q4_XDNA2_GROUP_SIZE];
                let max = src.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
                let d = max / 127.0;
                let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
                let mut sum = 0i32;
                for (out, &x) in dst.iter_mut().zip(src) {
                    *out = (x * inv).round_ties_even() as i8;
                    sum += i32::from(*out);
                }
                tile.scales[group_idx] = f16::from_f32(d).to_f32();
                tile.scaled_sums[group_idx] = f16::from_f32(d * sum as f32).to_f32();
            }
        }
    });
}

fn pack_bfp16_block<T: Copy + Into<f32>>(src: &[T], dst: &mut [u8]) -> bool {
    let Some(block) = Q4Xdna2Bfp16Block::pack(src.try_into().unwrap()) else {
        return false;
    };
    dst[0] = block.exponent;
    for (dst, value) in dst[1..].iter_mut().zip(block.mantissas) {
        *dst = value as u8;
    }
    true
}

fn pack_bf16_block<T: Copy + Into<f32>>(src: &[T], dst: &mut [u8]) -> bool {
    dst.as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(src)
        .all(|(dst, &value)| {
            let rounded = bf16::from_f32(value.into());
            dst.copy_from_slice(&rounded.to_bits().to_le_bytes());
            rounded.is_finite()
        })
}

/// Pack up to four 64-token tiles interleaved by K in 8x8 microtile order.
/// Returns false if any value cannot be represented as a finite operand.
pub fn pack_activations_fp<T: Copy + Into<f32> + Sync>(
    rows: &[T],
    k: usize,
    dst: &mut [u8],
    format: ActivationFormat,
) -> bool {
    let token_tiles = rows.len() / (TILE_M * k);
    debug_assert!((1..=4).contains(&token_tiles));
    debug_assert_eq!(rows.len(), token_tiles * TILE_M * k);
    debug_assert_eq!(
        dst.len(),
        token_tiles * (k / Q4_XDNA2_TILE_K) * format.tile_bytes()
    );
    match format {
        ActivationFormat::Bfp16 => pack_fp_tiles(rows, k, dst, token_tiles, 9, pack_bfp16_block),
        ActivationFormat::Bf16 => pack_fp_tiles(rows, k, dst, token_tiles, 16, pack_bf16_block),
        ActivationFormat::Bfp16RowSlice | ActivationFormat::Q8_1 => false,
    }
}

/// Pack up to `plane_token_tiles` 64-token blocks into 4 contiguous 16-row BFP16
/// ShimDMA planes (ABI v4) in one Rayon pass.
/// `dst` must have length `4 * plane_stride_bytes` where
/// `plane_stride_bytes = (k / 64) * plane_token_tiles * 1152`.
pub fn pack_activations_fp_row_sliced<T: Copy + Into<f32> + Sync>(
    rows: &[T],
    k: usize,
    dst: &mut [u8],
    plane_stride_bytes: usize,
) -> bool {
    const SLICE_ROWS: usize = TILE_M / 4;
    const ROW_BYTES: usize = 9;
    const SLICE_TILE_BYTES: usize = SLICE_ROWS * (Q4_XDNA2_TILE_K / 8) * ROW_BYTES;
    let token_tiles = rows.len() / (TILE_M * k);
    let k_tiles = k / Q4_XDNA2_TILE_K;
    let used_plane_bytes = k_tiles * token_tiles * SLICE_TILE_BYTES;
    debug_assert!(token_tiles >= 1);
    debug_assert_eq!(rows.len(), token_tiles * TILE_M * k);
    debug_assert!(used_plane_bytes <= plane_stride_bytes);
    debug_assert_eq!(dst.len(), 4 * plane_stride_bytes);
    dst.par_chunks_exact_mut(plane_stride_bytes)
        .enumerate()
        .all(|(r, plane)| {
            plane[..used_plane_bytes]
                .par_chunks_exact_mut(token_tiles * SLICE_TILE_BYTES)
                .enumerate()
                .all(|(tk, k_chunk)| {
                    let mut output_rows = k_chunk.as_chunks_mut::<ROW_BYTES>().0.iter_mut();
                    let k_base = tk * Q4_XDNA2_TILE_K;
                    for t in 0..token_tiles {
                        let slice_row_base = t * TILE_M + r * SLICE_ROWS;
                        for mb in (0..SLICE_ROWS).step_by(8) {
                            for kb in (0..Q4_XDNA2_TILE_K).step_by(8) {
                                for dm in 0..8 {
                                    let start = (slice_row_base + mb + dm) * k + k_base + kb;
                                    if !pack_bfp16_block(
                                        &rows[start..start + 8],
                                        output_rows.next().unwrap(),
                                    ) {
                                        return false;
                                    }
                                }
                            }
                        }
                    }
                    true
                })
        })
}

fn pack_fp_tiles<T: Sync>(
    rows: &[T],
    k: usize,
    dst: &mut [u8],
    token_tiles: usize,
    row_bytes: usize,
    pack: impl Fn(&[T], &mut [u8]) -> bool + Sync,
) -> bool {
    dst.par_chunks_exact_mut(row_bytes * TILE_M * (Q4_XDNA2_TILE_K / 8) * token_tiles)
        .enumerate()
        .all(|(tk, tile)| {
            let mut output_rows = tile.chunks_exact_mut(row_bytes);
            for mb in (0..TILE_M * token_tiles).step_by(8) {
                for kb in (0..Q4_XDNA2_TILE_K).step_by(8) {
                    for m in mb..mb + 8 {
                        let start = m * k + tk * Q4_XDNA2_TILE_K + kb;
                        if !pack(&rows[start..start + 8], output_rows.next().unwrap()) {
                            return false;
                        }
                    }
                }
            }
            true
        })
}

/// Dynamically quantized INT8 activations for `M` tokens (padded to multiple of `TILE_M = 64`).
pub struct QuantizedActivations {
    pub m_orig: usize,
    pub m_padded: usize,
    pub k_padded: usize,
    pub a_i8: Vec<i8>,         // [m_padded, k_padded]
    pub a_scales: Vec<f32>,    // [m_padded]
    pub a_group_sum: Vec<i32>, // [m_padded, k_padded / 32]
}

/// Quantizes `src1` (`[m, k]` row-major FP32 with row stride `stride_b` floats)
/// to per-token symmetric `INT8` + per-32-element row sums, padding `m` to `TILE_M = 64`.
pub fn quantize_activations_i8(
    src1: &[f32],
    m: usize,
    k: usize,
    stride_b: usize,
) -> QuantizedActivations {
    let m_padded = m.div_ceil(TILE_M) * TILE_M;
    let k_padded = tiles_k(k) * Q4_XDNA2_TILE_K;
    let groups_per_row = k_padded / 32;

    let mut a_i8 = vec![0i8; m_padded * k_padded];
    let mut a_scales = vec![0.0f32; m_padded];
    let mut a_group_sum = vec![0i32; m_padded * groups_per_row];

    a_i8[..m * k_padded]
        .par_chunks_mut(k_padded)
        .zip(a_scales[..m].par_iter_mut())
        .zip(a_group_sum[..m * groups_per_row].par_chunks_mut(groups_per_row))
        .enumerate()
        .for_each(|(row, ((dst_i8, dst_sc), dst_sums))| {
            let src_row = &src1[row * stride_b..row * stride_b + k];
            let mut absmax = 0.0f32;
            for &v in src_row {
                let av = v.abs();
                if av > absmax {
                    absmax = av;
                }
            }
            if absmax == 0.0 || !absmax.is_finite() {
                *dst_sc = 0.0;
                return;
            }
            let scale = absmax / 127.0;
            let inv_scale = 127.0 / absmax;
            *dst_sc = scale;

            for (col, &v) in src_row.iter().enumerate() {
                let q = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
                dst_i8[col] = q;
                dst_sums[col >> 5] += q as i32;
            }
        });

    QuantizedActivations {
        m_orig: m,
        m_padded,
        k_padded,
        a_i8,
        a_scales,
        a_group_sum,
    }
}

/// Computes `dst[m, n] = A[m, k] * W[n, k]^T` directly over `Q4Xdna2Tile` super-tiles
/// using the AIE2P affine INT8 x U4 formulation:
///   `acc = dot(A_i8, W_u4) * (a_scale * w_scale) + sum(A_i8) * (a_scale * w_min)`.
pub fn mul_mat_q4_xdna2_i8(
    w_tiles: &[Q4Xdna2Tile],
    act: &QuantizedActivations,
    dst: &mut [f32],
    n: usize,
    k: usize,
    stride_d: usize,
) {
    let kt = tiles_k(k);
    let nt = tiles_n(n);
    let groups_per_row = act.k_padded / 32;

    // Parallelize over output tokens (M) so each thread writes disjoint output rows of dst.
    dst[..act.m_orig * stride_d]
        .par_chunks_mut(stride_d)
        .enumerate()
        .for_each(|(m, dst_row)| {
            let a_row = &act.a_i8[m * act.k_padded..(m + 1) * act.k_padded];
            let a_sc = act.a_scales[m];
            let a_sums = &act.a_group_sum[m * groups_per_row..(m + 1) * groups_per_row];

            if a_sc == 0.0 {
                for v in dst_row[..n].iter_mut() {
                    *v = 0.0;
                }
                return;
            }

            for tn in 0..nt {
                let n_base = tn * Q4_XDNA2_TILE_N;
                let n_valid = (n - n_base).min(Q4_XDNA2_TILE_N);
                let mut acc = [0.0f32; Q4_XDNA2_TILE_N];

                for tk in 0..kt {
                    let tile = &w_tiles[tn * kt + tk];
                    let k_base = tk * Q4_XDNA2_TILE_K;
                    let a_tile = &a_row[k_base..k_base + Q4_XDNA2_TILE_K];
                    let sum_g0 = a_sums[tk * 2] as f32;
                    let sum_g1 = a_sums[tk * 2 + 1] as f32;

                    for (local_n, value) in acc[..n_valid].iter_mut().enumerate() {
                        let mb_n = local_n >> 3;
                        let in_n = local_n & 7;

                        let mut dot0: i32 = 0;
                        for mb_k in 0..4 {
                            let qw = &tile.qweights[(mb_n * 8 + mb_k) * 32 + in_n * 4..];
                            let ak = &a_tile[mb_k * 8..];
                            for b in 0..4 {
                                let byte = qw[b];
                                dot0 += (ak[b * 2] as i32) * ((byte & 0x0F) as i32);
                                dot0 += (ak[b * 2 + 1] as i32) * (((byte >> 4) & 0x0F) as i32);
                            }
                        }

                        let mut dot1: i32 = 0;
                        for mb_k in 4..8 {
                            let qw = &tile.qweights[(mb_n * 8 + mb_k) * 32 + in_n * 4..];
                            let ak = &a_tile[mb_k * 8..];
                            for b in 0..4 {
                                let byte = qw[b];
                                dot1 += (ak[b * 2] as i32) * ((byte & 0x0F) as i32);
                                dot1 += (ak[b * 2 + 1] as i32) * (((byte >> 4) & 0x0F) as i32);
                            }
                        }

                        let ([ws0, ws1], [wm0, wm1]) = tile.row_group_params(local_n);

                        *value += (dot0 as f32) * (a_sc * ws0)
                            + sum_g0 * (a_sc * wm0)
                            + (dot1 as f32) * (a_sc * ws1)
                            + sum_g1 * (a_sc * wm1);
                    }
                }

                dst_row[n_base..n_base + n_valid].copy_from_slice(&acc[..n_valid]);
            }
        });
}

/// Numerical checks for native prefill outputs.
#[derive(Clone, Copy)]
pub(crate) enum Watchdog {
    Sampled,
    Full,
    Off,
}

impl Watchdog {
    pub(crate) fn from_env() -> Self {
        match std::env::var("GGML_XDNA_WATCHDOG").as_deref() {
            Ok("full") => Self::Full,
            Ok("off") => Self::Off,
            _ => Self::Sampled,
        }
    }

    pub(crate) fn verify(self, dst: &[f32], m: usize, n: usize, stride: usize) -> bool {
        match self {
            Self::Full => watchdog_verify_finite(dst, m, n, stride),
            Self::Off => true,
            Self::Sampled => (0..m).all(|row| {
                // Each array worker processes 16 rows and writes its NaN
                // sentinel to the first lane of the first row.
                let lane = if row % 16 == 0 {
                    0
                } else {
                    row % Q4_XDNA2_TILE_N
                };
                dst[row * stride..row * stride + n]
                    .chunks(Q4_XDNA2_TILE_N)
                    .all(|tile| tile[lane.min(tile.len() - 1)].is_finite())
            }),
        }
    }
}

/// Returns true only if every output value is finite.
pub fn watchdog_verify_finite(dst: &[f32], m: usize, n: usize, stride_d: usize) -> bool {
    for row in 0..m {
        let slice = &dst[row * stride_d..row * stride_d + n];
        if slice.iter().any(|v| !v.is_finite()) {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use q4_xdna2_abi::{
        tile_count, Q4_XDNA2_ACTIVATION_TILE_VALUES, Q4_XDNA2_GROUPS_PER_TILE, Q4_XDNA2_TILE_M,
    };

    #[test]
    fn q8_1_uses_independent_groups_and_rounded_metadata() {
        let k = 2 * Q4_XDNA2_TILE_K;
        let mut rows = vec![0.0; Q4_XDNA2_TILE_K * k];
        rows[..4].copy_from_slice(&[127.0, 0.5, 1.5, -1.5]);
        rows[Q4_XDNA2_GROUP_SIZE] = 25.4;
        rows[k + Q4_XDNA2_TILE_K] = -127.0;
        let mut tiles = std::array::from_fn::<_, 2, _>(|_| Q4Xdna2ActivationTile {
            values: [0; Q4_XDNA2_ACTIVATION_TILE_VALUES],
            scales: [0.0; Q4_XDNA2_GROUPS_PER_TILE],
            scaled_sums: [0.0; Q4_XDNA2_GROUPS_PER_TILE],
        });
        pack_activations_q8_1(&rows, k, &mut tiles);
        assert_eq!(tiles[0].values[..4], [127, 0, 2, -2]);
        assert_eq!(tiles[0].scales[0], 1.0);
        assert_eq!(tiles[0].scaled_sums[0], 127.0);
        assert_eq!(tiles[0].values[Q4_XDNA2_GROUP_SIZE], 127);
        assert_eq!(tiles[0].scales[1], f16::from_f32(0.2).to_f32());
        assert_eq!(tiles[0].scaled_sums[1], f16::from_f32(25.4).to_f32());
        assert_eq!(tiles[1].values[Q4_XDNA2_TILE_K], -127);
        assert_eq!(tiles[1].scales[..4], [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(tiles[1].scaled_sums[..4], [0.0, 0.0, -127.0, 0.0]);
    }

    #[test]
    fn fp_activation_tiles_preserve_microtile_order_and_rounding() {
        let k = 128;
        let mut rows = vec![0.0; TILE_M * k];
        rows[..8].copy_from_slice(&[
            1.0,
            1.0 / 128.0,
            3.0 / 128.0,
            -3.0 / 128.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]);
        rows[8] = -2.0;
        rows[k + 64] = 4.0;
        let bfp = ActivationFormat::Bfp16;
        let mut packed = vec![0; 2 * bfp.tile_bytes()];
        assert!(pack_activations_fp(&rows, k, &mut packed, bfp));
        assert_eq!(packed[..9], [127, 64, 0, 2, 254, 0, 0, 0, 0]);
        assert_eq!(packed[72..74], [128, 192]);
        assert_eq!(
            packed[bfp.tile_bytes() + 9..bfp.tile_bytes() + 11],
            [129, 64]
        );
        let rows_f16: Vec<_> = rows.iter().copied().map(f16::from_f32).collect();
        let mut packed_f16 = vec![0; packed.len()];
        assert!(pack_activations_fp(&rows_f16, k, &mut packed_f16, bfp));
        assert_eq!(packed_f16, packed);
        let bf16 = ActivationFormat::Bf16;
        packed.resize(2 * bf16.tile_bytes(), 0);
        assert!(pack_activations_fp(&rows, k, &mut packed, bf16));
        assert_eq!(packed[..2], 0x3f80u16.to_le_bytes());
        assert_eq!(packed[128..130], 0xc000u16.to_le_bytes());
        assert_eq!(
            packed[bf16.tile_bytes() + 16..bf16.tile_bytes() + 18],
            0x4080u16.to_le_bytes()
        );
        packed_f16.resize(packed.len(), 0);
        assert!(pack_activations_fp(&rows_f16, k, &mut packed_f16, bf16));
        assert_eq!(packed_f16, packed);
        rows[k + 64] = f32::NAN;
        assert!(!pack_activations_fp(&rows, k, &mut packed, bf16));
        assert!(!pack_activations_fp(
            &rows,
            k,
            &mut packed[..2 * bfp.tile_bytes()],
            bfp
        ));
    }

    #[test]
    #[ignore = "host activation packing benchmark"]
    fn activation_packing_benchmark() {
        use std::hint::black_box;
        use std::time::Instant;

        let (m, k) = (512, 2048);
        let rows: Vec<f32> = (0..m * k)
            .map(|i| (((i * 2_654_435_761usize) >> 16) & 0xffff) as f32 / 16_384.0 - 2.0)
            .collect();
        for format in [
            ActivationFormat::Q8_1,
            ActivationFormat::Bfp16,
            ActivationFormat::Bf16,
        ] {
            let mut q8_tiles: Vec<_> = (0..m / TILE_M * k / Q4_XDNA2_TILE_K)
                .map(|_| Q4Xdna2ActivationTile {
                    values: [0; Q4_XDNA2_ACTIVATION_TILE_VALUES],
                    scales: [0.0; Q4_XDNA2_GROUPS_PER_TILE],
                    scaled_sums: [0.0; Q4_XDNA2_GROUPS_PER_TILE],
                })
                .collect();
            let bytes = k / Q4_XDNA2_TILE_K * format.tile_bytes();
            let mut fp_tiles = vec![0; m / TILE_M * bytes];
            let mut samples = Vec::new();
            for rep in 0..21 {
                let start = Instant::now();
                for (i, block) in rows.chunks_exact(TILE_M * k).enumerate() {
                    if format == ActivationFormat::Q8_1 {
                        let count = k / Q4_XDNA2_TILE_K;
                        pack_activations_q8_1(
                            black_box(block),
                            k,
                            &mut q8_tiles[i * count..][..count],
                        );
                    } else {
                        assert!(pack_activations_fp(
                            black_box(block),
                            k,
                            &mut fp_tiles[i * bytes..][..bytes],
                            format
                        ));
                    }
                }
                if rep != 0 {
                    samples.push(start.elapsed());
                }
                black_box((&q8_tiles, &fp_tiles));
            }
            samples.sort_unstable();
            println!(
                "{format:?}: {:.3} ms",
                samples[samples.len() / 2].as_secs_f64() * 1000.0
            );
        }
    }

    #[test]
    fn test_1k_token_prefill_cosine_similarity_and_watchdog() {
        let (m, n, k) = (1024, 128, 256);
        let kt = tiles_k(k);
        let mut tiles = vec![Q4Xdna2Tile::zeroed(); tile_count(n, k)];
        let mut w_ref = vec![0.0f32; n * k];

        for row in 0..n {
            let tn = row / 64;
            let ln = row % 64;
            for tk in 0..kt {
                let tile = &mut tiles[tn * kt + tk];
                let sc0 = 4 + ((row + tk) % 4) as u8;
                let sc1 = 4 + ((row + tk + 1) % 4) as u8;
                tile.set_q4_k_row(ln, 0x1C00, 0x2400, [sc0, sc1], [8, 8]);
                for lk in 0..64 {
                    let q = ((row * 7 + tk * 13 + lk * 3) % 16) as u8;
                    tile.set_q(ln, lk, q);
                    w_ref[row * k + tk * 64 + lk] = tile.dequantize_elem(ln, lk);
                }
            }
        }

        // Deterministic pseudo-normal activations
        let mut a_fp32 = vec![0.0f32; m * k];
        for (i, value) in a_fp32.iter_mut().enumerate() {
            let x = (((i * 2654435761) >> 16) & 0xFFFF) as f32 / 32768.0 - 1.0;
            *value = x;
        }

        let act = quantize_activations_i8(&a_fp32, m, k, k);
        assert_eq!(act.m_padded, 1024);

        let mut dst = vec![0.0f32; m * n];
        mul_mat_q4_xdna2_i8(&tiles, &act, &mut dst, n, k, n);
        assert!(watchdog_verify_finite(&dst, m, n, n));

        // Compare against FP32 reference across first 32 tokens
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for tok in 0..32 {
            for col in 0..n {
                let mut ref_val = 0.0f32;
                for kk in 0..k {
                    ref_val += a_fp32[tok * k + kk] * w_ref[col * k + kk];
                }
                let got_val = dst[tok * n + col];
                dot += (got_val as f64) * (ref_val as f64);
                na += (got_val as f64) * (got_val as f64);
                nb += (ref_val as f64) * (ref_val as f64);
            }
        }
        let cos_sim = dot / (na.sqrt() * nb.sqrt());
        assert!(
            cos_sim >= 0.999,
            "1k-token prefill cosine_sim={cos_sim} < 0.999"
        );

        // Verify NaN watchdog catches injected NaN
        dst[17] = f32::NAN;
        assert!(!watchdog_verify_finite(&dst, m, n, n));
    }

    #[test]
    fn watchdog_checks_strided_rows_and_tiles() {
        let m = Q4_XDNA2_TILE_M * 2;
        let n = Q4_XDNA2_TILE_N + 7;
        let stride = n + 3;
        let mut dst = vec![0.0; m * stride];
        dst[n] = f32::NAN; // Padding does not belong to the output.
        assert!(Watchdog::Sampled.verify(&dst, m, n, stride));
        assert!(Watchdog::Full.verify(&dst, m, n, stride));

        for index in [
            16 * stride + Q4_XDNA2_TILE_N, // Worker sentinel in the second tile.
            (m - 1) * stride + n - 1,      // Sample in a partial tile.
        ] {
            dst[index] = f32::NAN;
            assert!(!Watchdog::Full.verify(&dst, m, n, stride));
            assert!(!Watchdog::Sampled.verify(&dst, m, n, stride));
            assert!(Watchdog::Off.verify(&dst, m, n, stride));
            dst[index] = 0.0;
        }

        dst[1] = f32::INFINITY;
        assert!(!Watchdog::Full.verify(&dst, m, n, stride));
        assert!(Watchdog::Sampled.verify(&dst, m, n, stride));
    }
}
