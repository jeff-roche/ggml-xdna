//! Prefill subgraph fusion for `ggml-xdna`:
//! - `RMSNorm -> Q/K/V` pattern matching
//! - `SwiGLU (gate_proj, up_proj, silu, mul, down_proj)` fused L2-resident prefill execution

use q4_xdna2_abi::Q4Xdna2Tile;
use rayon::prelude::*;

use crate::compute::{mul_mat_q4_xdna2_i8, quantize_activations_i8};
use crate::sys;

/// Adjacent projections can pack one shared normalized activation tile.
pub unsafe fn rmsnorm_projections(nodes: &[*const sys::ggml_tensor]) -> bool {
    let Some(first) = nodes[0].as_ref() else {
        return false;
    };
    let input = first.src[1];
    let Some(activation) = input.as_ref() else {
        return false;
    };
    let from_rmsnorm = activation.op == sys::ggml_op_GGML_OP_RMS_NORM
        || (activation.op == sys::ggml_op_GGML_OP_MUL
            && activation.src[..2].iter().any(|source| {
                source
                    .as_ref()
                    .is_some_and(|tensor| tensor.op == sys::ggml_op_GGML_OP_RMS_NORM)
            }));
    from_rmsnorm
        && nodes
            .iter()
            .all(|node| node.as_ref().is_some_and(|tensor| tensor.src[1] == input))
}

pub unsafe fn swiglu_inputs(
    glu: &sys::ggml_tensor,
) -> Option<(*const sys::ggml_tensor, *const sys::ggml_tensor)> {
    if glu.op == sys::ggml_op_GGML_OP_GLU
        && glu.op_params[0] == sys::ggml_glu_op_GGML_GLU_OP_SWIGLU as i32
        && glu.op_params[1] == 0
        && !glu.src[0].is_null()
        && !glu.src[1].is_null()
    {
        return Some((glu.src[0], glu.src[1]));
    }
    if glu.op == sys::ggml_op_GGML_OP_MUL {
        for (silu, up) in [(glu.src[0], glu.src[1]), (glu.src[1], glu.src[0])] {
            if let Some(silu) = silu.as_ref() {
                if silu.op == sys::ggml_op_GGML_OP_UNARY
                    && silu.op_params[0] == sys::ggml_unary_op_GGML_UNARY_OP_SILU as i32
                    && !silu.src[0].is_null()
                    && !up.is_null()
                {
                    return Some((silu.src[0], up));
                }
            }
        }
    }
    None
}

/// Identified prefill fusion pattern inside a `ggml_cgraph`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FusedSubgraph {
    /// `RMSNorm(x) -> {Q, K, V}` sharing a single quantized activation pass.
    RmsNormQkv {
        rms_node: usize,
        q_node: usize,
        k_node: usize,
        v_node: usize,
    },
    /// `down_proj(silu(gate_proj(x)) * up_proj(x))` keeping intermediates in L2 tile scratch.
    SwiGlu {
        gate_node: usize,
        up_node: usize,
        silu_node: usize,
        mul_node: usize,
        down_node: usize,
    },
}

/// Executes fused `SwiGLU(x) = down_proj(silu(gate_proj(x)) * up_proj(x))`
/// in M-tile chunks (`TILE_M = 64`) so intermediate `[64, intermediate_dim]`
/// activations stay resident in L2 cache / MemTile SRAM instead of writing
/// `[M, intermediate_dim]` back to LPDDR5X.
#[allow(clippy::too_many_arguments)]
pub fn fused_swiglu_q4_xdna2(
    x: &[f32],
    w_gate: &[Q4Xdna2Tile],
    w_up: &[Q4Xdna2Tile],
    w_down: &[Q4Xdna2Tile],
    dst: &mut [f32],
    m: usize,
    d_model: usize,
    d_ff: usize,
) {
    const CHUNK_M: usize = 64;
    let mut gate_buf = vec![0.0f32; CHUNK_M * d_ff];
    let mut up_buf = vec![0.0f32; CHUNK_M * d_ff];

    for m0 in (0..m).step_by(CHUNK_M) {
        let cm = (m - m0).min(CHUNK_M);
        let x_chunk = &x[m0 * d_model..(m0 + cm) * d_model];
        let act_in = quantize_activations_i8(x_chunk, cm, d_model, d_model);

        mul_mat_q4_xdna2_i8(
            w_gate,
            &act_in,
            &mut gate_buf[..cm * d_ff],
            d_ff,
            d_model,
            d_ff,
        );
        mul_mat_q4_xdna2_i8(w_up, &act_in, &mut up_buf[..cm * d_ff], d_ff, d_model, d_ff);

        // In-place SiLU(gate) * up inside the L2-resident chunk buffer
        gate_buf[..cm * d_ff]
            .par_iter_mut()
            .zip(up_buf[..cm * d_ff].par_iter())
            .for_each(|(g, &u)| {
                let gv = *g;
                let silu = gv / (1.0 + (-gv).exp());
                *g = silu * u;
            });

        let act_mid = quantize_activations_i8(&gate_buf[..cm * d_ff], cm, d_ff, d_ff);
        mul_mat_q4_xdna2_i8(
            w_down,
            &act_mid,
            &mut dst[m0 * d_model..(m0 + cm) * d_model],
            d_model,
            d_ff,
            d_model,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use q4_xdna2_abi::{tile_count, tiles_k};

    fn make_tiles(n: usize, k: usize, seed: usize) -> Vec<Q4Xdna2Tile> {
        let kt = tiles_k(k);
        let mut tiles = vec![Q4Xdna2Tile::zeroed(); tile_count(n, k)];
        for row in 0..n {
            for tk in 0..kt {
                let tile = &mut tiles[(row / 64) * kt + tk];
                tile.set_q4_0_scale(row % 64, 0, 0x2400);
                tile.set_q4_0_scale(row % 64, 1, 0x2400);
                for lk in 0..64 {
                    tile.set_q(row % 64, lk, ((row * 3 + tk * 7 + lk + seed) % 16) as u8);
                }
            }
        }
        tiles
    }

    #[test]
    fn test_fused_swiglu_matches_unfused_exact() {
        let (m, d_model, d_ff) = (96, 64, 128);
        let w_gate = make_tiles(d_ff, d_model, 1);
        let w_up = make_tiles(d_ff, d_model, 5);
        let w_down = make_tiles(d_model, d_ff, 9);

        let x: Vec<f32> = (0..m * d_model)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect();

        let mut fused_out = vec![0.0f32; m * d_model];
        fused_swiglu_q4_xdna2(
            &x,
            &w_gate,
            &w_up,
            &w_down,
            &mut fused_out,
            m,
            d_model,
            d_ff,
        );

        // Unfused reference
        let act_in = quantize_activations_i8(&x, m, d_model, d_model);
        let mut g = vec![0.0f32; m * d_ff];
        let mut u = vec![0.0f32; m * d_ff];
        mul_mat_q4_xdna2_i8(&w_gate, &act_in, &mut g, d_ff, d_model, d_ff);
        mul_mat_q4_xdna2_i8(&w_up, &act_in, &mut u, d_ff, d_model, d_ff);
        for i in 0..g.len() {
            g[i] = (g[i] / (1.0 + (-g[i]).exp())) * u[i];
        }
        let act_mid = quantize_activations_i8(&g, m, d_ff, d_ff);
        let mut ref_out = vec![0.0f32; m * d_model];
        mul_mat_q4_xdna2_i8(&w_down, &act_mid, &mut ref_out, d_model, d_ff, d_model);

        let max_err = fused_out
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err <= 1e-5, "fused SwiGLU max_err={max_err}");
    }
}
