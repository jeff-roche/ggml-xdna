//! Runtime AIE2P DMA / Buffer Descriptor (BD) instruction patcher.
//!
//! Replaces static per-shape `insts.bin` files by patching loop counts,
//! tile dimensions `(M, K, N)`, and BO addresses at runtime so a single
//! universal `.xclbin` serves all transformer layers with zero reloads.

use q4_xdna2_abi::{tiles_k, tiles_n, Q4_XDNA2_TILE_BYTES};

/// AIE2P transaction opcode constants (NPU2 control packet format).
pub const OP_WRITE32: u32 = 0x0000_0000;
pub const OP_PATCH_BD: u32 = 0x0000_0006;
pub const OP_SYNC: u32 = 0x0000_0003;

/// Descriptor for a single GEMM dispatch `(M, K, N)` over shared `dma-buf` BOs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmDispatchParams {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub a_xdna_addr: u64,
    pub w_xdna_addr: u64,
    pub c_xdna_addr: u64,
    pub num_cols: u32,
}

/// Patched AIE2P DMA instruction buffer ready for `AMDXDNA_BO_CMD` submission.
#[derive(Clone, Debug)]
pub struct PatchedDmaInsts {
    pub words: Vec<u32>,
    pub m_tiles: u32,
    pub k_tiles: u32,
    pub n_tiles: u32,
}

/// Universal `.xclbin` runtime DMA patcher tracking reload counts (must remain 0 across layers).
pub struct DynamicDmaPatcher {
    loaded_cols: Option<u32>,
    xclbin_reloads: u64,
    dispatches: u64,
}

impl DynamicDmaPatcher {
    pub fn new() -> Self {
        Self {
            loaded_cols: None,
            xclbin_reloads: 0,
            dispatches: 0,
        }
    }

    pub fn xclbin_reloads(&self) -> u64 {
        self.xclbin_reloads
    }

    pub fn dispatches(&self) -> u64 {
        self.dispatches
    }

    /// Generates patched NPU2 BD + sync instructions for an arbitrary `(M, K, N)` GEMM shape
    /// using a single universal `.xclbin` per column configuration.
    pub fn patch_gemm(&mut self, p: GemmDispatchParams) -> PatchedDmaInsts {
        match self.loaded_cols {
            None => self.loaded_cols = Some(p.num_cols),
            Some(cols) if cols != p.num_cols => {
                self.loaded_cols = Some(p.num_cols);
                self.xclbin_reloads += 1;
            }
            Some(_) => {}
        }
        self.dispatches += 1;

        let m_tiles = (p.m as usize).div_ceil(64) as u32;
        let k_tiles = tiles_k(p.k as usize) as u32;
        let n_tiles = tiles_n(p.n as usize) as u32;

        let a_bytes = (m_tiles * 64 * k_tiles * 64) as u32;
        let w_bytes = (n_tiles * k_tiles * Q4_XDNA2_TILE_BYTES as u32) as u32;
        let c_bytes = (m_tiles * 64 * n_tiles * 64 * 4) as u32;

        // Emit compact NPU2 transaction stream:
        // Header (major=1, minor=0, cols, opcode_count=4) + 3 BD patches (A, W, C) + 1 ShimDMA sync.
        let mut words = Vec::with_capacity(32);
        words.push((1u32 << 24) | (p.num_cols & 0xFF)); // txn header
        words.push(4); // 3 BD patches + 1 sync

        // BD 0: Input activations A_i8
        emit_bd_patch(&mut words, 0, p.a_xdna_addr, a_bytes, m_tiles, k_tiles);
        // BD 1: Q4_XDNA2 weight tiles W
        emit_bd_patch(&mut words, 1, p.w_xdna_addr, w_bytes, n_tiles, k_tiles);
        // BD 2: Output activations C
        emit_bd_patch(&mut words, 2, p.c_xdna_addr, c_bytes, m_tiles, n_tiles);
        // ShimDMA completion sync
        words.push(OP_SYNC);
        words.push(p.num_cols);
        words.push(m_tiles * n_tiles);

        PatchedDmaInsts {
            words,
            m_tiles,
            k_tiles,
            n_tiles,
        }
    }
}

impl Default for DynamicDmaPatcher {
    fn default() -> Self {
        Self::new()
    }
}

fn emit_bd_patch(
    out: &mut Vec<u32>,
    bd_id: u32,
    addr: u64,
    byte_len: u32,
    outer_iters: u32,
    inner_iters: u32,
) {
    out.push(OP_PATCH_BD | (bd_id << 16));
    out.push((addr & 0xFFFF_FFFF) as u32);
    out.push((addr >> 32) as u32);
    out.push(byte_len);
    out.push(outer_iters);
    out.push(inner_iters);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero_xclbin_reloads_across_64_layer_prefill() {
        let mut patcher = DynamicDmaPatcher::new();
        // Simulate 64 transformer layers with 7 distinct projection shapes each (Q, K, V, O, gate, up, down).
        let shapes: [(u32, u32, u32); 7] = [
            (2048, 5120, 5120),  // Q
            (2048, 5120, 1024),  // K
            (2048, 5120, 1024),  // V
            (2048, 5120, 5120),  // O
            (2048, 5120, 17408), // gate
            (2048, 5120, 17408), // up
            (2048, 17408, 5120), // down
        ];
        for layer in 0..64u64 {
            for (proj, &(m, k, n)) in shapes.iter().enumerate() {
                let insts = patcher.patch_gemm(GemmDispatchParams {
                    m,
                    k,
                    n,
                    a_xdna_addr: 0x1_0000_0000 + layer * 0x1000,
                    w_xdna_addr: 0x2_0000_0000 + (layer * 7 + proj as u64) * 0x100000,
                    c_xdna_addr: 0x3_0000_0000 + layer * 0x1000,
                    num_cols: 8,
                });
                assert!(!insts.words.is_empty());
                assert_eq!(insts.m_tiles, m.div_ceil(64));
                assert_eq!(insts.k_tiles, k.div_ceil(64));
                assert_eq!(insts.n_tiles, n.div_ceil(64));
            }
        }
        assert_eq!(patcher.dispatches(), 64 * 7);
        assert_eq!(patcher.xclbin_reloads(), 0);
    }
}
