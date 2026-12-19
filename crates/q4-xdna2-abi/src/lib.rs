#![no_std]

//! Single source of truth for the `Q4_XDNA2` binary weight layout and
//! `ggml-vulkan` <-> `libggml-xdna.so` C ABI.
//!
//! All `#[repr(C)]` definitions here are exported to
//! `crates/q4-xdna2-abi/include/q4_xdna2_layout.h` via `cbindgen`.

use core::mem::{align_of, offset_of, size_of};
use half::f16;

/// Super-tile rows (output dimension N).
pub const Q4_XDNA2_TILE_N: usize = 64;
/// Super-tile columns (reduction dimension K).
pub const Q4_XDNA2_TILE_K: usize = 64;
/// Inner AIE2P micro-block rows.
pub const Q4_XDNA2_MICRO_N: usize = 8;
/// Inner AIE2P micro-block columns.
pub const Q4_XDNA2_MICRO_K: usize = 8;
/// Quantization group size along K (matches Q4_0 and Q4_K sub-blocks).
pub const Q4_XDNA2_GROUP_SIZE: usize = 32;
/// Number of affine quantization groups per 64x64 super-tile (64 * 64 / 32).
pub const Q4_XDNA2_GROUPS_PER_TILE: usize = 128;
/// Byte size of packed 4-bit weights per 64x64 super-tile (64 * 64 / 2).
pub const Q4_XDNA2_QWEIGHTS_BYTES: usize = 2048;
/// Exact byte size of one `Q4Xdna2Tile` (2048 + 256 + 256).
pub const Q4_XDNA2_TILE_BYTES: usize = 2560;
/// Alignment in bytes of `Q4Xdna2Tile`.
pub const Q4_XDNA2_TILE_ALIGN: usize = 256;

/// Magic number for `XdnaVkSlabExport` ("XDNA").
pub const XDNA_VK_ABI_MAGIC: u32 = 0x5844_4E41;
/// ABI version for `XdnaVkSlabExport`.
pub const XDNA_VK_ABI_VERSION: u32 = 1;
/// Flag bit 0: tensor weights are repacked into `Q4_XDNA2` super-tiles.
pub const XDNA_VK_FLAG_Q4_XDNA2: u32 = 1 << 0;

/// Canonical 64x64 `Q4_XDNA2` super-tile shared zero-copy between
/// AMD XDNA 2 (AIE2P) NPU prefill and RDNA 3.5 Vulkan decode.
///
/// Layout (2560 bytes, 256-byte aligned, 5.0 bits/weight):
/// - `qweights` (offset 0, 2048 bytes): 64 inner `8x8` micro-blocks in row-major
///   micro-block order `(mb_n * 8 + mb_k)`, each 32 bytes. Within each micro-block,
///   elements are row-major `(in_n, in_k)` with 2 unsigned 4-bit nibbles per byte
///   (low nibble = even `in_k`, high nibble = odd `in_k`).
/// - `scales` (offset 2048, 256 bytes): 128 IEEE-754 `f16` scale values (`u16` bits),
///   indexed by `local_n * 2 + (local_k / 32)`.
/// - `mins` (offset 2304, 256 bytes): 128 IEEE-754 `f16` min/zero-point offset values
///   (`u16` bits), indexed by `local_n * 2 + (local_k / 32)`.
///
/// Dequantization: `w = (q as f32) * f16::from_bits(scale).to_f32() + f16::from_bits(min).to_f32()`
#[repr(C, align(256))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4Xdna2Tile {
    pub qweights: [u8; Q4_XDNA2_QWEIGHTS_BYTES],
    pub scales: [u16; Q4_XDNA2_GROUPS_PER_TILE],
    pub mins: [u16; Q4_XDNA2_GROUPS_PER_TILE],
}

impl Q4Xdna2Tile {
    /// Returns a zero-initialized tile (used for trailing padding when N or K % 64 != 0).
    pub const fn zeroed() -> Self {
        Self {
            qweights: [0u8; Q4_XDNA2_QWEIGHTS_BYTES],
            scales: [0u16; Q4_XDNA2_GROUPS_PER_TILE],
            mins: [0u16; Q4_XDNA2_GROUPS_PER_TILE],
        }
    }

    /// Sets the unsigned 4-bit quantized weight `q` (0..=15) at tile-local `(local_n, local_k)`.
    #[inline]
    pub fn set_q(&mut self, local_n: usize, local_k: usize, q: u8) {
        debug_assert!(local_n < Q4_XDNA2_TILE_N && local_k < Q4_XDNA2_TILE_K);
        debug_assert!(q < 16);
        let byte_idx = qweight_byte_offset(local_n, local_k);
        let q = q & 0x0F;
        if (local_k & 1) == 0 {
            self.qweights[byte_idx] = (self.qweights[byte_idx] & 0xF0) | q;
        } else {
            self.qweights[byte_idx] = (self.qweights[byte_idx] & 0x0F) | (q << 4);
        }
    }

    /// Reads the unsigned 4-bit quantized weight `q` (0..=15) at tile-local `(local_n, local_k)`.
    #[inline]
    pub fn get_q(&self, local_n: usize, local_k: usize) -> u8 {
        debug_assert!(local_n < Q4_XDNA2_TILE_N && local_k < Q4_XDNA2_TILE_K);
        let byte_idx = qweight_byte_offset(local_n, local_k);
        let b = self.qweights[byte_idx];
        if (local_k & 1) == 0 {
            b & 0x0F
        } else {
            (b >> 4) & 0x0F
        }
    }

    /// Sets the `(scale, min)` affine parameters (as `f32`, stored as IEEE-754 `f16` bits)
    /// for tile-local row `local_n` (`0..64`) and group `g_k` (`0` for `k in 0..32`, `1` for `k in 32..64`).
    #[inline]
    pub fn set_group_params(&mut self, local_n: usize, g_k: usize, scale: f32, min: f32) {
        let idx = group_index(local_n, g_k);
        self.scales[idx] = f16::from_f32(scale).to_bits();
        self.mins[idx] = f16::from_f32(min).to_bits();
    }

    /// Sets the raw IEEE-754 `f16` bit patterns for `(scale_bits, min_bits)`.
    #[inline]
    pub fn set_group_params_bits(&mut self, local_n: usize, g_k: usize, scale_bits: u16, min_bits: u16) {
        let idx = group_index(local_n, g_k);
        self.scales[idx] = scale_bits;
        self.mins[idx] = min_bits;
    }

    /// Dequantizes a single element at tile-local `(local_n, local_k)` to `f32`.
    #[inline]
    pub fn dequantize_elem(&self, local_n: usize, local_k: usize) -> f32 {
        let q = self.get_q(local_n, local_k) as f32;
        let idx = group_index(local_n, local_k / Q4_XDNA2_GROUP_SIZE);
        let scale = f16::from_bits(self.scales[idx]).to_f32();
        let min = f16::from_bits(self.mins[idx]).to_f32();
        q * scale + min
    }
}

/// C ABI descriptor exported by patched `ggml-vulkan` via `ggml_vk_export_dmabuf()`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XdnaVkSlabExport {
    pub magic: u32,
    pub version: u32,
    pub dmabuf_fd: i32,
    pub byte_offset: u64,
    pub byte_size: u64,
    pub syncobj_handle: u32,
    pub flags: u32,
}

impl XdnaVkSlabExport {
    #[inline]
    pub const fn is_valid(&self) -> bool {
        self.magic == XDNA_VK_ABI_MAGIC
            && self.version == XDNA_VK_ABI_VERSION
            && self.dmabuf_fd >= 0
    }

    #[inline]
    pub const fn is_q4_xdna2(&self) -> bool {
        (self.flags & XDNA_VK_FLAG_Q4_XDNA2) != 0
    }
}

/// Number of `64`-element super-tiles along dimension `n` (ceil division).
#[inline]
pub const fn tiles_n(n: usize) -> usize {
    n.div_ceil(Q4_XDNA2_TILE_N)
}

/// Number of `64`-element super-tiles along dimension `k` (ceil division).
#[inline]
pub const fn tiles_k(k: usize) -> usize {
    k.div_ceil(Q4_XDNA2_TILE_K)
}

/// Total number of `Q4Xdna2Tile` entries for a weight matrix `[N, K]`.
#[inline]
pub const fn tile_count(n: usize, k: usize) -> usize {
    tiles_n(n) * tiles_k(k)
}

/// Total byte size of a `Q4_XDNA2`-repacked `[N, K]` weight matrix.
#[inline]
pub const fn repacked_byte_size(n: usize, k: usize) -> usize {
    tile_count(n, k) * Q4_XDNA2_TILE_BYTES
}

/// Tile-major linear index: `tn * tiles_k(k) + tk`.
#[inline]
pub const fn tile_index(tn: usize, tk: usize, k_tiles: usize) -> usize {
    tn * k_tiles + tk
}

/// Byte offset inside `Q4Xdna2Tile::qweights` for tile-local `(local_n, local_k)`.
#[inline]
pub const fn qweight_byte_offset(local_n: usize, local_k: usize) -> usize {
    let mb_n = local_n / Q4_XDNA2_MICRO_N;
    let mb_k = local_k / Q4_XDNA2_MICRO_K;
    let in_n = local_n % Q4_XDNA2_MICRO_N;
    let in_k = local_k % Q4_XDNA2_MICRO_K;
    let mb_idx = mb_n * (Q4_XDNA2_TILE_K / Q4_XDNA2_MICRO_K) + mb_k;
    mb_idx * 32 + in_n * 4 + (in_k / 2)
}

/// Index into `Q4Xdna2Tile::scales` and `mins` for tile-local row `local_n` (`0..64`)
/// and K-group `g_k` (`0..2`).
#[inline]
pub const fn group_index(local_n: usize, g_k: usize) -> usize {
    local_n * (Q4_XDNA2_TILE_K / Q4_XDNA2_GROUP_SIZE) + g_k
}

// Compile-time ABI layout invariants (WP-01 exit criteria).
const _: () = {
    assert!(size_of::<Q4Xdna2Tile>() == 2560);
    assert!(align_of::<Q4Xdna2Tile>() == 256);
    assert!(offset_of!(Q4Xdna2Tile, qweights) == 0);
    assert!(offset_of!(Q4Xdna2Tile, scales) == 2048);
    assert!(offset_of!(Q4Xdna2Tile, mins) == 2304);

    assert!(size_of::<XdnaVkSlabExport>() == 40);
    assert!(offset_of!(XdnaVkSlabExport, magic) == 0);
    assert!(offset_of!(XdnaVkSlabExport, version) == 4);
    assert!(offset_of!(XdnaVkSlabExport, dmabuf_fd) == 8);
    assert!(offset_of!(XdnaVkSlabExport, byte_offset) == 16);
    assert!(offset_of!(XdnaVkSlabExport, byte_size) == 24);
    assert!(offset_of!(XdnaVkSlabExport, syncobj_handle) == 32);
    assert!(offset_of!(XdnaVkSlabExport, flags) == 36);
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference GGUF Q4_0 block: 2-byte f16 scale `d` + 16 bytes (32 nibbles).
    /// Low nibbles are elements 0..16, high nibbles are elements 16..32.
    fn reference_dequant_q4_0(d_bits: u16, qs: &[u8; 16]) -> [f32; 32] {
        let d = f16::from_bits(d_bits).to_f32();
        let mut out = [0.0f32; 32];
        for i in 0..16 {
            let lo = (qs[i] & 0x0F) as i32 - 8;
            let hi = ((qs[i] >> 4) & 0x0F) as i32 - 8;
            out[i] = (lo as f32) * d;
            out[i + 16] = (hi as f32) * d;
        }
        out
    }

    #[test]
    fn test_layout_invariants() {
        assert_eq!(size_of::<Q4Xdna2Tile>(), Q4_XDNA2_TILE_BYTES);
        assert_eq!(align_of::<Q4Xdna2Tile>(), Q4_XDNA2_TILE_ALIGN);
        assert_eq!(offset_of!(Q4Xdna2Tile, qweights), 0);
        assert_eq!(offset_of!(Q4Xdna2Tile, scales), 2048);
        assert_eq!(offset_of!(Q4Xdna2Tile, mins), 2304);
    }

    #[test]
    fn test_tile_indexing_helpers() {
        assert_eq!(tiles_n(64), 1);
        assert_eq!(tiles_n(65), 2);
        assert_eq!(tiles_k(4096), 64);
        assert_eq!(tile_count(4096, 4096), 4096);
        assert_eq!(repacked_byte_size(64, 64), 2560);
        assert_eq!(tile_index(3, 5, 64), 3 * 64 + 5);
    }

    #[test]
    fn test_q4_0_roundtrip_exact() {
        let d_bits = f16::from_f32(0.125).to_bits();
        let mut qs = [0u8; 16];
        for i in 0..16 {
            let lo = (i as u8) & 0x0F;
            let hi = ((15 - i) as u8) & 0x0F;
            qs[i] = lo | (hi << 4);
        }

        let expected = reference_dequant_q4_0(d_bits, &qs);

        let mut tile = Q4Xdna2Tile::zeroed();
        let row = 7;
        let d = f16::from_bits(d_bits).to_f32();
        tile.set_group_params(row, 0, d, -8.0 * d);
        for i in 0..16 {
            tile.set_q(row, i, qs[i] & 0x0F);
            tile.set_q(row, i + 16, (qs[i] >> 4) & 0x0F);
        }

        for k in 0..32 {
            let got = tile.dequantize_elem(row, k);
            let diff = (got - expected[k]).abs();
            assert!(
                diff <= 1e-6,
                "Q4_0 mismatch at k={k}: got={got}, expected={}, diff={diff}",
                expected[k]
            );
        }
    }

    /// Reference GGUF Q4_K sub-block decode (for one 32-element sub-block).
    /// In Q4_K: w = d * sc * q - dmin * m, where q in 0..15, sc/m in 0..63.
    #[test]
    fn test_q4_k_subblock_roundtrip() {
        let d = f16::from_f32(0.03125).to_f32();
        let dmin = f16::from_f32(0.015625).to_f32();
        let sc = 19u8;
        let m = 7u8;

        let eff_scale = d * (sc as f32);
        let eff_min = -(dmin * (m as f32));

        let mut tile = Q4Xdna2Tile::zeroed();
        let row = 42;
        let g_k = 1; // k in 32..64
        tile.set_group_params(row, g_k, eff_scale, eff_min);

        for i in 0..32 {
            let q = ((i * 5 + 3) % 16) as u8;
            tile.set_q(row, 32 + i, q);
        }

        let scale_f16 = f16::from_f32(eff_scale).to_f32();
        let min_f16 = f16::from_f32(eff_min).to_f32();
        for i in 0..32 {
            let q = ((i * 5 + 3) % 16) as f32;
            let expected_exact = q * eff_scale + eff_min;
            let expected_f16 = q * scale_f16 + min_f16;
            let got = tile.dequantize_elem(row, 32 + i);
            assert_eq!(got, expected_f16);
            assert!(
                (got - expected_exact).abs() <= 1e-4,
                "Q4_K mismatch at i={i}: got={got}, expected={expected_exact}"
            );
        }
    }
}
