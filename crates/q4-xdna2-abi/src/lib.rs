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
/// Super-tile tokens (input dimension M).
pub const Q4_XDNA2_TILE_M: usize = 64;
/// INT8 elements per activation tile (64 * 64).
pub const Q4_XDNA2_ACTIVATION_TILE_VALUES: usize = 4096;
/// Byte size of one activation tile: int8 activations and FP32 Q8_1 metadata.
pub const Q4_XDNA2_ACTIVATION_TILE_BYTES: usize = 5120;
/// DMA activation format version, independent of the weight format version.
pub const Q4_XDNA2_ACTIVATION_TILE_VERSION: u32 = 2;
/// Blocked floating-point activation streams for the native matrix kernels.
pub const Q4_XDNA2_ACTIVATION_FP_VERSION: u32 = 3;
pub const Q4_XDNA2_ACTIVATION_BFP16_BYTES: usize = 4608;
pub const Q4_XDNA2_ACTIVATION_BF16_BYTES: usize = 8192;

/// A BFP16 row inside an 8x8 activation microtile.
#[repr(C)]
pub struct Q4Xdna2Bfp16Block {
    pub exponent: u8,
    pub mantissas: [i8; 8],
}

impl Q4Xdna2Bfp16Block {
    /// Quantize a group of eight finite values to the native shared exponent.
    #[inline]
    pub fn pack<T: Copy + Into<f32>>(values: &[T; 8]) -> Option<Self> {
        let max_bits = values
            .iter()
            .map(|&value| value.into().to_bits() & 0x7fff_ffff)
            .max()
            .unwrap();
        let exponent = (max_bits >> 23).max(1);
        if exponent == 255 {
            return None;
        }
        let mantissas = values.map(|value| {
            let bits = value.into().to_bits();
            let exp = (bits >> 23) & 255;
            let significand = (bits & 0x7f_ffff) | (u32::from(exp != 0) << 23);
            // The signed mantissa has six fractional bits. Round to nearest even.
            let shift = 17 + exponent - exp.max(1);
            let rounded = if shift <= 24 {
                let truncated = significand >> shift;
                (significand + ((1 << (shift - 1)) - 1) + (truncated & 1)) >> shift
            } else {
                0
            };
            if bits >> 31 == 0 {
                rounded.min(127) as i8
            } else {
                -(rounded as i16) as i8
            }
        });
        Some(Self {
            exponent: exponent as u8,
            mantissas,
        })
    }
}

/// Both v3 layouts use [token block][K block][token lane][K lane].
#[repr(C)]
pub struct Q4Xdna2Bfp16ActivationTile {
    pub blocks: [Q4Xdna2Bfp16Block; 512],
}

/// One tile in the native four-strip weight order:
/// [16-row strip][8-column K block][8-row half-strip][row within half-strip].
/// Super-tiles use the same N-major, K-minor order as Q4_XDNA2.
#[repr(C, align(256))]
pub struct Bfp16Xdna2Tile {
    pub blocks: [Q4Xdna2Bfp16Block; 512],
}

pub const BFP16_XDNA2_TILE_BYTES: usize = 4608;

pub const Q2_XDNA2_TILE_BYTES: usize = 1536;

/// A 64x64 affine tile, ordered by N tile then K tile. Each 16-column
/// group stores one little-endian quant word and one coefficient byte per row.
/// The low and high halves of each factor word are the original f16 d and dmin.
#[repr(C, align(256))]
pub struct Q2Xdna2Tile {
    pub quants: [u32; 256],
    pub coefficients: [u8; 256],
    pub factors: [u32; 64],
}

impl Q2Xdna2Tile {
    pub const fn group_index(row: usize, group: usize) -> usize {
        group * Q4_XDNA2_TILE_N + row
    }

    pub fn dequantize(&self, row: usize, column: usize) -> f32 {
        let group = Self::group_index(row, column / 16);
        let q = (u32::from_le(self.quants[group]) >> (2 * (column % 16))) & 3;
        let coefficient = self.coefficients[group];
        let factors = u32::from_le(self.factors[row]);
        let scale = f16::from_bits(factors as u16).to_f32() * f32::from(coefficient & 15);
        let min = f16::from_bits((factors >> 16) as u16).to_f32() * f32::from(coefficient >> 4);
        scale * q as f32 - min
    }
}

const _: () = assert!(size_of::<Q2Xdna2Tile>() == Q2_XDNA2_TILE_BYTES);
const _: () = assert!(offset_of!(Q2Xdna2Tile, coefficients) == 1024);
const _: () = assert!(offset_of!(Q2Xdna2Tile, factors) == 1280);

/// Weight modes carried in the second reserved word of the GEMM control header.
pub const XDNA2_WEIGHT_MODE_Q4: u32 = 0;
pub const XDNA2_WEIGHT_MODE_BFP16: u32 = 1;
pub const XDNA2_WEIGHT_MODE_Q2: u32 = 2;

impl Bfp16Xdna2Tile {
    pub const fn block_index(row: usize, k_block: usize) -> usize {
        (row / 16 * 8 + k_block) * 16 + row % 16
    }
}

#[repr(C)]
pub struct Q4Xdna2Bf16ActivationTile {
    pub values: [u16; Q4_XDNA2_ACTIVATION_TILE_VALUES],
}

const _: () = assert!(size_of::<Q4Xdna2Bfp16ActivationTile>() == Q4_XDNA2_ACTIVATION_BFP16_BYTES);
const _: () = assert!(size_of::<Bfp16Xdna2Tile>() == BFP16_XDNA2_TILE_BYTES);
const _: () = assert!(size_of::<Q4Xdna2Bf16ActivationTile>() == Q4_XDNA2_ACTIVATION_BF16_BYTES);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ActivationFormat {
    Q8_1,
    Bfp16,
    Bf16,
}

impl ActivationFormat {
    pub const fn tile_bytes(self) -> usize {
        match self {
            Self::Q8_1 => Q4_XDNA2_ACTIVATION_TILE_BYTES,
            Self::Bfp16 => Q4_XDNA2_ACTIVATION_BFP16_BYTES,
            Self::Bf16 => Q4_XDNA2_ACTIVATION_BF16_BYTES,
        }
    }
}

/// Version of the runtime-shaped GEMM instruction template and control block.
pub const Q4_XDNA2_GEMM_RUNTIME_VERSION: u32 = 1;
pub const Q4_XDNA2_GEMM_CONTROL_BYTES: usize = 64;
/// Projection input order emitted by the NPU RMSNorm worker.
pub const Q4_XDNA2_GEMM_ROW_ACTIVATIONS: u32 = 1;
pub const Q4_XDNA2_RMS_WIDTH: usize = 2048;
pub const Q4_XDNA2_RMS_VERSION: u32 = 1;
pub const Q4_XDNA2_SWIGLU_WIDTH: usize = 2048;
pub const Q4_XDNA2_SWIGLU_HIDDEN: usize = 5632;
pub const Q4_XDNA2_SWIGLU_VERSION: u32 = 1;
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
/// Version of the quantization metadata in `Q4Xdna2Tile`.
pub const Q4_XDNA2_TILE_VERSION: u32 = 2;
/// Marks the first coefficient word of a Q4_K row.
pub const Q4_XDNA2_Q4_K_TAG: u16 = 0x8000;
/// Mask and shift for the two unsigned six-bit Q4_K multipliers in each coefficient word.
pub const Q4_XDNA2_MULTIPLIER_MASK: u16 = 0x3F;
pub const Q4_XDNA2_MIN_MULTIPLIER_SHIFT: u32 = 6;

/// Magic number for `XdnaVkSlabExport` ("XDNA").
pub const XDNA_VK_ABI_MAGIC: u32 = 0x5844_4E41;
/// ABI version for `XdnaVkSlabExport`.
pub const XDNA_VK_ABI_VERSION: u32 = 2;
/// Flag bit 0: tensor weights are repacked into `Q4_XDNA2` super-tiles.
pub const XDNA_VK_FLAG_Q4_XDNA2: u32 = 1 << 0;
/// Storage backed by amdxdna shmem pages, usable by the NPU's SVA mappings.
pub const XDNA_VK_FLAG_NPU_MAPPABLE: u32 = 1 << 1;
/// Flag bit 2: tensor weights are repacked into `BFP16_XDNA2` super-tiles.
pub const XDNA_VK_FLAG_BFP16_XDNA2: u32 = 1 << 2;
pub const XDNA_VK_FLAG_Q2_XDNA2: u32 = 1 << 3;

/// DMA payload for one 64-token by 64-activation block. Metadata is stored as
/// binary16-rounded Q8_1 scales and scaled sums, widened to FP32 for AIE.
#[repr(C)]
pub struct Q4Xdna2ActivationTile {
    pub values: [i8; Q4_XDNA2_ACTIVATION_TILE_VALUES],
    pub scales: [f32; Q4_XDNA2_GROUPS_PER_TILE],
    pub scaled_sums: [f32; Q4_XDNA2_GROUPS_PER_TILE],
}

/// One row of an NPU-packed activation tile. The DMA transposes complete rows
/// from the normalization worker into K-tile order.
#[repr(C)]
pub struct Q4Xdna2ActivationRow {
    pub values: [i8; Q4_XDNA2_TILE_K],
    pub scales: [f32; 2],
    pub scaled_sums: [f32; 2],
}

pub const Q4_XDNA2_ACTIVATION_ROW_BYTES: usize = 80;
const _: () = assert!(size_of::<Q4Xdna2ActivationRow>() == Q4_XDNA2_ACTIVATION_ROW_BYTES);

/// Shape header at the start of the runtime GEMM activation BO.
#[repr(C)]
pub struct Q4Xdna2GemmControl {
    pub k_tiles: u32,
    pub n_tiles: u32,
    pub input_layout: u32,
    pub reserved: [u32; 13],
}

const _: () = assert!(size_of::<Q4Xdna2GemmControl>() == Q4_XDNA2_GEMM_CONTROL_BYTES);

/// Canonical 64x64 `Q4_XDNA2` super-tile shared zero-copy between
/// AMD XDNA 2 (AIE2P) NPU prefill and RDNA 3.5 Vulkan decode.
///
/// Layout (2560 bytes, 256-byte aligned, 5.0 bits/weight):
/// - `qweights` (offset 0, 2048 bytes): 64 inner `8x8` micro-blocks in row-major
///   micro-block order `(mb_n * 8 + mb_k)`, each 32 bytes. Within each micro-block,
///   elements are row-major `(in_n, in_k)` with 2 unsigned 4-bit nibbles per byte
///   (low nibble = even `in_k`, high nibble = odd `in_k`).
/// - `scales` (offset 2048, 256 bytes): two IEEE-754 binary16 factors per row.
///   These are the two group scales for Q4_0, or the shared `d`, `dmin` for Q4_K.
/// - `mins` (offset 2304, 256 bytes): two coefficient words per row, zero for Q4_0.
///   For Q4_K, each word contains `sc` in bits 0–5 and `m` in bits 6–11.
///   Bit 15 of the first word tags the row as Q4_K; other high bits are reserved.
///
/// Dequantization in FP32: Q4_0 `(q - 8) * d`; Q4_K `q * (d * sc) - dmin * m`.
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

    /// Stores the original binary16 scale for a Q4_0 group.
    #[inline]
    pub fn set_q4_0_scale(&mut self, local_n: usize, g_k: usize, d_bits: u16) {
        let idx = group_index(local_n, g_k);
        self.scales[idx] = d_bits;
        self.mins[idx] = 0;
    }

    /// Stores the original binary16 factors and six-bit multipliers for a Q4_K row.
    #[inline]
    pub fn set_q4_k_row(&mut self, local_n: usize, d: u16, dmin: u16, sc: [u8; 2], m: [u8; 2]) {
        let idx = group_index(local_n, 0);
        self.scales[idx] = d;
        self.scales[idx + 1] = dmin;
        for group in 0..2 {
            debug_assert!(sc[group] < 64 && m[group] < 64);
            self.mins[idx + group] =
                u16::from(sc[group]) | (u16::from(m[group]) << Q4_XDNA2_MIN_MULTIPLIER_SHIFT);
        }
        self.mins[idx] |= Q4_XDNA2_Q4_K_TAG;
    }

    /// Returns the original six-bit scale and minimum multipliers for a Q4_K group.
    #[inline]
    pub fn q4_k_multipliers(&self, local_n: usize, g_k: usize) -> (u8, u8) {
        let packed = self.mins[group_index(local_n, g_k)];
        let sc = packed & Q4_XDNA2_MULTIPLIER_MASK;
        let m = (packed >> Q4_XDNA2_MIN_MULTIPLIER_SHIFT) & Q4_XDNA2_MULTIPLIER_MASK;
        (sc as u8, m as u8)
    }

    /// Returns the two group scales and offsets for the affine dot-product epilogue.
    #[inline]
    pub fn row_group_params(&self, local_n: usize) -> ([f32; 2], [f32; 2]) {
        let idx = group_index(local_n, 0);
        let d0 = f16::from_bits(self.scales[idx]).to_f32();
        let d1 = f16::from_bits(self.scales[idx + 1]).to_f32();
        if self.mins[idx] & Q4_XDNA2_Q4_K_TAG == 0 {
            return ([d0, d1], [-8.0 * d0, -8.0 * d1]);
        }
        let (sc0, m0) = self.q4_k_multipliers(local_n, 0);
        let (sc1, m1) = self.q4_k_multipliers(local_n, 1);
        (
            [d0 * f32::from(sc0), d0 * f32::from(sc1)],
            [-d1 * f32::from(m0), -d1 * f32::from(m1)],
        )
    }

    /// Dequantizes a single element at tile-local `(local_n, local_k)` to `f32`.
    #[inline]
    pub fn dequantize_elem(&self, local_n: usize, local_k: usize) -> f32 {
        let q = self.get_q(local_n, local_k) as f32;
        let (scale, min) = self.row_group_params(local_n);
        let group = local_k / Q4_XDNA2_GROUP_SIZE;
        q * scale[group] + min[group]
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
    assert!(size_of::<Q4Xdna2ActivationTile>() == Q4_XDNA2_ACTIVATION_TILE_BYTES);
    assert!(offset_of!(Q4Xdna2ActivationTile, scales) == 4096);
    assert!(offset_of!(Q4Xdna2ActivationTile, scaled_sums) == 4608);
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
        for (i, byte) in qs.iter_mut().enumerate() {
            let lo = (i as u8) & 0x0F;
            let hi = ((15 - i) as u8) & 0x0F;
            *byte = lo | (hi << 4);
        }

        let expected = reference_dequant_q4_0(d_bits, &qs);

        let mut tile = Q4Xdna2Tile::zeroed();
        let row = 7;
        tile.set_q4_0_scale(row, 0, d_bits);
        for (i, byte) in qs.into_iter().enumerate() {
            tile.set_q(row, i, byte & 0x0F);
            tile.set_q(row, i + 16, byte >> 4);
        }

        for (k, expected) in expected.into_iter().enumerate() {
            let got = tile.dequantize_elem(row, k);
            let diff = (got - expected).abs();
            assert!(
                diff <= 1e-6,
                "Q4_0 mismatch at k={k}: got={got}, expected={expected}, diff={diff}"
            );
        }
    }

    /// Reference GGUF Q4_K sub-block decode (for one 32-element sub-block).
    /// In Q4_K: w = d * sc * q - dmin * m, where q in 0..15, sc/m in 0..63.
    #[test]
    fn test_q4_k_subblock_roundtrip() {
        let d = f16::from_bits(0x1409);
        let dmin = f16::from_bits(0x1c01);
        let sc = 19u8;
        let m = 7u8;

        let eff_scale = d.to_f32() * f32::from(sc);
        let eff_min = -dmin.to_f32() * f32::from(m);

        let mut tile = Q4Xdna2Tile::zeroed();
        let row = 42;
        tile.set_q4_k_row(row, d.to_bits(), dmin.to_bits(), [0, sc], [0, m]);

        for i in 0..32 {
            let q = ((i * 5 + 3) % 16) as u8;
            tile.set_q(row, 32 + i, q);
        }

        for i in 0..32 {
            let q = ((i * 5 + 3) % 16) as f32;
            let got = tile.dequantize_elem(row, 32 + i);
            assert_eq!(got, q * eff_scale + eff_min, "Q4_K mismatch at i={i}");
        }
    }
}
