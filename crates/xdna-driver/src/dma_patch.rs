//! Shape fields in the compiler-generated AIE2P runtime GEMM transactions.
//!
//! The compiler fixes the program, DMA topology and descriptor registers.
//! Dispatch patches transfer lengths, activation replay, stripe offsets and
//! output strides. Lengths and strides in descriptors are shim-DMA words.

use q4_xdna2_abi::{
    ActivationFormat, Q4Xdna2GemmControl, BFP16_XDNA2_TILE_BYTES, MXFP4_XDNA2_TILE_BYTES,
    Q2_XDNA2_TILE_BYTES, Q4_XDNA2_ACTIVATION_TILE_BYTES, Q4_XDNA2_CONTROL_RESERVED_N_TILES_RIGHT,
    Q4_XDNA2_TILE_BYTES, Q4_XDNA2_TILE_K, Q4_XDNA2_TILE_M, Q4_XDNA2_TILE_N, Q4_XDNA2_V3_TILE_BYTES,
    XDNA2_WEIGHT_MODE_BFP16, XDNA2_WEIGHT_MODE_MXFP4, XDNA2_WEIGHT_MODE_Q2, XDNA2_WEIGHT_MODE_Q4,
    XDNA2_WEIGHT_MODE_Q4_V3,
};

use crate::{Result, XdnaError};

const CONTROL_BD_LENGTH: usize = 32;
const ACTIVATION_BD_LENGTH: usize = 152;
const ACTIVATION_QUEUE: usize = 248;
const WEIGHT_BD_LENGTH: usize = 272;
const OUTPUT_BD_LENGTH: usize = 392;
const OUTPUT_D1: usize = 408;
const OUTPUT_D2: usize = 412;
const D1_WRAP: u32 = 0x3ff << 20;
const DMA_STEP: u32 = 0xfffff;
const QUEUE_REPEAT: u32 = 0xff << 16;
const ARRAY_REFERENCE_K: usize = 2048;
const ARRAY_REFERENCE_N: usize = 2048;
// One block write, DDR patch, mask poll and queue push, followed by the
// completion waits after all activation, weight and output transfers are queued.
const ARRAY_TRANSFER_BYTES: usize = 148;
const ARRAY_WAIT_BYTES: usize = 16;
const ARRAY_LENGTH: usize = 16;
const ARRAY_QUEUE: usize = 140;
const ARRAY_OUTPUT_D1: usize = 32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ArrayWeights {
    Q4,
    Q4V3,
    Mxfp4,
    Bfp16,
    Q2,
    Unified,
}

impl ArrayWeights {
    pub fn reference_mode(self) -> u32 {
        match self {
            Self::Q4 | Self::Unified => XDNA2_WEIGHT_MODE_Q4,
            Self::Q4V3 => XDNA2_WEIGHT_MODE_Q4_V3,
            Self::Mxfp4 => XDNA2_WEIGHT_MODE_MXFP4,
            Self::Bfp16 => XDNA2_WEIGHT_MODE_BFP16,
            Self::Q2 => XDNA2_WEIGHT_MODE_Q2,
        }
    }

    pub fn tile_bytes(self) -> usize {
        weight_tile_bytes(self.reference_mode())
    }
}

fn weight_tile_bytes(mode: u32) -> usize {
    match mode {
        XDNA2_WEIGHT_MODE_Q2 => Q2_XDNA2_TILE_BYTES,
        XDNA2_WEIGHT_MODE_BFP16 => BFP16_XDNA2_TILE_BYTES,
        XDNA2_WEIGHT_MODE_Q4_V3 => Q4_XDNA2_V3_TILE_BYTES,
        XDNA2_WEIGHT_MODE_MXFP4 => MXFP4_XDNA2_TILE_BYTES,
        _ => Q4_XDNA2_TILE_BYTES,
    }
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

pub struct RuntimeGemmShape {
    k_tiles: u32,
    n_tiles: u32,
    columns: u32,
    format: ActivationFormat,
    weight_mode: u32,
    pub(crate) activation_bytes: usize,
    pub(crate) weight_bytes: usize,
    pub(crate) output_bytes: usize,
}

impl RuntimeGemmShape {
    pub fn new(k: usize, n: usize) -> Option<Self> {
        Self::for_columns(k, n, 1)
    }

    pub fn for_columns(k: usize, n: usize, columns: u32) -> Option<Self> {
        Self::for_format(k, n, columns, ActivationFormat::Q8_1)
    }

    pub fn for_format(k: usize, n: usize, columns: u32, format: ActivationFormat) -> Option<Self> {
        Self::for_weight_mode(k, n, columns, format, XDNA2_WEIGHT_MODE_Q4)
    }

    pub fn for_bfp16_weights(k: usize, n: usize) -> Option<Self> {
        Self::for_weight_mode(k, n, 8, ActivationFormat::Bfp16, XDNA2_WEIGHT_MODE_BFP16)
    }

    pub fn for_bfp16_weights_with_format(
        k: usize,
        n: usize,
        format: ActivationFormat,
    ) -> Option<Self> {
        Self::for_weight_mode(k, n, 8, format, XDNA2_WEIGHT_MODE_BFP16)
    }

    pub fn for_q2_weights(k: usize, n: usize) -> Option<Self> {
        if !k.is_multiple_of(256) {
            return None;
        }
        Self::for_weight_mode(k, n, 8, ActivationFormat::Bfp16, XDNA2_WEIGHT_MODE_Q2)
    }

    pub fn for_q4v3_weights_with_format(
        k: usize,
        n: usize,
        format: ActivationFormat,
    ) -> Option<Self> {
        if !k.is_multiple_of(256) {
            return None;
        }
        Self::for_weight_mode(k, n, 8, format, XDNA2_WEIGHT_MODE_Q4_V3)
    }

    pub fn for_mxfp4_weights_with_format(
        k: usize,
        n: usize,
        format: ActivationFormat,
    ) -> Option<Self> {
        if !k.is_multiple_of(256) {
            return None;
        }
        Self::for_weight_mode(k, n, 8, format, XDNA2_WEIGHT_MODE_MXFP4)
    }

    pub fn for_weight_mode(
        k: usize,
        n: usize,
        columns: u32,
        format: ActivationFormat,
        weight_mode: u32,
    ) -> Option<Self> {
        if k == 0
            || !k.is_multiple_of(Q4_XDNA2_TILE_K)
            || n == 0
            || !n.is_multiple_of(Q4_XDNA2_TILE_N)
        {
            return None;
        }
        let k_tiles = u32::try_from(k / Q4_XDNA2_TILE_K).ok()?;
        let n_tiles = u32::try_from(n / Q4_XDNA2_TILE_N).ok()?;
        if !matches!(columns, 1 | 4 | 8)
            || (columns == 1 && format != ActivationFormat::Q8_1)
            || n_tiles % columns != 0
            || n_tiles / columns - 1 > QUEUE_REPEAT >> 16
            || n - 1 > DMA_STEP as usize
        {
            return None;
        }
        let activation_bytes = (k_tiles as usize).checked_mul(format.tile_bytes())?;
        activation_bytes.checked_add(format.tile_bytes())?;
        let weight_bytes = (k_tiles as usize)
            .checked_mul(n_tiles as usize)?
            .checked_mul(weight_tile_bytes(weight_mode))?;
        let output_bytes = n.checked_mul(Q4_XDNA2_TILE_M * 4)?;
        u32::try_from(activation_bytes.max(weight_bytes).max(output_bytes) / 4).ok()?;
        Some(Self {
            k_tiles,
            n_tiles,
            columns,
            format,
            weight_mode,
            activation_bytes,
            weight_bytes,
            output_bytes,
        })
    }

    pub fn activation_bo_bytes(&self) -> usize {
        self.activation_bytes + self.format.slice_bytes()
    }

    /// Byte stride between group headers.
    /// For ABI v3, a group occupies one slot per 64-token tile even though it
    /// transfers only one control header. For ABI v4 (row-sliced), a group has
    /// one 1,152 B control header followed by four contiguous row-slice planes.
    pub fn activation_group_stride(&self, token_tiles: usize) -> usize {
        if self.format.slices() > 1 {
            self.format.slice_bytes() + self.activation_bytes * token_tiles
        } else {
            self.activation_bo_bytes() * token_tiles
        }
    }

    /// Bytes per ShimDMA activation channel in one group of `token_tiles` blocks.
    pub fn activation_plane_bytes(&self, token_tiles: usize) -> usize {
        (self.activation_bytes / self.format.slices()) * token_tiles
    }

    /// Minimum activation binding length for `blocks` 64-token tiles.
    pub fn required_activation_bytes(&self, blocks: usize, token_tiles: usize) -> Option<usize> {
        if self.format.slices() > 1 {
            blocks
                .div_ceil(token_tiles)
                .checked_mul(self.activation_group_stride(token_tiles))
        } else {
            self.activation_bo_bytes().checked_mul(blocks)
        }
    }

    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    pub fn control(&self) -> Q4Xdna2GemmControl {
        let mut reserved = [0; 13];
        reserved[1] = self.weight_mode;
        let k_tiles = if matches!(
            self.weight_mode,
            XDNA2_WEIGHT_MODE_Q4_V3 | XDNA2_WEIGHT_MODE_MXFP4
        ) {
            self.k_tiles / 4
        } else {
            self.k_tiles
        };
        Q4Xdna2GemmControl {
            k_tiles,
            n_tiles: self.n_tiles / self.columns,
            input_layout: 0,
            reserved,
        }
    }
}

/// Shape descriptor for WP-25 Dual-`4×4` split-broadcast PDIs (`n_align = 256`).
/// Covers Mode 1 (odd-256 single matrix), Mode 2 (spatial dual-sibling `P_L ‖ P_R`),
/// and Mode 3 (wide `N % 512 == 0` single matrix with 8-channel activation DMA).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DualGemmShape {
    pub k_tiles: u32,
    pub ns_left: u32,
    pub ns_right: u32,
    pub stride_left: u32,
    pub stride_right: u32,
    pub format: ActivationFormat,
    pub weight_mode: u32,
    pub activation_bytes: usize,
    pub weight_bytes_left: usize,
    pub weight_bytes_right: usize,
    pub output_stride_bytes_left: usize,
    pub output_stride_bytes_right: usize,
}

impl DualGemmShape {
    /// Mode 1 (odd-256) or Mode 3 (wide 512-aligned) single-matrix dispatch (`N % 256 == 0, N >= 512`).
    pub fn single(k: usize, n: usize, format: ActivationFormat, weight_mode: u32) -> Option<Self> {
        if n < 512 || !n.is_multiple_of(256) {
            return None;
        }
        let half_blocks = u32::try_from(n / 256).ok()?;
        let ns_left = half_blocks.div_ceil(2);
        let ns_right = half_blocks - ns_left;
        let stride = u32::try_from(n).ok()?;
        Self::build(k, ns_left, ns_right, stride, stride, format, weight_mode)
    }

    /// Mode 2 spatial dual-sibling dispatch (`P_L(x) ‖ P_R(x)`, `N_L % 256 == 0`, `N_R % 256 == 0`).
    pub fn pair(
        k: usize,
        n_left: usize,
        n_right: usize,
        format: ActivationFormat,
        weight_mode: u32,
    ) -> Option<Self> {
        if n_left < 256
            || n_right < 256
            || !n_left.is_multiple_of(256)
            || !n_right.is_multiple_of(256)
        {
            return None;
        }
        let ns_left = u32::try_from(n_left / 256).ok()?;
        let ns_right = u32::try_from(n_right / 256).ok()?;
        let stride_left = u32::try_from(n_left).ok()?;
        let stride_right = u32::try_from(n_right).ok()?;
        Self::build(
            k,
            ns_left,
            ns_right,
            stride_left,
            stride_right,
            format,
            weight_mode,
        )
    }

    fn build(
        k: usize,
        ns_left: u32,
        ns_right: u32,
        stride_left: u32,
        stride_right: u32,
        format: ActivationFormat,
        weight_mode: u32,
    ) -> Option<Self> {
        if k == 0
            || !k.is_multiple_of(Q4_XDNA2_TILE_K)
            || format != ActivationFormat::Bfp16RowSlice
            || ns_left == 0
            || ns_right == 0
            || ns_left - 1 > QUEUE_REPEAT >> 16
            || ns_right - 1 > QUEUE_REPEAT >> 16
            || stride_left == 0
            || stride_right == 0
            || stride_left - 1 > DMA_STEP
            || stride_right - 1 > DMA_STEP
        {
            return None;
        }
        if matches!(
            weight_mode,
            XDNA2_WEIGHT_MODE_Q4_V3 | XDNA2_WEIGHT_MODE_MXFP4 | XDNA2_WEIGHT_MODE_Q2
        ) && !k.is_multiple_of(256)
        {
            return None;
        }
        let k_tiles = u32::try_from(k / Q4_XDNA2_TILE_K).ok()?;
        let activation_bytes = (k_tiles as usize).checked_mul(format.tile_bytes())?;
        activation_bytes.checked_add(format.slice_bytes())?;
        let tile_b = weight_tile_bytes(weight_mode);
        let weight_bytes_left = (k_tiles as usize)
            .checked_mul(ns_left as usize * 4)?
            .checked_mul(tile_b)?;
        let weight_bytes_right = (k_tiles as usize)
            .checked_mul(ns_right as usize * 4)?
            .checked_mul(tile_b)?;
        let output_stride_bytes_left = (stride_left as usize).checked_mul(Q4_XDNA2_TILE_M * 4)?;
        let output_stride_bytes_right = (stride_right as usize).checked_mul(Q4_XDNA2_TILE_M * 4)?;
        u32::try_from(
            activation_bytes
                .max(weight_bytes_left)
                .max(weight_bytes_right)
                .max(output_stride_bytes_left)
                .max(output_stride_bytes_right)
                / 4,
        )
        .ok()?;
        Some(Self {
            k_tiles,
            ns_left,
            ns_right,
            stride_left,
            stride_right,
            format,
            weight_mode,
            activation_bytes,
            weight_bytes_left,
            weight_bytes_right,
            output_stride_bytes_left,
            output_stride_bytes_right,
        })
    }

    pub fn activation_group_stride(&self, token_tiles: usize) -> usize {
        self.format.slice_bytes() + self.activation_bytes * token_tiles
    }

    pub fn activation_plane_bytes(&self, token_tiles: usize) -> usize {
        (self.activation_bytes / self.format.slices()) * token_tiles
    }

    pub fn required_activation_bytes(&self, blocks: usize, token_tiles: usize) -> Option<usize> {
        blocks
            .div_ceil(token_tiles)
            .checked_mul(self.activation_group_stride(token_tiles))
    }

    pub fn left_output_row_bytes(&self) -> usize {
        (self.ns_left as usize) * 256 * 4
    }

    pub fn control(&self) -> Q4Xdna2GemmControl {
        let mut reserved = [0; 13];
        reserved[1] = self.weight_mode;
        reserved[Q4_XDNA2_CONTROL_RESERVED_N_TILES_RIGHT] = self.ns_right;
        let k_tiles = if matches!(
            self.weight_mode,
            XDNA2_WEIGHT_MODE_Q4_V3 | XDNA2_WEIGHT_MODE_MXFP4
        ) {
            self.k_tiles / 4
        } else {
            self.k_tiles
        };
        Q4Xdna2GemmControl {
            k_tiles,
            n_tiles: self.ns_left,
            input_layout: 0,
            reserved,
        }
    }
}

pub(crate) struct RuntimeDma {
    columns: u32,
    split_broadcast: u32,
    format: ActivationFormat,
    token_tiles: usize,
    weights: ArrayWeights,
}

impl RuntimeDma {
    pub(crate) fn new(txn: &[u8]) -> Result<Self> {
        // The reference template is generated with K=1536, N=256. Validate
        // its record layout and reference geometry before using word offsets.
        if txn.len() != 540
            || word(txn, 8) != 14
            || word(txn, 16) != 1
            || word(txn, 136) != 1
            || word(txn, 232) != 0
            || word(txn, 256) != 1
            || word(txn, 376) != 1
            || word(txn, CONTROL_BD_LENGTH) != (Q4_XDNA2_ACTIVATION_TILE_BYTES / 4) as u32
            || word(txn, ACTIVATION_BD_LENGTH) != 0x7800
            || word(txn, ACTIVATION_QUEUE) & QUEUE_REPEAT != 3 << 16
            || word(txn, WEIGHT_BD_LENGTH) != 0xf000
            || word(txn, OUTPUT_BD_LENGTH) != 0x4000
            || word(txn, OUTPUT_D1) & (D1_WRAP | DMA_STEP) != (64 << 20) | 255
            || word(txn, OUTPUT_D2) & DMA_STEP != 63
        {
            return Err(XdnaError::InvalidKernel(
                "unrecognized runtime GEMM DMA template",
            ));
        }
        Ok(Self {
            columns: 1,
            split_broadcast: 1,
            format: ActivationFormat::Q8_1,
            token_tiles: 1,
            weights: ArrayWeights::Q4,
        })
    }

    pub(crate) fn array(txn: &[u8], columns: u32, format: ActivationFormat) -> Result<Self> {
        Self::array_for_weights(txn, columns, format, ArrayWeights::Q4)
    }

    pub(crate) fn array_for_weights(
        txn: &[u8],
        columns: u32,
        format: ActivationFormat,
        weights: ArrayWeights,
    ) -> Result<Self> {
        Self::array_for_weights_split(txn, columns, format, weights, 1)
    }

    pub(crate) fn array_for_weights_split(
        txn: &[u8],
        columns: u32,
        format: ActivationFormat,
        weights: ArrayWeights,
        split_broadcast: u32,
    ) -> Result<Self> {
        let invalid = || XdnaError::InvalidKernel("unrecognized array GEMM DMA template");
        if !matches!(columns, 4 | 8) || !matches!(split_broadcast, 1 | 2) {
            return Err(invalid());
        }
        if split_broadcast == 2 && (columns != 8 || format != ActivationFormat::Bfp16RowSlice) {
            return Err(invalid());
        }
        let columns = columns as usize;
        let slices = format.slices();
        let act_channels = slices * split_broadcast as usize;
        let transfers = 2 * act_channels + 2 * columns;
        if txn.len() != 16 + transfers * (ARRAY_TRANSFER_BYTES + ARRAY_WAIT_BYTES)
            || word(txn, 8) as usize != 5 * transfers
        {
            return Err(invalid());
        }
        let first_output = 16 + (2 * act_channels + columns) * ARRAY_TRANSFER_BYTES;
        let output_rows = (word(txn, first_output + ARRAY_OUTPUT_D1) & D1_WRAP) >> 20;
        let token_tiles = match (output_rows as usize, format) {
            (
                Q4_XDNA2_TILE_M,
                ActivationFormat::Q8_1 | ActivationFormat::Bfp16 | ActivationFormat::Bf16,
            ) => 1,
            (128, ActivationFormat::Bfp16) => 2,
            (256, ActivationFormat::Bfp16 | ActivationFormat::Bfp16RowSlice) => 4,
            (384, ActivationFormat::Bfp16 | ActivationFormat::Bfp16RowSlice) => 6,
            (512, ActivationFormat::Bfp16 | ActivationFormat::Bfp16RowSlice) => 8,
            _ => return Err(invalid()),
        };
        if (weights != ArrayWeights::Q4 || slices > 1) && (columns != 8 || token_tiles < 4) {
            return Err(invalid());
        }
        let reference = RuntimeGemmShape::for_weight_mode(
            ARRAY_REFERENCE_K,
            ARRAY_REFERENCE_N,
            columns as u32,
            format,
            weights.reference_mode(),
        )
        .unwrap();
        let stripe = ARRAY_REFERENCE_N / columns;
        let half_cols = columns / split_broadcast as usize;
        let ref_out_stride = ARRAY_REFERENCE_N / split_broadcast as usize;
        let col_stride = half_cols / slices;
        let mut shared_act_ch: [Option<u32>; 8] = [None; 8];
        for i in 0..transfers {
            let at = 16 + i * ARRAY_TRANSFER_BYTES;
            let wait = 16 + transfers * ARRAY_TRANSFER_BYTES + i * ARRAY_WAIT_BYTES;
            let (binding, column, bytes, addend) = if i < act_channels {
                let h = i / slices;
                let r = i % slices;
                let col = h * half_cols + r * col_stride;
                (0u32, col, format.slice_bytes(), 0usize)
            } else if i < 2 * act_channels {
                let idx = i - act_channels;
                let h = idx / slices;
                let r = idx % slices;
                let col = h * half_cols + r * col_stride;
                let plane_bytes = reference.activation_plane_bytes(token_tiles);
                (
                    0u32,
                    col,
                    plane_bytes,
                    format.slice_bytes() + r * plane_bytes,
                )
            } else if i < 2 * act_channels + columns {
                let col = i - 2 * act_channels;
                let bytes = reference.weight_bytes / columns;
                if split_broadcast == 2 && col >= half_cols {
                    (3u32, col, bytes, (col - half_cols) * bytes)
                } else {
                    (1u32, col, bytes, col * bytes)
                }
            } else {
                let col = i - 2 * act_channels - columns;
                let bytes = reference.output_bytes / columns * token_tiles;
                if split_broadcast == 2 && col >= half_cols {
                    (4u32, col, bytes, (col - half_cols) * stripe * 4)
                } else {
                    (2u32, col, bytes, col * stripe * 4)
                }
            };
            let is_output = binding == 2 || binding == 4;
            let is_weight = binding == 1 || binding == 3;
            let wait_flags = word(txn, wait + 12);
            let wait_flags_ok =
                if is_output || (is_weight && !(column % half_cols).is_multiple_of(col_stride)) {
                    wait_flags == 0x00010100
                } else if binding == 0 {
                    let ch = match wait_flags {
                        0x00010100 => 0,
                        0x01010100 => 1,
                        _ => return Err(invalid()),
                    };
                    match shared_act_ch[column] {
                        Some(prev) => prev == ch,
                        None => {
                            shared_act_ch[column] = Some(ch);
                            true
                        }
                    }
                } else {
                    let expected = if shared_act_ch[column] == Some(0) {
                        0x01010100
                    } else {
                        0x00010100
                    };
                    wait_flags == expected
                };
            if word(txn, at) != 1
                || word(txn, at + 8) >> 25 != column as u32
                || word(txn, at + 12) != 48
                || word(txn, at + ARRAY_LENGTH) != (bytes / 4) as u32
                || word(txn, at + 48) != 0x81
                || word(txn, at + 80) != binding
                || word(txn, at + 88) != addend as u32
                || word(txn, at + 92) != 0
                || word(txn, at + 96) != 3
                || word(txn, at + 124) != 0
                || word(txn, wait) != 0x80
                || word(txn, wait + 4) != ARRAY_WAIT_BYTES as u32
                || word(txn, wait + 8) != ((column as u32) << 16) | u32::from(!is_output)
                || !wait_flags_ok
            {
                return Err(invalid());
            }
            if is_output
                && (word(txn, at + ARRAY_OUTPUT_D1) & (D1_WRAP | DMA_STEP)
                    != (output_rows << 20) | (ref_out_stride as u32 - 1)
                    || word(txn, at + ARRAY_OUTPUT_D1 + 4) & DMA_STEP != 63)
            {
                return Err(invalid());
            }
        }
        for r in 0..act_channels {
            if word(
                txn,
                16 + (act_channels + r) * ARRAY_TRANSFER_BYTES + ARRAY_QUEUE,
            ) & QUEUE_REPEAT
                != (reference.n_tiles / columns as u32 - 1) << 16
            {
                return Err(invalid());
            }
        }
        Ok(Self {
            columns: columns as u32,
            split_broadcast,
            format,
            token_tiles,
            weights,
        })
    }

    pub(crate) fn split_broadcast(&self) -> u32 {
        self.split_broadcast
    }

    pub(crate) fn binding_count(&self) -> usize {
        if self.split_broadcast == 2 {
            5
        } else {
            3
        }
    }

    pub(crate) fn token_tiles_per_block(&self) -> usize {
        self.token_tiles
    }

    pub(crate) fn supports_dual(&self, shape: &DualGemmShape) -> bool {
        self.split_broadcast == 2
            && self.columns == 8
            && self.format == shape.format
            && (shape.weight_mode == self.weights.reference_mode()
                || (self.weights == ArrayWeights::Unified
                    && shape.weight_mode == XDNA2_WEIGHT_MODE_BFP16))
            && u32::try_from(shape.activation_plane_bytes(self.token_tiles) / 4).is_ok()
            && u32::try_from((shape.ns_left as usize) * 64 * 64 * self.token_tiles).is_ok()
            && u32::try_from((shape.ns_right as usize) * 64 * 64 * self.token_tiles).is_ok()
    }

    pub(crate) fn binding_offset_dual(
        &self,
        shape: &DualGemmShape,
        binding: usize,
        reference_offset: u64,
    ) -> u64 {
        match binding {
            0 => {
                if reference_offset > 0 {
                    let slice_bytes = self.format.slice_bytes() as u64;
                    let ref_plane = ((ARRAY_REFERENCE_K / Q4_XDNA2_TILE_K)
                        * self.token_tiles
                        * self.format.slice_bytes()) as u64;
                    let plane = (reference_offset - slice_bytes) / ref_plane;
                    slice_bytes + plane * shape.activation_plane_bytes(self.token_tiles) as u64
                } else {
                    0
                }
            }
            1 | 3 => {
                let reference_stripe = (ARRAY_REFERENCE_N / Q4_XDNA2_TILE_N / 8)
                    * (ARRAY_REFERENCE_K / Q4_XDNA2_TILE_K)
                    * self.weights.tile_bytes();
                let half_bytes = if binding == 1 {
                    shape.weight_bytes_left
                } else {
                    shape.weight_bytes_right
                };
                reference_offset / reference_stripe as u64 * (half_bytes / 4) as u64
            }
            2 | 4 => {
                let reference_stripe = (ARRAY_REFERENCE_N / 8) * 4;
                let ns = if binding == 2 {
                    shape.ns_left
                } else {
                    shape.ns_right
                };
                let stripe = ns as usize * Q4_XDNA2_TILE_N * 4;
                reference_offset / reference_stripe as u64 * stripe as u64
            }
            _ => reference_offset,
        }
    }

    pub(crate) fn patch_dual(
        &self,
        txn: &mut [u8],
        shape: &DualGemmShape,
        token_tiles: usize,
        group_offset: usize,
    ) {
        let mut replace = |offset: usize, mask: u32, value: u32| {
            let offset = offset + group_offset;
            let updated = (word(txn, offset) & !mask) | value;
            txn[offset..offset + 4].copy_from_slice(&updated.to_le_bytes());
        };
        let slices = self.format.slices();
        let act_channels = slices * 2;
        let plane_words = (shape.activation_plane_bytes(token_tiles) / 4) as u32;
        for idx in 0..act_channels {
            let activation = 16 + (act_channels + idx) * ARRAY_TRANSFER_BYTES;
            let ns = if idx < slices {
                shape.ns_left
            } else {
                shape.ns_right
            };
            replace(activation + ARRAY_LENGTH, u32::MAX, plane_words);
            replace(activation + ARRAY_QUEUE, QUEUE_REPEAT, (ns - 1) << 16);
        }
        let rows = (Q4_XDNA2_TILE_M * token_tiles) as u32;
        for col in 0..8usize {
            let is_right = col >= 4;
            let weights = 16 + (2 * act_channels + col) * ARRAY_TRANSFER_BYTES;
            let output = weights + 8 * ARRAY_TRANSFER_BYTES;
            let w_words = if is_right {
                shape.weight_bytes_right / 4 / 4
            } else {
                shape.weight_bytes_left / 4 / 4
            } as u32;
            let ns = if is_right {
                shape.ns_right
            } else {
                shape.ns_left
            };
            let stride = if is_right {
                shape.stride_right
            } else {
                shape.stride_left
            };
            let out_words = ns * (Q4_XDNA2_TILE_N as u32) * rows;
            replace(weights + ARRAY_LENGTH, u32::MAX, w_words);
            replace(output + ARRAY_LENGTH, u32::MAX, out_words);
            replace(
                output + ARRAY_OUTPUT_D1,
                D1_WRAP | DMA_STEP,
                (rows << 20) | (stride - 1),
            );
        }
    }

    pub(crate) fn binding_offset(
        &self,
        shape: &RuntimeGemmShape,
        binding: usize,
        reference_offset: u64,
    ) -> u64 {
        let columns = self.columns as usize;
        match (columns, binding) {
            (1, _) => reference_offset,
            (_, 0) => {
                if self.format.slices() > 1 && reference_offset > 0 {
                    let slice_bytes = self.format.slice_bytes() as u64;
                    let ref_plane = ((ARRAY_REFERENCE_K / Q4_XDNA2_TILE_K)
                        * self.token_tiles
                        * self.format.slice_bytes()) as u64;
                    let plane = (reference_offset - slice_bytes) / ref_plane;
                    slice_bytes + plane * shape.activation_plane_bytes(self.token_tiles) as u64
                } else {
                    reference_offset
                }
            }
            (_, 1) => {
                let reference_stripe = (ARRAY_REFERENCE_N / Q4_XDNA2_TILE_N / columns)
                    * (ARRAY_REFERENCE_K / Q4_XDNA2_TILE_K)
                    * self.weights.tile_bytes();
                reference_offset / reference_stripe as u64 * (shape.weight_bytes / columns) as u64
            }
            (_, 2) => {
                let reference_stripe = ARRAY_REFERENCE_N / columns * 4;
                let stripe = shape.n_tiles as usize * Q4_XDNA2_TILE_N / columns * 4;
                reference_offset / reference_stripe as u64 * stripe as u64
            }
            _ => reference_offset,
        }
    }

    pub(crate) fn patch(
        &self,
        txn: &mut [u8],
        shape: &RuntimeGemmShape,
        token_tiles: usize,
        group_offset: usize,
    ) {
        let mut replace = |offset: usize, mask: u32, value: u32| {
            let offset = offset + group_offset;
            let updated = (word(txn, offset) & !mask) | value;
            txn[offset..offset + 4].copy_from_slice(&updated.to_le_bytes());
        };
        if self.columns > 1 {
            let columns = self.columns as usize;
            let slices = self.format.slices();
            for r in 0..slices {
                let activation = 16 + (slices + r) * ARRAY_TRANSFER_BYTES;
                replace(
                    activation + ARRAY_LENGTH,
                    u32::MAX,
                    (shape.activation_plane_bytes(token_tiles) / 4) as u32,
                );
                replace(
                    activation + ARRAY_QUEUE,
                    QUEUE_REPEAT,
                    (shape.n_tiles / self.columns - 1) << 16,
                );
            }
            let n = shape.n_tiles * Q4_XDNA2_TILE_N as u32;
            for col in 0..columns {
                let weights = 16 + (2 * slices + col) * ARRAY_TRANSFER_BYTES;
                let output = weights + columns * ARRAY_TRANSFER_BYTES;
                replace(
                    weights + ARRAY_LENGTH,
                    u32::MAX,
                    (shape.weight_bytes / columns / 4) as u32,
                );
                replace(
                    output + ARRAY_LENGTH,
                    u32::MAX,
                    (shape.output_bytes / columns / 4 * token_tiles) as u32,
                );
                let rows = (Q4_XDNA2_TILE_M * token_tiles) as u32;
                replace(
                    output + ARRAY_OUTPUT_D1,
                    D1_WRAP | DMA_STEP,
                    (rows << 20) | (n - 1),
                );
            }
            return;
        }
        replace(
            ACTIVATION_BD_LENGTH,
            u32::MAX,
            (shape.activation_bytes / 4) as u32,
        );
        replace(ACTIVATION_QUEUE, QUEUE_REPEAT, (shape.n_tiles - 1) << 16);
        replace(WEIGHT_BD_LENGTH, u32::MAX, (shape.weight_bytes / 4) as u32);
        replace(OUTPUT_BD_LENGTH, u32::MAX, (shape.output_bytes / 4) as u32);
        let n = shape.n_tiles * Q4_XDNA2_TILE_N as u32;
        replace(OUTPUT_D1, DMA_STEP, n - 1);
    }

    pub(crate) fn supports(&self, shape: &RuntimeGemmShape) -> bool {
        self.split_broadcast == 1
            && self.columns == shape.columns
            && self.format == shape.format
            && (shape.weight_mode == self.weights.reference_mode()
                || (self.weights == ArrayWeights::Unified
                    && shape.weight_mode == XDNA2_WEIGHT_MODE_BFP16))
            && u32::try_from(shape.activation_plane_bytes(self.token_tiles) / 4).is_ok()
            && u32::try_from(shape.output_bytes / self.columns as usize / 4 * self.token_tiles)
                .is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quad_group_stride_matches_padded_control_slots() {
        let shape = RuntimeGemmShape::for_bfp16_weights(1536, 1024).unwrap();
        let payload_bytes = 1536 * 256 * 9 / 8;
        assert_eq!(
            payload_bytes + ActivationFormat::Bfp16.tile_bytes(),
            446_976
        );
        assert_eq!(shape.activation_group_stride(4), 460_800);
        assert_eq!(shape.weight_bytes(), 1536 * 1024 * 9 / 8);
        assert_eq!(shape.control().reserved[1], XDNA2_WEIGHT_MODE_BFP16);
    }

    #[test]
    fn unified_dma_patches_native_lengths_without_changing_template_stripe_indices() {
        let native = RuntimeGemmShape::for_bfp16_weights(5120, 17408).unwrap();
        let mut dma = RuntimeDma {
            columns: 8,
            split_broadcast: 1,
            format: ActivationFormat::Bfp16,
            token_tiles: 4,
            weights: ArrayWeights::Q4,
        };
        assert!(!dma.supports(&native));
        dma.weights = ArrayWeights::Unified;
        assert!(dma.supports(&native));
        let reference_stripe = 32 * 4 * Q4_XDNA2_TILE_BYTES;
        assert_eq!(
            dma.binding_offset(&native, 1, (7 * reference_stripe) as u64),
            7 * (native.weight_bytes() / 8) as u64
        );
        let mut txn = vec![0; 16 + 18 * (ARRAY_TRANSFER_BYTES + ARRAY_WAIT_BYTES)];
        dma.patch(&mut txn, &native, 4, 0);
        for i in 0..8 {
            let at = 16 + (i + 2) * ARRAY_TRANSFER_BYTES + ARRAY_LENGTH;
            assert_eq!(word(&txn, at), (native.weight_bytes() / 8 / 4) as u32);
        }
    }

    #[test]
    fn specialized_templates_preserve_stripe_indices_and_reject_other_formats() {
        let q2 = RuntimeGemmShape::for_q2_weights(5120, 17408).unwrap();
        let bfp16 = RuntimeGemmShape::for_bfp16_weights(5120, 17408).unwrap();
        let mut dma = RuntimeDma {
            columns: 8,
            split_broadcast: 1,
            format: ActivationFormat::Bfp16,
            token_tiles: 4,
            weights: ArrayWeights::Q2,
        };
        for (weights, accepted, rejected) in [
            (ArrayWeights::Q2, &q2, &bfp16),
            (ArrayWeights::Bfp16, &bfp16, &q2),
        ] {
            dma.weights = weights;
            assert!(dma.supports(accepted));
            assert!(!dma.supports(rejected));
            let reference_stripe = 32 * 4 * weights.tile_bytes();
            assert_eq!(
                dma.binding_offset(accepted, 1, (7 * reference_stripe) as u64),
                7 * (accepted.weight_bytes() / 8) as u64
            );
        }
        assert!(RuntimeGemmShape::for_q2_weights(64, 512).is_none());
    }

    #[test]
    fn array_controls_use_per_column_tile_counts() {
        let shape = RuntimeGemmShape::for_columns(5120, 27648, 8).unwrap();
        let control = shape.control();
        assert_eq!(control.k_tiles, 80);
        assert_eq!(control.n_tiles, 54);
        let dma = RuntimeDma {
            columns: 8,
            split_broadcast: 1,
            format: ActivationFormat::Q8_1,
            token_tiles: 1,
            weights: ArrayWeights::Q4,
        };
        assert_eq!(dma.binding_offset(&shape, 1, 327_680), 54 * 80 * 2560);
        assert_eq!(dma.binding_offset(&shape, 2, 1024), 54 * 64 * 4);
        assert!(RuntimeGemmShape::new(5120, 27648).is_none());
        assert!(RuntimeGemmShape::for_columns(1536, 256, 8).is_none());
        assert!(RuntimeGemmShape::for_columns(1536, 256, 4).is_some());
    }

    #[test]
    fn floating_point_arrays_use_format_specific_activation_strides() {
        let legacy = RuntimeGemmShape::for_columns(2048, 2048, 8).unwrap();
        for format in [ActivationFormat::Bfp16, ActivationFormat::Bf16] {
            let shape = RuntimeGemmShape::for_format(2048, 2048, 8, format).unwrap();
            let dma = RuntimeDma {
                columns: 8,
                split_broadcast: 1,
                format,
                token_tiles: 1,
                weights: ArrayWeights::Q4,
            };
            assert_eq!(shape.activation_bytes, 32 * format.tile_bytes());
            assert_eq!(shape.activation_bo_bytes(), 33 * format.tile_bytes());
            assert_eq!(shape.control().n_tiles, legacy.control().n_tiles);
            assert_eq!(shape.weight_bytes, legacy.weight_bytes);
            assert!(dma.supports(&shape));
            assert!(!dma.supports(&legacy));
            assert!(RuntimeGemmShape::for_format(2048, 2048, 1, format).is_none());
        }
    }

    #[test]
    fn quad_array_patches_all_partial_groups() {
        let columns = 8;
        let format = ActivationFormat::Bfp16;
        let shape = RuntimeGemmShape::for_format(5120, 1024, columns, format).unwrap();
        let dma = RuntimeDma {
            columns,
            split_broadcast: 1,
            format,
            token_tiles: 4,
            weights: ArrayWeights::Q4,
        };
        let group_bytes = (2 + 2 * columns as usize) * (ARRAY_TRANSFER_BYTES + ARRAY_WAIT_BYTES);
        let mut txn = vec![0; 16 + 2 * group_bytes];
        dma.patch(&mut txn, &shape, 4, 0);
        let activation = 16 + ARRAY_TRANSFER_BYTES;
        let output = 16 + (columns as usize + 2) * ARRAY_TRANSFER_BYTES;
        for tail in 1..4 {
            dma.patch(&mut txn, &shape, tail, group_bytes);
            assert_eq!(
                word(&txn, activation + ARRAY_LENGTH),
                shape.activation_bytes as u32
            );
            assert_eq!(word(&txn, output + ARRAY_OUTPUT_D1), (256 << 20) | 1023);
            assert_eq!(
                word(&txn, group_bytes + activation + ARRAY_LENGTH),
                (shape.activation_bytes * tail / 4) as u32,
            );
            assert_eq!(
                word(&txn, group_bytes + output + ARRAY_OUTPUT_D1),
                ((tail as u32 * 64) << 20) | 1023,
            );
        }
    }

    #[test]
    fn row_sliced_v4_patches_all_four_channels_and_offsets() {
        let columns = 8;
        let format = ActivationFormat::Bfp16RowSlice;
        let shape = RuntimeGemmShape::for_bfp16_weights_with_format(5120, 17408, format).unwrap();
        assert_eq!(shape.activation_plane_bytes(4), 80 * 4 * 1152);
        assert_eq!(shape.activation_group_stride(4), 1152 + 4 * 80 * 4 * 1152);
        let dma = RuntimeDma {
            columns,
            split_broadcast: 1,
            format,
            token_tiles: 4,
            weights: ArrayWeights::Bfp16,
        };
        assert!(dma.supports(&shape));
        let ref_plane = 32 * 4 * 1152u64;
        assert_eq!(dma.binding_offset(&shape, 0, 0), 0);
        for r in 0..4u64 {
            assert_eq!(
                dma.binding_offset(&shape, 0, 1152 + r * ref_plane),
                1152 + r * (80 * 4 * 1152u64)
            );
        }
        let transfers = 24;
        let group_bytes = transfers * (ARRAY_TRANSFER_BYTES + ARRAY_WAIT_BYTES);
        let mut txn = vec![0; 16 + 2 * group_bytes];
        dma.patch(&mut txn, &shape, 4, 0);
        dma.patch(&mut txn, &shape, 1, group_bytes);
        for r in 0..4 {
            let act0 = 16 + (4 + r) * ARRAY_TRANSFER_BYTES;
            assert_eq!(word(&txn, act0 + ARRAY_LENGTH), (80 * 4 * 1152 / 4) as u32);
            assert_eq!(word(&txn, act0 + ARRAY_QUEUE) & QUEUE_REPEAT, 33 << 16);
            assert_eq!(
                word(&txn, group_bytes + act0 + ARRAY_LENGTH),
                (80 * 1152 / 4) as u32
            );
        }
    }
}
