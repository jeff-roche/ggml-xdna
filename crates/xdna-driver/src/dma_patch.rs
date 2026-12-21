//! Shape fields in the compiler-generated AIE2P runtime GEMM transactions.
//!
//! The compiler fixes the program, DMA topology and descriptor registers.
//! Dispatch patches transfer lengths, activation replay, stripe offsets and
//! output strides. Lengths and strides in descriptors are shim-DMA words.

use q4_xdna2_abi::{
    ActivationFormat, Q4Xdna2GemmControl, Q4_XDNA2_ACTIVATION_TILE_BYTES, Q4_XDNA2_TILE_BYTES,
    Q4_XDNA2_TILE_K, Q4_XDNA2_TILE_M, Q4_XDNA2_TILE_N,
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

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

pub struct RuntimeGemmShape {
    k_tiles: u32,
    n_tiles: u32,
    columns: u32,
    format: ActivationFormat,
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
            .checked_mul(Q4_XDNA2_TILE_BYTES)?;
        let output_bytes = n.checked_mul(Q4_XDNA2_TILE_M * 4)?;
        u32::try_from(activation_bytes.max(weight_bytes).max(output_bytes) / 4).ok()?;
        Some(Self {
            k_tiles,
            n_tiles,
            columns,
            format,
            activation_bytes,
            weight_bytes,
            output_bytes,
        })
    }

    pub fn activation_bo_bytes(&self) -> usize {
        self.activation_bytes + self.format.tile_bytes()
    }

    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    pub fn control(&self) -> Q4Xdna2GemmControl {
        Q4Xdna2GemmControl {
            k_tiles: self.k_tiles,
            n_tiles: self.n_tiles / self.columns,
            input_layout: 0,
            reserved: [0; 13],
        }
    }
}

pub(crate) struct RuntimeDma {
    columns: u32,
    format: ActivationFormat,
    token_tiles: usize,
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
            format: ActivationFormat::Q8_1,
            token_tiles: 1,
        })
    }

    pub(crate) fn array(txn: &[u8], columns: u32, format: ActivationFormat) -> Result<Self> {
        let invalid = || XdnaError::InvalidKernel("unrecognized array GEMM DMA template");
        if !matches!(columns, 4 | 8) {
            return Err(invalid());
        }
        let columns = columns as usize;
        let transfers = 2 + 2 * columns;
        if txn.len() != 16 + transfers * (ARRAY_TRANSFER_BYTES + ARRAY_WAIT_BYTES)
            || word(txn, 8) as usize != 5 * transfers
        {
            return Err(invalid());
        }
        let first_output = 16 + (columns + 2) * ARRAY_TRANSFER_BYTES;
        let output_rows = (word(txn, first_output + ARRAY_OUTPUT_D1) & D1_WRAP) >> 20;
        let token_tiles = match (output_rows as usize, format) {
            (Q4_XDNA2_TILE_M, _) => 1,
            (128, ActivationFormat::Bfp16) => 2,
            (256, ActivationFormat::Bfp16) => 4,
            _ => return Err(invalid()),
        };
        let reference = RuntimeGemmShape::for_format(
            ARRAY_REFERENCE_K,
            ARRAY_REFERENCE_N,
            columns as u32,
            format,
        )
        .unwrap();
        let stripe = ARRAY_REFERENCE_N / columns;
        for i in 0..transfers {
            let at = 16 + i * ARRAY_TRANSFER_BYTES;
            let wait = 16 + transfers * ARRAY_TRANSFER_BYTES + i * ARRAY_WAIT_BYTES;
            let (binding, column, bytes, addend) = match i {
                0 => (0, 0, format.tile_bytes(), 0),
                1 => (
                    0,
                    0,
                    reference.activation_bytes * token_tiles,
                    format.tile_bytes(),
                ),
                i if i < columns + 2 => {
                    let col = i - 2;
                    let bytes = reference.weight_bytes / columns;
                    (1, col, bytes, col * bytes)
                }
                i => {
                    let col = i - columns - 2;
                    (
                        2,
                        col,
                        reference.output_bytes / columns * token_tiles,
                        col * stripe * 4,
                    )
                }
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
                || word(txn, wait + 8) != ((column as u32) << 16) | u32::from(binding != 2)
                || word(txn, wait + 12) != if i == 2 { 0x01010100 } else { 0x00010100 }
            {
                return Err(invalid());
            }
            if binding == 2
                && (word(txn, at + ARRAY_OUTPUT_D1) & (D1_WRAP | DMA_STEP)
                    != (output_rows << 20) | (ARRAY_REFERENCE_N as u32 - 1)
                    || word(txn, at + ARRAY_OUTPUT_D1 + 4) & DMA_STEP != 63)
            {
                return Err(invalid());
            }
        }
        if word(txn, 16 + ARRAY_TRANSFER_BYTES + ARRAY_QUEUE) & QUEUE_REPEAT
            != (reference.n_tiles / columns as u32 - 1) << 16
        {
            return Err(invalid());
        }
        Ok(Self {
            columns: columns as u32,
            format,
            token_tiles,
        })
    }

    pub(crate) fn token_tiles_per_block(&self) -> usize {
        self.token_tiles
    }

    pub(crate) fn binding_offset(
        &self,
        shape: &RuntimeGemmShape,
        binding: usize,
        reference_offset: u64,
    ) -> u64 {
        let columns = self.columns as usize;
        match (columns, binding) {
            (1, _) | (_, 0) => reference_offset,
            (_, 1) => {
                let reference_stripe = (ARRAY_REFERENCE_N / Q4_XDNA2_TILE_N / columns)
                    * (ARRAY_REFERENCE_K / Q4_XDNA2_TILE_K)
                    * Q4_XDNA2_TILE_BYTES;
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
            let activation = 16 + ARRAY_TRANSFER_BYTES;
            replace(
                activation + ARRAY_LENGTH,
                u32::MAX,
                (shape.activation_bytes / 4 * token_tiles) as u32,
            );
            replace(
                activation + ARRAY_QUEUE,
                QUEUE_REPEAT,
                (shape.n_tiles / self.columns - 1) << 16,
            );
            let n = shape.n_tiles * Q4_XDNA2_TILE_N as u32;
            for col in 0..columns {
                let weights = 16 + (col + 2) * ARRAY_TRANSFER_BYTES;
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
        self.columns == shape.columns
            && self.format == shape.format
            && u32::try_from(shape.activation_bytes / 4 * self.token_tiles).is_ok()
            && u32::try_from(shape.output_bytes / self.columns as usize / 4 * self.token_tiles)
                .is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn array_controls_use_per_column_tile_counts() {
        let shape = RuntimeGemmShape::for_columns(5120, 27648, 8).unwrap();
        let control = shape.control();
        assert_eq!(control.k_tiles, 80);
        assert_eq!(control.n_tiles, 54);
        let dma = RuntimeDma {
            columns: 8,
            format: ActivationFormat::Q8_1,
            token_tiles: 1,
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
                format,
                token_tiles: 1,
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
            format,
            token_tiles: 4,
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
}
