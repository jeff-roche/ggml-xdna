//! Shape fields in the compiler-generated AIE2P runtime GEMM transaction (v1).
//!
//! The program, DMA topology and addresses selected by the compiler are fixed.
//! Only the three transfer lengths, activation repeat count and output geometry
//! change per dispatch. Lengths and strides are shim-DMA words, not bytes.

use q4_xdna2_abi::{
    Q4Xdna2GemmControl, Q4_XDNA2_ACTIVATION_TILE_BYTES, Q4_XDNA2_TILE_BYTES, Q4_XDNA2_TILE_K,
    Q4_XDNA2_TILE_M, Q4_XDNA2_TILE_N,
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

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

pub struct RuntimeGemmShape {
    k_tiles: u32,
    n_tiles: u32,
    pub(crate) activation_bytes: usize,
    pub(crate) weight_bytes: usize,
    pub(crate) output_bytes: usize,
}

impl RuntimeGemmShape {
    pub fn new(k: usize, n: usize) -> Option<Self> {
        if k == 0 || k % Q4_XDNA2_TILE_K != 0 || n == 0 || n % Q4_XDNA2_TILE_N != 0 {
            return None;
        }
        let k_tiles = u32::try_from(k / Q4_XDNA2_TILE_K).ok()?;
        let n_tiles = u32::try_from(n / Q4_XDNA2_TILE_N).ok()?;
        if n_tiles - 1 > QUEUE_REPEAT >> 16 {
            return None;
        }
        let activation_bytes = (k_tiles as usize).checked_mul(Q4_XDNA2_ACTIVATION_TILE_BYTES)?;
        activation_bytes.checked_add(Q4_XDNA2_ACTIVATION_TILE_BYTES)?;
        let weight_bytes = (k_tiles as usize)
            .checked_mul(n_tiles as usize)?
            .checked_mul(Q4_XDNA2_TILE_BYTES)?;
        let output_bytes = n.checked_mul(Q4_XDNA2_TILE_M * 4)?;
        u32::try_from(activation_bytes.max(weight_bytes).max(output_bytes) / 4).ok()?;
        Some(Self {
            k_tiles,
            n_tiles,
            activation_bytes,
            weight_bytes,
            output_bytes,
        })
    }

    pub fn activation_bo_bytes(&self) -> usize {
        self.activation_bytes + Q4_XDNA2_ACTIVATION_TILE_BYTES
    }

    pub fn control(&self) -> Q4Xdna2GemmControl {
        Q4Xdna2GemmControl {
            k_tiles: self.k_tiles,
            n_tiles: self.n_tiles,
            input_layout: 0,
            reserved: [0; 13],
        }
    }
}

pub(crate) struct RuntimeDma;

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
        Ok(Self)
    }

    pub(crate) fn patch(&self, txn: &mut [u8], shape: &RuntimeGemmShape) {
        let mut replace = |offset: usize, mask: u32, value: u32| {
            let updated = (word(txn, offset) & !mask) | value;
            txn[offset..offset + 4].copy_from_slice(&updated.to_le_bytes());
        };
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
}
