"""Activation packing for the standalone native FP matrix probes."""

import numpy as np
from q4_xdna2_gemm import TILE_K, TILE_M

FP_TILE_BYTE_KEYS = {"bfp16": "Q4_XDNA2_ACTIVATION_BFP16_BYTES", "bf16": "Q4_XDNA2_ACTIVATION_BF16_BYTES"}


def pack_bfp16_blocks(blocks: np.ndarray) -> np.ndarray:
    bits = blocks.view(np.uint32)
    exp = (bits >> 23) & 255
    effective_exp = np.maximum(exp, 1)
    shared_exp = effective_exp.max(axis=-1, keepdims=True)
    significand = (bits & 0x7fffff) | ((exp != 0).astype(np.uint32) << 23)
    shift = np.minimum(17 + shared_exp - effective_exp, 25)
    truncated = significand >> shift
    rounded = ((significand + ((1 << (shift - 1)) - 1) + (truncated & 1)) >> shift).astype(np.int32)
    mantissas = np.where(bits >> 31 != 0, -rounded, np.minimum(rounded, 127)).astype(np.int8)
    return np.concatenate((shared_exp.astype(np.uint8), mantissas.view(np.uint8)), axis=-1)


def pack_fp_activations(values: np.ndarray, mode: str) -> np.ndarray:
    """Pack full tiles in [token tile, K tile, token block, K block] order."""
    values = np.ascontiguousarray(values, dtype=np.float32)
    m, k = values.shape
    if m % TILE_M or k % TILE_K:
        raise ValueError("Floating-point probes require complete activation tiles")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite floating-point activations")
    # Each microtile is eight rows of eight K values. The native BFP
    # instruction takes a whole microtile; BF16 takes four rows at a time.
    blocks = values.reshape(m // TILE_M, TILE_M // 8, 8, k // TILE_K, TILE_K // 8, 8)
    blocks = np.ascontiguousarray(blocks.transpose(0, 3, 1, 4, 2, 5))
    if mode == "bfp16":
        packed = pack_bfp16_blocks(blocks)
    elif mode == "bf16":
        bits = blocks.view(np.uint32)
        # Round to nearest, ties to even before discarding the low 16 bits.
        packed = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype("<u2")
        if np.any((packed & 0x7f80) == 0x7f80):
            raise ValueError("Activation overflows bfloat16")
    else:
        raise ValueError(f"Unknown floating-point compute mode: {mode}")
    return packed.view(np.uint8).reshape(m // TILE_M, k // TILE_K, -1)
