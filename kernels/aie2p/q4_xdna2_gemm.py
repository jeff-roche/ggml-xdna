#!/usr/bin/env python3
"""IRON / MLIR-AIE NPU2 (AIE2P) dataflow design for Q4_XDNA2 tiled GEMM."""

import numpy as np
import aie.iron as iron
from aie.iron import Kernel, ObjectFifo, Program, Runtime, Worker
from aie.iron.device import NPU2

TILE_M = 64
TILE_N = 64
TILE_K = 64
Q4_XDNA2_TILE_BYTES = 2560


def build_q4_xdna2_gemm_mlir(k_dim: int, kernel_obj: str = "q4_xdna2_gemm_kernel.o") -> str:
    """Builds the IRON MLIR module for AIE2P Q4_XDNA2 tiled GEMM for a given K dimension."""
    assert k_dim % TILE_K == 0, f"K={k_dim} must be a multiple of {TILE_K}"
    k_tiles = k_dim // TILE_K

    # Buffer types for one 64x64 super-tile step across k_tiles
    a_tile_ty = np.ndarray[(TILE_M * TILE_K,), np.dtype[np.int8]]
    w_tile_ty = np.ndarray[(Q4_XDNA2_TILE_BYTES,), np.dtype[np.uint8]]
    c_tile_ty = np.ndarray[(TILE_M * TILE_N,), np.dtype[np.float32]]

    of_a = ObjectFifo(a_tile_ty, name="in_a", depth=2)
    of_w = ObjectFifo(w_tile_ty, name="in_w", depth=2)
    of_c = ObjectFifo(c_tile_ty, name="out_c", depth=2)

    gemm_kernel = Kernel(
        "q4_xdna2_gemm_tile_64x64",
        kernel_obj,
        [a_tile_ty, w_tile_ty, c_tile_ty],
    )

    def core_body(in_a, in_w, out_c, kernel):
        elem_c = out_c.acquire(1)
        for _ in range(k_tiles):
            elem_a = in_a.acquire(1)
            elem_w = in_w.acquire(1)
            kernel(elem_a, elem_w, elem_c)
            in_a.release(1)
            in_w.release(1)
        out_c.release(1)

    worker = Worker(core_body, fn_args=[of_a.cons(), of_w.cons(), of_c.prod(), gemm_kernel])

    a_full_ty = np.ndarray[(TILE_M * k_dim,), np.dtype[np.int8]]
    w_full_ty = np.ndarray[(k_tiles * Q4_XDNA2_TILE_BYTES,), np.dtype[np.uint8]]

    def seq_fn(in_a_fifo, in_w_fifo, out_c_fifo, a_in, w_in, c_out):
        in_a_fifo.fill(a_in)
        in_w_fifo.fill(w_in)
        out_c_fifo.drain(c_out, wait=True)

    rt = Runtime(
        seq_fn,
        fn_args=[of_a.prod(), of_w.prod(), of_c.cons(), a_full_ty, w_full_ty, c_tile_ty],
    )

    program = Program(NPU2(), rt, workers=[worker])
    module = program.resolve_program()
    return str(module)
