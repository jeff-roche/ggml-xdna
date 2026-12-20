#!/usr/bin/env python3
"""IRON / MLIR-AIE NPU2 (AIE2P) dataflow design for Q4_XDNA2 tiled GEMM."""

import numpy as np
from aie.dialects import arith
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Kernel, ObjectFifo, Program, Runtime, Worker
from aie.iron.controlflow import else_, if_, range_
from aie.iron.device import NPU2
from aie.ir import IndexType

TILE_M = 64
TILE_N = 64
TILE_K = 64
Q4_XDNA2_TILE_BYTES = 2560


def build_q4_xdna2_gemm_mlir(
    k_dim: int, activation_tile_bytes: int, kernel_obj: str, n_dim: int = TILE_N,
    control_bytes: int = 0, rms_obj: str | None = None, rms_width: int = 0, activation_row_bytes: int = 0,
    swiglu_width: int = 0, swiglu_hidden: int = 0,
    timing_words: int = 0, profile_phases: bool = False, compute_mode: str = "int8",
) -> str:
    """Build a GEMM, optionally with K/N loop bounds streamed from the host."""
    assert k_dim % TILE_K == 0, f"K={k_dim} must be a multiple of {TILE_K}"
    k_tiles = k_dim // TILE_K
    assert n_dim % TILE_N == 0, f"N={n_dim} must be a multiple of {TILE_N}"
    n_tiles = n_dim // TILE_N

    # The runtime path sends the shape in one activation-sized FIFO object.
    a_element_bytes = 4 if control_bytes else 1
    a_elements = activation_tile_bytes // a_element_bytes
    a_dtype = np.dtype[np.int32] if control_bytes else np.dtype[np.uint8]
    a_tile_ty = np.ndarray[(a_elements,), a_dtype]
    w_tile_ty = np.ndarray[(Q4_XDNA2_TILE_BYTES,), np.dtype[np.uint8]]
    c_tile_ty = np.ndarray[(TILE_M * TILE_N + timing_words,), np.dtype[np.float32]]

    of_a = ObjectFifo(a_tile_ty, name="in_a", depth=2)
    of_w = ObjectFifo(w_tile_ty, name="in_w", depth=2)
    # The floating-point probe publishes one output per dispatch. Keep both
    # input FIFOs double-buffered and use the space for the wider activations.
    fp_probe = compute_mode != "int8"
    of_c = ObjectFifo(c_tile_ty, name="out_c", depth=1 if fp_probe else 2)

    gemm_kernel = Kernel(
        "q4_xdna2_gemm_tile_64x64",
        kernel_obj,
        [a_tile_ty, w_tile_ty, c_tile_ty],
    )
    zero_kernel = Kernel("q4_xdna2_gemm_zero_64x64", kernel_obj, [c_tile_ty])
    finalize_kernel = Kernel("q4_xdna2_gemm_finalize_64x64", kernel_obj, [c_tile_ty])

    def project(in_a, in_w, out_c, kernel, zero, finalize, ks, ns, mark=None, record=None):
        for _ in range_(ns):
            if mark:
                mark()
            elem_c = out_c.acquire(1)
            zero(elem_c)
            for _ in range_(ks):
                if mark:
                    mark()
                elem_a = in_a.acquire(1)
                elem_w = in_w.acquire(1)
                if record:
                    record(elem_c)
                kernel(elem_a, elem_w, elem_c)
                if mark:
                    mark()
                in_a.release(1)
                in_w.release(1)
                if record:
                    record(elem_c)
            finalize(elem_c)
            out_c.release(1)

    activation_elements = k_tiles * a_elements
    prefix = a_elements if control_bytes else 0
    a_full_size = max(prefix + activation_elements, TILE_M * rms_width)
    w_full_size = max(n_tiles * k_tiles * Q4_XDNA2_TILE_BYTES, rms_width * 4,
                      (swiglu_width // TILE_K) * (swiglu_hidden // TILE_N) * Q4_XDNA2_TILE_BYTES)
    c_full_size = max(TILE_M * n_dim + timing_words,
                      rms_width + TILE_M * (rms_width // TILE_K) * activation_row_bytes // 4,
                      TILE_M * swiglu_width)
    a_full_ty = np.ndarray[(a_full_size,), a_dtype]
    w_full_ty = np.ndarray[(w_full_size,), np.dtype[np.uint8]]
    c_full_ty = np.ndarray[(c_full_size,), np.dtype[np.float32]]
    runtime_types = [a_full_ty, w_full_ty, c_full_ty]
    if swiglu_width:
        runtime_types.extend([w_full_ty, w_full_ty])
    fn_args = [of_a.cons(), of_w.cons(), of_c.prod(), gemm_kernel, zero_kernel, finalize_kernel]

    def core_body(in_a, in_w, out_c, kernel, zero, finalize, *profilers):
        if control_bytes:
            cfg = in_a.acquire(1)
            ks = arith.index_cast(IndexType.get(), cfg[0])
            ns = arith.index_cast(IndexType.get(), cfg[1])
            in_a.release(1)
        else:
            ks, ns = k_tiles, n_tiles
        project(in_a, in_w, out_c, kernel, zero, finalize, ks, ns, *profilers)

    def core_body_rms(in_a, in_w, out_c, kernel, zero, finalize, row_kernel):
        cfg = in_a.acquire(1)
        ks = arith.index_cast(IndexType.get(), cfg[0])
        ns = arith.index_cast(IndexType.get(), cfg[1])
        row_layout = cfg[2] != 0
        in_a.release(1)
        with if_(row_layout) as branch:
            project(in_a, in_w, out_c, row_kernel, zero, finalize, ks, ns)
        with else_(branch):
            project(in_a, in_w, out_c, kernel, zero, finalize, ks, ns)

    def seq_fn(in_a_fifo, in_w_fifo, out_c_fifo, a_in, w_in, c_out, *unused):
        if n_tiles == 1 and not control_bytes:
            in_a_fifo.fill(a_in)
            in_w_fifo.fill(w_in)
            out_c_fifo.drain(c_out, wait=True)
            return
        # Replay A for each weight stripe. Write C directly into token-major rows.
        if prefix:
            cfg_pattern = TensorAccessPattern((1, a_full_size), 0,
                                              [1, 1, 1, prefix], [0, 0, 0, 1])
            in_a_fifo.fill(a_in, tap=cfg_pattern)
        a_pattern = TensorAccessPattern((1, a_full_size), prefix,
                                        [n_tiles, 1, 1, activation_elements], [0, 0, 0, 1])
        c_pattern = TensorAccessPattern((1, c_full_size), 0, [1, n_tiles, TILE_M, TILE_N], [0, TILE_N, n_dim, 1])
        w_pattern = TensorAccessPattern((1, w_full_size), 0, [1, 1, 1, n_tiles * k_tiles * Q4_XDNA2_TILE_BYTES],
                                        [0, 0, 0, 1])
        in_a_fifo.fill(a_in, tap=a_pattern)
        in_w_fifo.fill(w_in, tap=w_pattern)
        out_c_fifo.drain(c_out, tap=c_pattern, wait=True)

    runtime = Runtime(
        seq_fn, fn_args=[of_a.prod(), of_w.prod(), of_c.cons(), *runtime_types],
        name="projection" if rms_obj else None,
    )
    if rms_obj:
        row_kernel = Kernel("q4_xdna2_gemm_tile_64x64_rows", kernel_obj, [a_tile_ty, w_tile_ty, c_tile_ty])
        workers = [Worker(core_body_rms, fn_args=[*fn_args, row_kernel])]
        norm_worker, norm_runtime = build_rms_worker(rms_obj, rms_width, activation_row_bytes, runtime_types)
        workers.append(norm_worker)
        runtime = [runtime, norm_runtime]
        if swiglu_width:
            from q4_xdna2_swiglu import build_swiglu_workers
            swiglu_workers, swiglu_runtime = build_swiglu_workers(
                runtime_types, kernel_obj, rms_obj, swiglu_width, swiglu_hidden,
                activation_tile_bytes, Q4_XDNA2_TILE_BYTES, TILE_M,
            )
            workers.extend(swiglu_workers)
            runtime.append(swiglu_runtime)
    else:
        if profile_phases:
            fn_args.extend([Kernel("q4_xdna2_mark_fifo", kernel_obj, []),
                            Kernel("q4_xdna2_record_fifo", kernel_obj, [c_tile_ty])])
        worker_options = {"stack_size": 8192} if fp_probe else {}
        workers = [Worker(core_body, fn_args=fn_args, **worker_options)]

    program = Program(NPU2(), runtime, workers=workers)
    module = program.resolve_program()
    return str(module)


def build_rms_worker(rms_obj, width, row_bytes, runtime_types):
    row_words = row_bytes // 4
    k_tiles = width // TILE_K
    raw_ty = np.ndarray[(width,), np.dtype[np.int32]]
    packed_ty = np.ndarray[(k_tiles * row_words,), np.dtype[np.int32]]
    inputs = ObjectFifo(raw_ty, name="rms_inputs", depth=2)
    weights = ObjectFifo(raw_ty, name="rms_weights", depth=1)
    packed = ObjectFifo(packed_ty, name="rms_packed", depth=2)
    kernel = Kernel("q4_xdna2_rmsnorm_pack", rms_obj, [raw_ty, raw_ty, packed_ty, np.int32])

    def core(in_rows, gamma_rows, out_rows, norm):
        cfg = in_rows.acquire(1)
        epsilon = cfg[0]
        in_rows.release(1)
        gamma = gamma_rows.acquire(1)
        for _ in range_(TILE_M):
            raw = in_rows.acquire(1)
            result = out_rows.acquire(1)
            norm(raw, gamma, result, epsilon)
            out_rows.release(1)
            in_rows.release(1)
        gamma_rows.release(1)

    def sequence(in_rows, gamma_rows, out_rows, source, gamma, scratch, *unused):
        tap = TensorAccessPattern
        # First send the padded epsilon record from the scratch BO.
        in_rows.fill(scratch, tap=tap(scratch.shape, 0, [1, 1, 1, width], [0, 0, 0, 1]))
        in_rows.fill(source, tap=tap(source.shape, 0, [1, 1, 1, TILE_M * width], [0, 0, 0, 1]))
        gamma_rows.fill(gamma, tap=tap(gamma.shape, 0, [1, 1, 1, width * 4], [0, 0, 0, 1]))
        out_rows.drain(scratch, tap=tap(scratch.shape, width, [1, TILE_M, k_tiles, row_words],
                                        [0, row_words, TILE_M * row_words, 1]), wait=True)

    return (
        Worker(core, fn_args=[inputs.cons(), weights.cons(), packed.prod(), kernel]),
        Runtime(sequence, fn_args=[inputs.prod(), weights.prod(), packed.cons(), *runtime_types], name="rmsnorm"),
    )
