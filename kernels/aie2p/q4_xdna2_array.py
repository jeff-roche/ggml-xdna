"""32-worker projection with one activation broadcast and one weight stream per column."""

import numpy as np
from aie.dialects import arith
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, Kernel, ObjectFifo, Program, Runtime, Worker
from aie.iron.controlflow import else_, if_, range_
from aie.iron.device import NPU2, Tile
from aie.iron.runtime import TaskGroup
from aie.ir import IndexType, IntegerType

from q4_xdna2_gemm import Q4_XDNA2_TILE_BYTES, TILE_K, TILE_M, TILE_N


def build_array_mlir(m, k, n, columns, activation_tile_bytes, kernel_obj, token_tiles=1,
                     weight_mode="q4", q2_tile_bytes=None):
    if weight_mode not in ("q4", "q2", "bfp16", "unified"):
        raise ValueError(f"Unknown weight mode: {weight_mode}")
    native_bfp16 = weight_mode == "bfp16"
    unified = weight_mode == "unified"
    if weight_mode != "q4" and (columns, token_tiles) != (8, 4):
        raise ValueError("Specialized weight modes require the 4x8 four-strip array")
    rows = 4
    worker_rows = TILE_M // rows
    k_tiles, n_tiles = k // TILE_K, n // TILE_N
    assert m % TILE_M == k % TILE_K == n % (TILE_N * columns) == 0
    stripe_tiles = n_tiles // columns
    block_rows = token_tiles * TILE_M
    assert m % block_rows == 0
    activation_words = activation_tile_bytes // 4
    activation_tiles = k_tiles * (block_rows // TILE_M)
    block_words = (1 + activation_tiles) * activation_words
    weight_tile_bytes = TILE_N * TILE_K * 9 // 8 if native_bfp16 else Q4_XDNA2_TILE_BYTES
    if weight_mode == "q2":
        assert q2_tile_bytes and q2_tile_bytes % 4 == 0
        weight_tile_bytes = q2_tile_bytes
    stripe_bytes = stripe_tiles * k_tiles * weight_tile_bytes
    # A chunk divides both native tile sizes. The shim can transfer a contiguous
    # stripe in either format, and the worker joins five or nine chunks.
    weight_chunk_bytes = 512 if unified else weight_tile_bytes
    a_type = np.ndarray[(activation_words,), np.dtype[np.int32]]
    w_type = np.ndarray[(weight_chunk_bytes,), np.dtype[np.uint8]]
    c_type = np.ndarray[(TILE_M * TILE_N,), np.dtype[np.float32]]
    row_type = np.ndarray[(worker_rows * TILE_N,), np.dtype[np.float32]]

    activation = ObjectFifo(a_type, name="array_activation")
    shared_a = activation.cons().forward(tile=Tile(0, 1))
    dma_a = activation.prod(tile=Tile(0, 0))
    multiply = Kernel("q4_xdna2_gemm_tile_16x64", kernel_obj, [a_type, w_type, row_type, np.int32])
    clear = Kernel("q4_xdna2_gemm_zero_16x64", kernel_obj, [row_type])
    finalize = Kernel("q4_xdna2_gemm_finalize_16x64", kernel_obj, [row_type])

    def project(in_a, in_w, out_c, multiply, clear, finalize, row, ks, ns):
        for _ in range_(ns):
            c = out_c.acquire(1)
            clear(c)
            for _ in range_(ks):
                a = in_a.acquire(1)
                w = in_w.acquire(1)
                multiply(a, w, c, row)
                in_a.release(1)
                in_w.release(1)
            finalize(c)
            out_c.release(1)

    def project_pair(in_a, in_w, out_c, multiply_pair, clear, finalize, row, ks, ns):
        for _ in range_(ns):
            c = out_c.acquire(2)
            clear(c[0])
            clear(c[1])
            for _ in range_(ks):
                a = in_a.acquire(2)
                w = in_w.acquire(1)
                multiply_pair(a[0], a[1], w, c[0], c[1], row)
                in_a.release(2)
                in_w.release(1)
            finalize(c[0])
            finalize(c[1])
            out_c.release(2)

    def worker(in_a, in_w, out_c, row, *kernels):
        row = arith.ConstantOp(IntegerType.get_signless(32), row).result
        cfg = in_a.acquire(1)
        ks = arith.index_cast(IndexType.get(), cfg[0])
        ns = arith.index_cast(IndexType.get(), cfg[1])
        if token_tiles == 2:
            # The first reserved control word selects the paired path.
            paired = cfg[3] != 0
        in_a.release(1)
        multiply, clear, finalize = kernels[:3]
        if token_tiles == 2:
            with if_(paired) as branch:
                project_pair(in_a, in_w, out_c, kernels[3], clear, finalize, row, ks, ns)
            with else_(branch):
                project(in_a, in_w, out_c, multiply, clear, finalize, row, ks, ns)
        else:
            project(in_a, in_w, out_c, multiply, clear, finalize, row, ks, ns)

    kernels = [multiply, clear, finalize]
    if token_tiles == 2:
        kernels.append(Kernel("q4_xdna2_gemm_pair_16x64", kernel_obj,
                              [a_type, a_type, w_type, row_type, row_type, np.int32]))

    def worker_quad(in_a, in_w, out_c, row, space, staged, prepare, update, clear, finalize, emit, copy_chunk=None):
        row = arith.ConstantOp(IntegerType.get_signless(32), row).result
        cfg = in_a.acquire(1)
        ks = arith.index_cast(IndexType.get(), cfg[0])
        ns = arith.index_cast(IndexType.get(), cfg[1])
        extra = cfg[3]
        if unified:
            mode = cfg[4]
            native = mode == 1
            idx = IndexType.get()
            q4_chunks = arith.ConstantOp(idx, Q4_XDNA2_TILE_BYTES // weight_chunk_bytes).result
            bfp_chunks = arith.ConstantOp(idx, TILE_N * TILE_K * 9 // 8 // weight_chunk_bytes).result
            zero = arith.ConstantOp(idx, 0).result
            chunk_count = arith.select(native, bfp_chunks, q4_chunks)
            chunk_start = arith.select(native, q4_chunks, zero)
        in_a.release(1)
        active = [extra > i for i in range(len(staged))]

        for _ in range_(ns):
            c = out_c.acquire(1)
            clear(c)
            for needed, strip in zip(active, staged):
                with if_(needed):
                    clear(strip)
            for _ in range_(ks):
                if unified:
                    for chunk in range_(chunk_start, chunk_start + chunk_count):
                        w = in_w.acquire(1)
                        copy_chunk(w, space, arith.index_cast(IntegerType.get_signless(32), chunk))
                        in_w.release(1)
                    prepare(space, mode)
                    packed = space
                else:
                    w = in_w.acquire(1)
                    packed = w
                    if not native_bfp16:
                        prepare(w, space)
                        in_w.release(1)
                        packed = space
                a = in_a.acquire(1)
                update(a, packed, c, row)
                in_a.release(1)
                for needed, strip in zip(active, staged):
                    with if_(needed):
                        a = in_a.acquire(1)
                        update(a, packed, strip, row)
                        in_a.release(1)
                if native_bfp16:
                    in_w.release(1)
            finalize(c)
            out_c.release(1)
            for needed, strip in zip(active, staged):
                with if_(needed):
                    dst = out_c.acquire(1)
                    emit(strip, dst)
                    out_c.release(1)

    if token_tiles == 4:
        # 64x64 BFP16 operands plus a cache-line-sized validity record.
        workspace_words = activation_words + 16 + (Q4_XDNA2_TILE_BYTES // 4 if unified else 0)
        workspace_type = np.ndarray[(workspace_words,), np.dtype[np.int32]]
        if unified:
            copy_chunk = Kernel("xdna2_copy_weight_chunk", kernel_obj, [w_type, workspace_type, np.int32])
            prepare = Kernel("xdna2_prepare_unified", kernel_obj, [workspace_type, np.int32])
            update = Kernel("xdna2_gemm_unified_16x64", kernel_obj, [a_type, workspace_type, row_type, np.int32])
        elif native_bfp16:
            prepare = None
            update = Kernel("bfp16_xdna2_gemm_stream_16x64", kernel_obj, [a_type, w_type, row_type, np.int32])
        else:
            prepare_prefix = "q2" if weight_mode == "q2" else "q4"
            prepare = Kernel(f"{prepare_prefix}_xdna2_gemm_prepare_bfp16", kernel_obj, [w_type, workspace_type])
            update = Kernel("q4_xdna2_gemm_stream_16x64", kernel_obj, [a_type, workspace_type, row_type, np.int32])
        emit = Kernel("q4_xdna2_gemm_emit_16x64", kernel_obj, [row_type, row_type])

    workers, dma_w, dma_c = [], [], []
    for col in range(columns):
        mem = Tile(col, 1)
        shim = Tile(col, 0)
        weight_name = "array_bfp_weights" if native_bfp16 else "array_weights"
        weights = ObjectFifo(w_type, name=f"{weight_name}_{col}")
        shared_w = weights.cons().forward(tile=mem)
        output = ObjectFifo(c_type, name=f"array_output_{col}")
        output_rows = output.prod().join(
            [r * worker_rows * TILE_N for r in range(rows)], tile=mem, obj_types=[row_type] * rows,
        )
        dma_w.append(weights.prod(tile=shim))
        dma_c.append(output.cons(tile=shim))
        for r, c_row in enumerate(output_rows):
            if token_tiles == 4:
                # Hold one output FIFO element during reduction, then emit the
                # remaining 16-row strips from L1 staging after the K loop.
                args = [shared_a.cons(), shared_w.cons(), c_row.prod(depth=1), r * worker_rows,
                         None if native_bfp16 else Buffer(workspace_type), [Buffer(row_type) for _ in range(3)],
                         prepare, update, clear, finalize, emit]
                if unified:
                    args.append(copy_chunk)
                workers.append(Worker(worker_quad, args, tile=Tile(col, r + 2), stack_size=8192))
            else:
                args = [shared_a.cons(), shared_w.cons(), c_row.prod(), r * worker_rows, *kernels]
                workers.append(Worker(worker, args, tile=Tile(col, r + 2), stack_size=8192))

    a_full = np.ndarray[(m // block_rows * block_words,), np.dtype[np.int32]]
    w_full = np.ndarray[(columns * stripe_bytes,), np.dtype[np.uint8]]
    c_full = np.ndarray[(m * n,), np.dtype[np.float32]]

    def sequence(a_fifo, a, w, c, *fifos):
        tap = TensorAccessPattern
        # Retire all shim transfers before issuing the next token block.
        # The core and MemTile ObjectFIFOs still ping-pong within each block.
        for block, group in TaskGroup.pipelined(m // block_rows, depth=1):
            start = block * block_words
            a_fifo.fill(a, tap=tap(a.shape, start, [1, 1, 1, activation_words], [0, 0, 0, 1]),
                         wait=True, group=group)
            a_fifo.fill(a, tap=tap(a.shape, start + activation_words,
                                    [stripe_tiles, 1, 1, activation_tiles * activation_words], [0, 0, 0, 1]),
                         wait=True, group=group)
            for col, fifo in enumerate(fifos[:columns]):
                fifo.fill(w, tap=tap(w.shape, col * stripe_bytes, [1, 1, 1, stripe_bytes], [0, 0, 0, 1]),
                          wait=True, group=group)
            for col, fifo in enumerate(fifos[columns:]):
                start = block * block_rows * n + col * stripe_tiles * TILE_N
                fifo.drain(c, tap=tap(c.shape, start, [1, stripe_tiles, block_rows, TILE_N], [0, TILE_N, n, 1]),
                           wait=True, group=group)

    runtime = Runtime(sequence, fn_args=[dma_a, a_full, w_full, c_full, *dma_w, *dma_c])
    return str(Program(NPU2(), runtime, workers=workers).resolve_program())
