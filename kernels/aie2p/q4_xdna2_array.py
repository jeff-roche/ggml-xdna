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
                     weight_mode="q4", q2_tile_bytes=None, activation_slices=1, split_broadcast=1):
    if weight_mode not in ("q4", "q4v3", "mxfp4", "q2", "bfp16", "unified"):
        raise ValueError(f"Unknown weight mode: {weight_mode}")
    if activation_slices not in (1, 4):
        raise ValueError(f"Unsupported activation_slices: {activation_slices}")
    if split_broadcast not in (1, 2):
        raise ValueError(f"Unsupported split_broadcast: {split_broadcast}")
    if split_broadcast == 2 and (columns != 8 or activation_slices != 4 or token_tiles < 4):
        raise ValueError("Dual-4x4 split broadcast requires 8 columns, 4 activation slices, and token_tiles >= 4")
    native_bfp16 = weight_mode == "bfp16"
    q4v3 = weight_mode == "q4v3"
    mxfp4 = weight_mode == "mxfp4"
    unified = weight_mode == "unified"
    if weight_mode != "q4" and (columns != 8 or token_tiles < 4):
        raise ValueError("Specialized weight modes require the 4x8 multi-strip array")
    if activation_slices == 4 and (columns not in (4, 8) or token_tiles < 4):
        raise ValueError("Row-sliced activations require the multi-strip array")
    rows = 4
    worker_rows = TILE_M // rows
    k_tiles, n_tiles = k // TILE_K, n // TILE_N
    assert m % TILE_M == k % TILE_K == n % (TILE_N * columns) == 0
    stripe_tiles = n_tiles // columns
    block_rows = token_tiles * TILE_M
    assert m % block_rows == 0
    activation_words = activation_tile_bytes // 4
    activation_tiles = k_tiles * (block_rows // TILE_M)
    plane_words = activation_tiles * activation_words
    block_words = activation_words + activation_slices * plane_words
    weight_tile_bytes = TILE_N * TILE_K * 9 // 8 if native_bfp16 else Q4_XDNA2_TILE_BYTES
    if weight_mode == "q2":
        assert q2_tile_bytes and q2_tile_bytes % 4 == 0
        weight_tile_bytes = q2_tile_bytes
    if q4v3:
        assert k % 256 == 0
        stripe_bytes = stripe_tiles * (k // 256) * 9216
        weight_chunk_bytes = 1024
    elif mxfp4:
        assert k % 256 == 0
        stripe_bytes = stripe_tiles * (k // 256) * 8704
        weight_chunk_bytes = 512
    else:
        stripe_bytes = stripe_tiles * k_tiles * weight_tile_bytes
        # A chunk divides both native tile sizes. The shim can transfer a contiguous
        # stripe in either format, and the worker joins five or nine chunks.
        weight_chunk_bytes = 512 if unified else weight_tile_bytes
    a_type = np.ndarray[(activation_words,), np.dtype[np.int32]]
    w_type = np.ndarray[(weight_chunk_bytes,), np.dtype[np.uint8]]
    c_type = np.ndarray[(TILE_M * TILE_N,), np.dtype[np.float32]]
    row_type = np.ndarray[(worker_rows * TILE_N,), np.dtype[np.float32]]

    if split_broadcast == 2:
        # Dual-4x4 split broadcast: Left half cols 0..3 via Tile(0..3, 0->1),
        # Right half cols 4..7 via Tile(4..7, 0->1). 8 activation MM2S channels total.
        activations = [
            ObjectFifo(a_type, depth=2, name=f"array_activation_h{h}_r{r}")
            for h in range(2) for r in range(rows)
        ]
        shared_a = [
            act.cons().forward(tile=Tile(h * 4 + r, 1))
            for idx, act in enumerate(activations)
            for h, r in [divmod(idx, rows)]
        ]
        dma_a = [
            act.prod(tile=Tile(h * 4 + r, 0))
            for idx, act in enumerate(activations)
            for h, r in [divmod(idx, rows)]
        ]
    elif activation_slices == 4:
        slice_cols = [r * (columns // rows) for r in range(rows)]
        activations = [ObjectFifo(a_type, depth=2, name=f"array_activation_r{r}") for r in range(rows)]
        shared_a = [act.cons().forward(tile=Tile(slice_cols[r], 1)) for r, act in enumerate(activations)]
        dma_a = [act.prod(tile=Tile(slice_cols[r], 0)) for r, act in enumerate(activations)]
    else:
        activation = ObjectFifo(a_type, name="array_activation")
        shared_a = [activation.cons().forward(tile=Tile(0, 1))]
        dma_a = [activation.prod(tile=Tile(0, 0))]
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

    def worker_quad_body(is_right_half, in_a, in_w, out_c, row, space, staged, prepare, update, clear, finalize, emit, extra_fn=None, meta=None):
        row = arith.ConstantOp(IntegerType.get_signless(32), row).result
        cfg = in_a.acquire(1)
        ks = arith.index_cast(IndexType.get(), cfg[0])
        if is_right_half:
            ns_r = cfg[5]
            zero_ns = arith.ConstantOp(IntegerType.get_signless(32), 0).result
            ns_i32 = arith.select(ns_r != zero_ns, ns_r, cfg[1])
            ns = arith.index_cast(IndexType.get(), ns_i32)
        else:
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
        full_group = extra == len(staged)
        if q4v3 or mxfp4:
            zero_i32 = arith.ConstantOp(IntegerType.get_signless(32), 0).result
            one_i32 = arith.ConstantOp(IntegerType.get_signless(32), 1).result
        if mxfp4:
            two_i32 = arith.ConstantOp(IntegerType.get_signless(32), 2).result
            three_i32 = arith.ConstantOp(IntegerType.get_signless(32), 3).result

        for _ in range_(ns):
            c = out_c.acquire(1)
            clear(c)
            for needed, strip in zip(active, staged):
                with if_(needed):
                    clear(strip)
            if q4v3:
                with if_(full_group) as branch:
                    for _ in range_(ks):
                        hdr = in_w.acquire(1)
                        extra_fn(hdr, meta)
                        in_w.release(1)
                        for q in range_(4):
                            q_i32 = arith.index_cast(IntegerType.get_signless(32), q)
                            w0 = in_w.acquire(1)
                            prepare(meta, w0, space, q_i32, zero_i32)
                            in_w.release(1)
                            w1 = in_w.acquire(1)
                            prepare(meta, w1, space, q_i32, one_i32)
                            in_w.release(1)
                            a = in_a.acquire(1)
                            update(a, space, c, row)
                            in_a.release(1)
                            for strip in staged:
                                a = in_a.acquire(1)
                                update(a, space, strip, row)
                                in_a.release(1)
                with else_(branch):
                    for _ in range_(ks):
                        hdr = in_w.acquire(1)
                        extra_fn(hdr, meta)
                        in_w.release(1)
                        for q in range_(4):
                            q_i32 = arith.index_cast(IntegerType.get_signless(32), q)
                            w0 = in_w.acquire(1)
                            prepare(meta, w0, space, q_i32, zero_i32)
                            in_w.release(1)
                            w1 = in_w.acquire(1)
                            prepare(meta, w1, space, q_i32, one_i32)
                            in_w.release(1)
                            a = in_a.acquire(1)
                            update(a, space, c, row)
                            in_a.release(1)
                            for needed, strip in zip(active, staged):
                                with if_(needed):
                                    a = in_a.acquire(1)
                                    update(a, space, strip, row)
                                    in_a.release(1)
            elif mxfp4:
                with if_(full_group) as branch:
                    for _ in range_(ks):
                        hdr = in_w.acquire(1)
                        extra_fn(hdr, meta)
                        in_w.release(1)
                        for q in range_(4):
                            q_i32 = arith.index_cast(IntegerType.get_signless(32), q)
                            for p_i32 in (zero_i32, one_i32, two_i32, three_i32):
                                w_chunk = in_w.acquire(1)
                                prepare(meta, w_chunk, space, q_i32, p_i32)
                                in_w.release(1)
                            a = in_a.acquire(1)
                            update(a, space, c, row)
                            in_a.release(1)
                            for strip in staged:
                                a = in_a.acquire(1)
                                update(a, space, strip, row)
                                in_a.release(1)
                with else_(branch):
                    for _ in range_(ks):
                        hdr = in_w.acquire(1)
                        extra_fn(hdr, meta)
                        in_w.release(1)
                        for q in range_(4):
                            q_i32 = arith.index_cast(IntegerType.get_signless(32), q)
                            for p_i32 in (zero_i32, one_i32, two_i32, three_i32):
                                w_chunk = in_w.acquire(1)
                                prepare(meta, w_chunk, space, q_i32, p_i32)
                                in_w.release(1)
                            a = in_a.acquire(1)
                            update(a, space, c, row)
                            in_a.release(1)
                            for needed, strip in zip(active, staged):
                                with if_(needed):
                                    a = in_a.acquire(1)
                                    update(a, space, strip, row)
                                    in_a.release(1)
            elif activation_slices == 4:
                with if_(full_group) as branch:
                    for _ in range_(ks):
                        w = in_w.acquire(1)
                        packed = w
                        if not native_bfp16:
                            prepare(w, space)
                            in_w.release(1)
                            packed = space
                        a = in_a.acquire(1)
                        update(a, packed, c, row)
                        in_a.release(1)
                        for strip in staged:
                            a = in_a.acquire(1)
                            update(a, packed, strip, row)
                            in_a.release(1)
                        if native_bfp16:
                            in_w.release(1)
                with else_(branch):
                    for _ in range_(ks):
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
            else:
                for _ in range_(ks):
                    if unified:
                        for chunk in range_(chunk_start, chunk_start + chunk_count):
                            w = in_w.acquire(1)
                            extra_fn(w, space, arith.index_cast(IntegerType.get_signless(32), chunk))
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

    def worker_quad(in_a, in_w, out_c, row, space, staged, prepare, update, clear, finalize, emit, extra_fn=None, meta=None):
        worker_quad_body(False, in_a, in_w, out_c, row, space, staged, prepare, update, clear, finalize, emit, extra_fn, meta)

    def worker_quad_right(in_a, in_w, out_c, row, space, staged, prepare, update, clear, finalize, emit, extra_fn=None, meta=None):
        worker_quad_body(True, in_a, in_w, out_c, row, space, staged, prepare, update, clear, finalize, emit, extra_fn, meta)

    if token_tiles >= 4:
        # 64x64 BFP16 operands plus a cache-line-sized validity record.
        bfp16_tile_words = TILE_N * TILE_K * 9 // 8 // 4
        workspace_words = bfp16_tile_words + 16 + (Q4_XDNA2_TILE_BYTES // 4 if unified else 0)
        workspace_type = np.ndarray[(workspace_words,), np.dtype[np.int32]]
        if unified:
            copy_chunk = Kernel("xdna2_copy_weight_chunk", kernel_obj, [w_type, workspace_type, np.int32])
            prepare = Kernel("xdna2_prepare_unified", kernel_obj, [workspace_type, np.int32])
            update = Kernel("xdna2_gemm_unified_16x64", kernel_obj, [a_type, workspace_type, row_type, np.int32])
        elif q4v3:
            meta_words = 8 * 64 * 2 + 16
            meta_type = np.ndarray[(meta_words,), np.dtype[np.int32]]
            decode_hdr = Kernel("q4v3_xdna2_decode_header", kernel_obj, [w_type, meta_type])
            prepare = Kernel("q4v3_xdna2_prepare_half", kernel_obj, [meta_type, w_type, workspace_type, np.int32, np.int32])
            update = Kernel("q4_xdna2_gemm_stream_16x64", kernel_obj, [a_type, workspace_type, row_type, np.int32])
        elif mxfp4:
            meta_words = 128 + 16
            meta_type = np.ndarray[(meta_words,), np.dtype[np.int32]]
            decode_hdr = Kernel("mxfp4_xdna2_decode_scales", kernel_obj, [w_type, meta_type])
            prepare = Kernel("mxfp4_xdna2_prepare_strip_pair", kernel_obj, [meta_type, w_type, workspace_type, np.int32, np.int32])
            update = Kernel("q4_xdna2_gemm_stream_16x64", kernel_obj, [a_type, workspace_type, row_type, np.int32])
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
        weights = ObjectFifo(w_type, depth=4 if (q4v3 or mxfp4) else 2, name=f"{weight_name}_{col}")
        shared_w = weights.cons().forward(tile=mem)
        out_mem_depth = 4 if (activation_slices == 4 and token_tiles >= 8) else 2
        output = ObjectFifo(c_type, depth=out_mem_depth, name=f"array_output_{col}")
        output_rows = output.prod().join(
            [r * worker_rows * TILE_N for r in range(rows)], tile=mem, obj_types=[row_type] * rows,
        )
        dma_w.append(weights.prod(tile=shim))
        dma_c.append(output.cons(tile=shim))
        for r, c_row in enumerate(output_rows):
            if split_broadcast == 2:
                half = col // 4
                a_cons = shared_a[half * rows + r].cons()
            else:
                a_cons = shared_a[r].cons() if activation_slices == 4 else shared_a[0].cons()
            worker_row_arg = 0 if activation_slices == 4 else r * worker_rows
            if token_tiles >= 4:
                # Hold one output FIFO element during reduction, then emit the
                # remaining 16-row strips from L1 staging after the K loop.
                out_depth = 2 if (activation_slices == 4 and not native_bfp16) else 1
                args = [a_cons, shared_w.cons(), c_row.prod(depth=out_depth), worker_row_arg,
                         None if native_bfp16 else Buffer(workspace_type),
                         [Buffer(row_type) for _ in range(token_tiles - 1)],
                         prepare, update, clear, finalize, emit]
                if unified:
                    args.append(copy_chunk)
                elif q4v3 or mxfp4:
                    args.extend([decode_hdr, Buffer(meta_type)])
                worker_stack = (1024 if native_bfp16 else (2048 if (q4v3 or mxfp4) else 3072)) if (activation_slices == 4 and token_tiles >= 8) else 8192
                w_fn = worker_quad_right if (split_broadcast == 2 and col >= 4) else worker_quad
                workers.append(Worker(w_fn, args, tile=Tile(col, r + 2), stack_size=worker_stack))
            else:
                args = [a_cons, shared_w.cons(), c_row.prod(), worker_row_arg, *kernels]
                workers.append(Worker(worker, args, tile=Tile(col, r + 2), stack_size=8192))

    a_full = np.ndarray[(m // block_rows * block_words,), np.dtype[np.int32]]
    if split_broadcast == 2:
        half_cols = columns // 2
        half_n = n // 2
        w_half_full = np.ndarray[(half_cols * stripe_bytes,), np.dtype[np.uint8]]
        c_half_full = np.ndarray[(m * half_n,), np.dtype[np.float32]]

        def sequence_dual(a, w_l, c_l, w_r, c_r, *fifos):
            tap = TensorAccessPattern
            n_act = 2 * activation_slices
            a_fifos = fifos[:n_act]
            w_fifos = fifos[n_act : n_act + columns]
            c_fifos = fifos[n_act + columns :]
            for block, group in TaskGroup.pipelined(m // block_rows, depth=1):
                start = block * block_words
                for a_fifo in a_fifos:
                    a_fifo.fill(a, tap=tap(a.shape, start, [1, 1, 1, activation_words], [0, 0, 0, 1]),
                                wait=True, group=group)
                for h in range(2):
                    for r in range(activation_slices):
                        a_fifos[h * activation_slices + r].fill(
                            a, tap=tap(a.shape, start + activation_words + r * plane_words,
                                       [stripe_tiles, 1, 1, plane_words], [0, 0, 0, 1]),
                            wait=True, group=group)
                for col, fifo in enumerate(w_fifos):
                    if col < half_cols:
                        fifo.fill(w_l, tap=tap(w_l.shape, col * stripe_bytes, [1, 1, 1, stripe_bytes], [0, 0, 0, 1]),
                                  wait=True, group=group)
                    else:
                        fifo.fill(w_r, tap=tap(w_r.shape, (col - half_cols) * stripe_bytes, [1, 1, 1, stripe_bytes], [0, 0, 0, 1]),
                                  wait=True, group=group)
                for col, fifo in enumerate(c_fifos):
                    if col < half_cols:
                        c_start = block * block_rows * half_n + col * stripe_tiles * TILE_N
                        fifo.drain(c_l, tap=tap(c_l.shape, c_start, [1, stripe_tiles, block_rows, TILE_N], [0, TILE_N, half_n, 1]),
                                   wait=True, group=group)
                    else:
                        c_start = block * block_rows * half_n + (col - half_cols) * stripe_tiles * TILE_N
                        fifo.drain(c_r, tap=tap(c_r.shape, c_start, [1, stripe_tiles, block_rows, TILE_N], [0, TILE_N, half_n, 1]),
                                   wait=True, group=group)

        runtime = Runtime(sequence_dual, fn_args=[a_full, w_half_full, c_half_full, w_half_full, c_half_full, *dma_a, *dma_w, *dma_c])
    else:
        w_full = np.ndarray[(columns * stripe_bytes,), np.dtype[np.uint8]]
        c_full = np.ndarray[(m * n,), np.dtype[np.float32]]

        def sequence(a, w, c, *fifos):
            tap = TensorAccessPattern
            a_fifos = fifos[:activation_slices]
            w_fifos = fifos[activation_slices : activation_slices + columns]
            c_fifos = fifos[activation_slices + columns :]
            # Retire all shim transfers before issuing the next token block.
            # The core and MemTile ObjectFIFOs still ping-pong within each block.
            for block, group in TaskGroup.pipelined(m // block_rows, depth=1):
                start = block * block_words
                for a_fifo in a_fifos:
                    a_fifo.fill(a, tap=tap(a.shape, start, [1, 1, 1, activation_words], [0, 0, 0, 1]),
                                wait=True, group=group)
                for r, a_fifo in enumerate(a_fifos):
                    a_fifo.fill(a, tap=tap(a.shape, start + activation_words + r * plane_words,
                                           [stripe_tiles, 1, 1, plane_words], [0, 0, 0, 1]),
                                wait=True, group=group)
                for col, fifo in enumerate(w_fifos):
                    fifo.fill(w, tap=tap(w.shape, col * stripe_bytes, [1, 1, 1, stripe_bytes], [0, 0, 0, 1]),
                              wait=True, group=group)
                for col, fifo in enumerate(c_fifos):
                    c_start = block * block_rows * n + col * stripe_tiles * TILE_N
                    fifo.drain(c, tap=tap(c.shape, c_start, [1, stripe_tiles, block_rows, TILE_N], [0, TILE_N, n, 1]),
                               wait=True, group=group)

        runtime = Runtime(sequence, fn_args=[a_full, w_full, c_full, *dma_a, *dma_w, *dma_c])
    return str(Program(NPU2(), runtime, workers=workers).resolve_program())
