"""32-worker projection with one activation broadcast and one weight stream per column."""

import numpy as np
from aie.dialects import arith
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Kernel, ObjectFifo, Program, Runtime, Worker
from aie.iron.controlflow import else_, if_, range_
from aie.iron.device import NPU2, Tile
from aie.iron.runtime import TaskGroup
from aie.ir import IndexType, IntegerType

from q4_xdna2_gemm import Q4_XDNA2_TILE_BYTES, TILE_K, TILE_M, TILE_N


def build_array_mlir(m, k, n, columns, activation_tile_bytes, kernel_obj, pair_tokens=False):
    rows = 4
    worker_rows = TILE_M // rows
    k_tiles, n_tiles = k // TILE_K, n // TILE_N
    assert m % TILE_M == k % TILE_K == n % (TILE_N * columns) == 0
    stripe_tiles = n_tiles // columns
    block_rows = 2 * TILE_M if pair_tokens else TILE_M
    assert m % block_rows == 0
    activation_words = activation_tile_bytes // 4
    activation_tiles = k_tiles * (block_rows // TILE_M)
    block_words = (1 + activation_tiles) * activation_words
    stripe_bytes = stripe_tiles * k_tiles * Q4_XDNA2_TILE_BYTES
    a_type = np.ndarray[(activation_words,), np.dtype[np.int32]]
    w_type = np.ndarray[(Q4_XDNA2_TILE_BYTES,), np.dtype[np.uint8]]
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
        if pair_tokens:
            # The first reserved control word selects the paired path.
            paired = cfg[3] != 0
        in_a.release(1)
        multiply, clear, finalize = kernels[:3]
        if pair_tokens:
            with if_(paired) as branch:
                project_pair(in_a, in_w, out_c, kernels[3], clear, finalize, row, ks, ns)
            with else_(branch):
                project(in_a, in_w, out_c, multiply, clear, finalize, row, ks, ns)
        else:
            project(in_a, in_w, out_c, multiply, clear, finalize, row, ks, ns)

    kernels = [multiply, clear, finalize]
    if pair_tokens:
        kernels.append(Kernel("q4_xdna2_gemm_pair_16x64", kernel_obj,
                              [a_type, a_type, w_type, row_type, row_type, np.int32]))

    workers, dma_w, dma_c = [], [], []
    for col in range(columns):
        mem = Tile(col, 1)
        shim = Tile(col, 0)
        weights = ObjectFifo(w_type, name=f"array_weights_{col}")
        shared_w = weights.cons().forward(tile=mem)
        output = ObjectFifo(c_type, name=f"array_output_{col}")
        output_rows = output.prod().join(
            [r * worker_rows * TILE_N for r in range(rows)], tile=mem, obj_types=[row_type] * rows,
        )
        dma_w.append(weights.prod(tile=shim))
        dma_c.append(output.cons(tile=shim))
        for r, c_row in enumerate(output_rows):
            workers.append(Worker(
                worker, [shared_a.cons(), shared_w.cons(), c_row.prod(),
                         r * worker_rows, *kernels],
                tile=Tile(col, r + 2), stack_size=8192,
            ))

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
