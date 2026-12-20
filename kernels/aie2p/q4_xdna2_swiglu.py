"""SwiGLU prefill retaining the packed intermediate in one AIE2P MemTile."""

import numpy as np
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Kernel, ObjectFifo, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.dataflow.objectfifo import ObjectFifoLink


def build_swiglu_workers(runtime_types, gemm_obj, quant_obj, width, hidden, activation_bytes, weight_bytes, tile):
    kt, nt = width // tile, hidden // tile
    a_words = activation_bytes // 4
    a_type = np.ndarray[(a_words,), np.dtype[np.int32]]
    w_type = np.ndarray[(weight_bytes,), np.dtype[np.uint8]]
    c_type = np.ndarray[(tile * tile,), np.dtype[np.float32]]
    intermediate = np.ndarray[(nt * a_words,), np.dtype[np.int32]]
    a_gate = ObjectFifo(a_type, name="swiglu_a_gate", depth=2)
    a_up = ObjectFifo(a_type, name="swiglu_a_up", depth=2)
    w_gate = ObjectFifo(w_type, name="swiglu_w_gate", depth=2)
    w_up = ObjectFifo(w_type, name="swiglu_w_up", depth=2)
    w_down = ObjectFifo(w_type, name="swiglu_w_down", depth=2)
    gate = ObjectFifo(c_type, name="swiglu_gate", depth=1)
    up = ObjectFifo(c_type, name="swiglu_up", depth=1)
    fused = ObjectFifo(a_type, name="swiglu_packed", depth=1)
    collect = TensorAccessPattern((1, nt * a_words), 0, [1, 1, nt, a_words], [0, 0, a_words, 1])
    replay = ObjectFifo(intermediate, consumer_obj_type=a_type, name="swiglu_l2_replay", depth=1,
                        to_stream=collect, repeat_count=kt)
    ObjectFifoLink(fused.cons(), replay.prod(), dst_offsets=[0])
    out = ObjectFifo(c_type, name="swiglu_down", depth=2)

    gemm = Kernel("q4_xdna2_gemm_tile_64x64", gemm_obj, [a_type, w_type, c_type])
    gemm_rows = Kernel("q4_xdna2_gemm_tile_64x64_rows", gemm_obj, [a_type, w_type, c_type])
    zero = Kernel("q4_xdna2_gemm_zero_64x64", gemm_obj, [c_type])
    finalize = Kernel("q4_xdna2_gemm_finalize_64x64", gemm_obj, [c_type])
    swiglu = Kernel("q4_xdna2_swiglu_pack", quant_obj, [c_type, c_type, a_type])

    def gemm_worker(a, w, c, kernel, clear, finish, reduction, output):
        for _ in range_(output):
            dest = c.acquire(1)
            clear(dest)
            for _ in range_(reduction):
                act = a.acquire(1)
                weights = w.acquire(1)
                kernel(act, weights, dest)
                a.release(1)
                w.release(1)
            finish(dest)
            c.release(1)

    def activation_worker(gate, up, packed, combine):
        for _ in range_(nt):
            g = gate.acquire(1)
            u = up.acquire(1)
            q = packed.acquire(1)
            combine(g, u, q)
            gate.release(1)
            up.release(1)
            packed.release(1)

    def down_worker(a, w, c, kernel, clear, finish):
        gemm_worker(a, w, c, kernel, clear, finish, nt, kt)

    def gate_worker(a, w, c, kernel, clear, finish):
        gemm_worker(a, w, c, kernel, clear, finish, kt, nt)

    workers = [
        Worker(gate_worker, fn_args=[a_gate.cons(), w_gate.cons(), gate.prod(), gemm, zero, finalize]),
        Worker(gate_worker, fn_args=[a_up.cons(), w_up.cons(), up.prod(), gemm, zero, finalize]),
        Worker(activation_worker, fn_args=[gate.cons(), up.cons(), fused.prod(), swiglu]),
        Worker(down_worker, fn_args=[replay.cons(depth=2), w_down.cons(), out.prod(), gemm_rows, zero, finalize]),
    ]

    def sequence(a0, wg, sink, wu, wd, a1, source, weights_gate, dest, weights_up, weights_down):
        tap = TensorAccessPattern
        a_pattern = tap(source.shape, 0, [nt, 1, 1, kt * a_words], [0, 0, 0, 1])
        w_pattern = tap(weights_gate.shape, 0, [1, 1, 1, kt * nt * weight_bytes], [0, 0, 0, 1])
        c_pattern = tap(dest.shape, 0, [1, kt, tile, tile], [0, tile, width, 1])
        a0.fill(source, tap=a_pattern)
        a1.fill(source, tap=a_pattern)
        wg.fill(weights_gate, tap=w_pattern)
        wu.fill(weights_up, tap=w_pattern)
        wd.fill(weights_down, tap=w_pattern)
        sink.drain(dest, tap=c_pattern, wait=True)

    runtime = Runtime(sequence, name="swiglu", fn_args=[
        a_gate.prod(), w_gate.prod(), out.cons(), w_up.prod(), w_down.prod(), a_up.prod(), *runtime_types,
    ])
    return workers, runtime
