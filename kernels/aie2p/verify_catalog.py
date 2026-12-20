#!/usr/bin/env python3
"""Run the compiled Q4_XDNA2 GEMM catalog on an XDNA2 NPU using HRX."""

import argparse
import json
import statistics
import struct
from pathlib import Path

import numpy as np
from aie.utils.hostruntime.hrxruntime.hostruntime import HRXHostRuntime
from aie.utils.hostruntime.hrxruntime.tensor import HRXTensor
from aie.utils.test import NPUKernel

from build_catalog import cosine_similarity, make_kernel_fixture, read_layout_constants
from q4_xdna2_gemm import TILE_K, TILE_M, TILE_N


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--abi-include", type=Path, required=True)
    parser.add_argument("--k", type=int, help="Verify one K dimension instead of the entire catalog")
    parser.add_argument("--runs", type=int, default=2, help="Dispatches per shape, including one warmup")
    parser.add_argument("--min-cosine", type=float, default=0.999)
    parser.add_argument("--tile-clock-mhz", type=float, help="Measured tile clock for converting core cycles to GOPS")
    parser.add_argument("--edge-factors", action="store_true", help="Include signed, zero and subnormal weight factors")
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must include one warmup and at least one timed dispatch")
    if args.tile_clock_mhz is not None and args.tile_clock_mhz <= 0:
        parser.error("--tile-clock-mhz must be positive")

    layout = read_layout_constants(args.abi_include)
    catalog = json.loads(args.catalog.read_text())
    if (catalog["abi_version"] != layout["Q4_XDNA2_TILE_VERSION"] or
            catalog["tile_bytes"] != layout["Q4_XDNA2_TILE_BYTES"]):
        raise RuntimeError("The catalog does not match the current weight ABI")
    compute_mode = catalog.get("compute_mode", "int8")
    if compute_mode == "int8":
        if (catalog.get("activation_tile_version") != layout["Q4_XDNA2_ACTIVATION_TILE_VERSION"] or
                catalog["activation_tile_bytes"] != layout["Q4_XDNA2_ACTIVATION_TILE_BYTES"]):
            raise RuntimeError("The catalog does not match the current activation ABI")
    else:
        from fp_activations import FP_TILE_BYTE_KEYS
        if (compute_mode not in FP_TILE_BYTE_KEYS or
                catalog["activation_tile_version"] != layout["Q4_XDNA2_ACTIVATION_FP_VERSION"] or
                catalog["activation_tile_bytes"] != layout[FP_TILE_BYTE_KEYS[compute_mode]]):
            raise RuntimeError("The catalog does not match a floating-point probe format")
    runtime_gemm = catalog.get("runtime_gemm")
    entries = {"runtime template": runtime_gemm} if runtime_gemm else catalog["entries"]
    if args.k is not None:
        entries = {name: entry for name, entry in entries.items() if entry["k"] == args.k}
        if not entries:
            parser.error(f"no catalog entries for K={args.k}")

    for entry in entries.values():
        m_dim = entry.get("m", TILE_M)
        k_dim = entry["k"]
        n_dim = entry.get("n", TILE_N)
        a, w, ref = make_kernel_fixture(layout, k_dim, n_dim=n_dim, m_dim=m_dim, edge_factors=args.edge_factors,
                                       compute_mode=compute_mode)
        kernel = NPUKernel(xclbin_path=str(args.catalog.parent / entry["xclbin"]),
                           insts_path=str(args.catalog.parent / entry["insts"]), kernel_name="MLIR_AIE")
        activation = a.view(np.uint8).ravel()
        if runtime_gemm or entry.get("array_columns"):
            array_columns = entry.get("array_columns", 1)
            tile_bytes = catalog["activation_tile_bytes"]
            if entry.get("pair_tokens"):
                blocks = activation.reshape(-1, 2, k_dim // TILE_K, tile_bytes)
                blocks = blocks.transpose(0, 2, 1, 3).reshape(len(blocks), -1)
            else:
                blocks = activation.reshape(m_dim // TILE_M, -1)
            packed = np.zeros((len(blocks), tile_bytes + blocks.shape[1]), dtype=np.uint8)
            header = struct.pack("<4I", k_dim // TILE_K, n_dim // (TILE_N * array_columns),
                                 0, int(entry.get("pair_tokens", False)))
            packed[:, :len(header)] = np.frombuffer(header, dtype=np.uint8)
            packed[:, tile_bytes:] = blocks
            activation = packed.ravel()
        a_device = HRXTensor(activation)
        w_device = HRXTensor(w.ravel())
        timing_words = entry.get("timing_words", 0)
        cycle_fields = entry.get("cycle_fields", ["core"] if timing_words else [])
        output = HRXTensor(np.full(ref.size + timing_words, np.nan, dtype=np.float32))
        runtime = HRXHostRuntime()
        handle = None
        try:
            handle = runtime.load(kernel)
            times_ms = []
            similarities = []
            errors = []
            cycles = []
            for _ in range(args.runs):
                result = runtime.run(handle, [a_device, w_device, output])
                data = output.numpy()
                values = data[:ref.size].reshape(ref.shape)
                if not np.isfinite(values).all():
                    raise RuntimeError(f"K={k_dim} N={n_dim}: nonfinite NPU output")
                similarity = cosine_similarity(values, ref)
                max_error = float(np.max(np.abs(values - ref)))
                if not similarity >= args.min_cosine:
                    raise RuntimeError(f"K={k_dim} N={n_dim} NPU result differs from FP32: {similarity=}, {max_error=}")
                times_ms.append(result.npu_time / 1e6)
                similarities.append(similarity)
                errors.append(max_error)
                if timing_words:
                    cycle_data = data[ref.size:ref.size + 2 * len(cycle_fields)].view("<u8")
                    cycles.append([int(value) for value in cycle_data])
                    if not cycles[-1][0]:
                        raise RuntimeError("The AIE2P cycle counter did not advance")
        finally:
            handle = None
            runtime.cleanup()
        median = statistics.median(times_ms[1:])
        ops = 2 * m_dim * k_dim * n_dim
        dispatch_gops = ops / (median * 1e6)
        print(f"M={m_dim} K={k_dim} N={n_dim}: {args.runs} finite NPU results; "
              f"min_cosine={min(similarities):.8f}, max_abs_diff={max(errors):.6g}, "
              f"dispatch_ms={times_ms}, warm_median_ms={median:.6f}, dispatch_GOPS={dispatch_gops:.3f}", flush=True)
        if cycles:
            core = [sample[0] for sample in cycles]
            ops_per_cycle = ops / statistics.median(core[1:])
            print(f"core_cycles={core}, ops_per_cycle={ops_per_cycle:.3f}")
            if len(cycle_fields) > 1:
                print("phase_cycles=" + json.dumps(dict(zip(cycle_fields, zip(*cycles)))), flush=True)
            if args.tile_clock_mhz is not None:
                print(f"core_GOPS={ops_per_cycle * args.tile_clock_mhz / 1000:.3f} "
                      f"at {args.tile_clock_mhz:g} MHz", flush=True)


if __name__ == "__main__":
    main()
