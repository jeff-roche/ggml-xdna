#!/usr/bin/env python3
"""Run the compiled Q4_XDNA2 GEMM catalog on an XDNA2 NPU using HRX."""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
from aie.utils.hostruntime.hrxruntime.hostruntime import HRXHostRuntime
from aie.utils.hostruntime.hrxruntime.tensor import HRXTensor
from aie.utils.test import NPUKernel

from build_catalog import cosine_similarity, make_kernel_fixture, read_layout_constants
from q4_xdna2_gemm import TILE_K, TILE_N


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--abi-include", type=Path, required=True)
    parser.add_argument("--k", type=int, help="Verify one K dimension instead of the entire catalog")
    args = parser.parse_args()

    layout = read_layout_constants(args.abi_include)
    catalog = json.loads(args.catalog.read_text())
    if (catalog["abi_version"] != layout["Q4_XDNA2_TILE_VERSION"] or
            catalog["tile_bytes"] != layout["Q4_XDNA2_TILE_BYTES"] or
            catalog.get("activation_tile_version") != layout["Q4_XDNA2_ACTIVATION_TILE_VERSION"] or
            catalog["activation_tile_bytes"] != layout["Q4_XDNA2_ACTIVATION_TILE_BYTES"]):
        raise RuntimeError("The catalog does not match the current tile ABIs")
    runtime_gemm = catalog.get("runtime_gemm")
    entries = {"runtime template": runtime_gemm} if runtime_gemm else catalog["entries"]
    if args.k is not None:
        entries = {name: entry for name, entry in entries.items() if entry["k"] == args.k}
        if not entries:
            parser.error(f"no catalog entries for K={args.k}")

    for entry in entries.values():
        k_dim = entry["k"]
        n_dim = entry.get("n", TILE_N)
        a, w, ref = make_kernel_fixture(layout, k_dim, n_dim=n_dim)
        kernel = NPUKernel(xclbin_path=str(args.catalog.parent / entry["xclbin"]),
                           insts_path=str(args.catalog.parent / entry["insts"]), kernel_name="MLIR_AIE")
        activation = a.view(np.uint8).ravel()
        if runtime_gemm:
            header = np.zeros(layout["Q4_XDNA2_ACTIVATION_TILE_BYTES"], dtype=np.uint8)
            struct.pack_into("<II", header, 0, k_dim // TILE_K, n_dim // TILE_N)
            activation = np.concatenate((header, activation))
        a_device = HRXTensor(activation)
        w_device = HRXTensor(w.ravel())
        output = HRXTensor(np.full(ref.shape, np.nan, dtype=np.float32))
        runtime = HRXHostRuntime()
        handle = None
        try:
            handle = runtime.load(kernel)
            times_ms = []
            for _ in range(2):
                result = runtime.run(handle, [a_device, w_device, output])
                values = output.numpy()
                similarity = cosine_similarity(values, ref)
                max_error = float(np.max(np.abs(values - ref)))
                if not similarity >= 0.999:
                    raise RuntimeError(f"K={k_dim} N={n_dim} NPU result differs from FP32: {similarity=}, {max_error=}")
                times_ms.append(result.npu_time / 1e6)
        finally:
            handle = None
            runtime.cleanup()
        print(f"K={k_dim} N={n_dim}: two NPU runs passed; cosine={similarity:.8f}, "
              f"max_abs_diff={max_error:.6g}, dispatch_ms={times_ms}", flush=True)


if __name__ == "__main__":
    main()
