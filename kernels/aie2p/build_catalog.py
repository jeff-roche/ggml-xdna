#!/usr/bin/env python3
"""Compiles the AIE2P Q4_XDNA2 GEMM kernel catalog into ~/.cache/ggml-xdna/kernels/."""

import argparse
import ctypes
import json
import os
import pathlib
import shutil
import subprocess
import sys
import numpy as np

from q4_xdna2_gemm import build_q4_xdna2_gemm_mlir, Q4_XDNA2_TILE_BYTES, TILE_M, TILE_N, TILE_K

CATALOG_K_DIMS = [2048, 3072, 4096, 5120, 8192, 14336]


def find_peano_clang() -> str:
    candidates = [
        "/opt/iron-venv/lib/python3.12/site-packages/llvm-aie/bin/clang++",
        "/opt/iron-venv/lib/python3.12/site-packages/llvm_aie/bin/clang++",
        shutil.which("clang++") or "",
    ]
    for c in candidates:
        if c and os.path.exists(c):
            return c
    raise RuntimeError("Could not locate Peano/clang++ inside container")


def compile_host_verify_so(kernel_cc: pathlib.Path, abi_include: pathlib.Path, out_so: pathlib.Path):
    cmd = [
        "g++",
        "-O3",
        "-shared",
        "-fPIC",
        f"-I{abi_include}",
        str(kernel_cc),
        "-o",
        str(out_so),
    ]
    subprocess.run(cmd, check=True)


def verify_kernel_accuracy(so_path: pathlib.Path):
    """Standalone accuracy test comparing INT8 x Q4_XDNA2 affine GEMM vs FP32 reference."""
    lib = ctypes.CDLL(str(so_path))
    lib.q4_xdna2_gemm_tile_64x64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]

    rng = np.random.default_rng(42)
    a_fp32 = rng.standard_normal((TILE_M, TILE_K), dtype=np.float32)

    # Dynamic per-token INT8 quantization
    a_absmax = np.max(np.abs(a_fp32), axis=1).astype(np.float32)
    a_scales = np.where(a_absmax > 0, a_absmax / 127.0, 1.0).astype(np.float32)
    a_i8 = np.clip(np.round(a_fp32 / a_scales[:, None]), -127, 127).astype(np.int8)
    a_group_sum = np.stack(
        [np.sum(a_i8[:, :32], axis=1), np.sum(a_i8[:, 32:], axis=1)], axis=1
    ).astype(np.int32)

    # Construct a canonical Q4Xdna2Tile (2560 bytes) and its FP32 dequantized reference
    tile_buf = bytearray(Q4_XDNA2_TILE_BYTES)
    w_fp32 = np.zeros((TILE_N, TILE_K), dtype=np.float32)
    scales_f16 = rng.uniform(0.01, 0.08, size=(TILE_N, 2)).astype(np.float16)
    mins_f16 = rng.uniform(-0.5, -0.05, size=(TILE_N, 2)).astype(np.float16)
    qs = rng.integers(0, 16, size=(TILE_N, TILE_K), dtype=np.uint8)

    for n in range(TILE_N):
        mb_n, in_n = divmod(n, 8)
        for g_k in range(2):
            idx = n * 2 + g_k
            tile_buf[2048 + idx * 2 : 2048 + idx * 2 + 2] = scales_f16[n, g_k].tobytes()
            tile_buf[2304 + idx * 2 : 2304 + idx * 2 + 2] = mins_f16[n, g_k].tobytes()
        for k in range(TILE_K):
            mb_k, in_k = divmod(k, 8)
            mb_idx = mb_n * 8 + mb_k
            byte_off = mb_idx * 32 + in_n * 4 + (in_k // 2)
            q = int(qs[n, k])
            if k % 2 == 0:
                tile_buf[byte_off] = (tile_buf[byte_off] & 0xF0) | q
            else:
                tile_buf[byte_off] = (tile_buf[byte_off] & 0x0F) | (q << 4)
            w_fp32[n, k] = q * float(scales_f16[n, k // 32]) + float(mins_f16[n, k // 32])

    c_out = np.zeros((TILE_M, TILE_N), dtype=np.float32)
    w_arr = np.frombuffer(tile_buf, dtype=np.uint8)
    lib.q4_xdna2_gemm_tile_64x64(
        a_i8.ctypes.data,
        a_scales.ctypes.data,
        a_group_sum.ctypes.data,
        w_arr.ctypes.data,
        c_out.ctypes.data,
    )

    c_ref = a_fp32 @ w_fp32.T
    cos_sim = float(
        np.dot(c_out.ravel(), c_ref.ravel())
        / (np.linalg.norm(c_out.ravel()) * np.linalg.norm(c_ref.ravel()) + 1e-12)
    )
    print(f"[AIE2P Kernel Accuracy] 64x64x64 INT8xQ4_XDNA2 vs FP32 ref: cosine_sim={cos_sim:.6f}")
    assert cos_sim >= 0.999, f"cosine_sim {cos_sim} < 0.999"


def main():
    parser = argparse.ArgumentParser(description="Build AIE2P Q4_XDNA2 kernel catalog")
    parser.add_argument("--out-dir", required=True, type=pathlib.Path)
    parser.add_argument("--abi-include", required=True, type=pathlib.Path)
    args = parser.parse_args()

    out_dir: pathlib.Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    kernel_dir = pathlib.Path(__file__).parent
    kernel_cc = kernel_dir / "q4_xdna2_gemm_kernel.cc"

    # 1. Verify kernel accuracy against FP32 reference
    verify_so = out_dir / "libq4_xdna2_verify.so"
    compile_host_verify_so(kernel_cc, args.abi_include, verify_so)
    verify_kernel_accuracy(verify_so)
    verify_so.unlink(missing_ok=True)

    # 2. Compile AIE2P object file with Peano if available
    peano = find_peano_clang()
    aie_inc = "/opt/iron-venv/lib/python3.12/site-packages/mlir_aie/include"
    kernel_obj = out_dir / "q4_xdna2_gemm_kernel.o"
    peano_cmd = [
        peano,
        "-O2",
        "-std=c++20",
        "--target=aie2p-none-unknown-elf",
        f"-I{args.abi_include}",
        f"-I{aie_inc}",
        "-c",
        str(kernel_cc),
        "-o",
        str(kernel_obj),
    ]
    peano_res = subprocess.run(peano_cmd, capture_output=True, text=True)
    peano_ok = peano_res.returncode == 0
    if peano_ok:
        print(f"[Peano] Compiled AIE2P kernel object -> {kernel_obj}")
    else:
        print(f"[Peano] Note: Peano AIE2P compile exited {peano_res.returncode}: {peano_res.stderr[:240]}")

    # 3. Emit IRON MLIR + catalog metadata for each K dimension
    catalog = {"abi_version": 1, "tile_bytes": Q4_XDNA2_TILE_BYTES, "entries": {}}
    for k_dim in CATALOG_K_DIMS:
        mlir_path = out_dir / f"q4_xdna2_gemm_K{k_dim}.mlir"
        mlir_src = build_q4_xdna2_gemm_mlir(k_dim, kernel_obj=str(kernel_obj))
        mlir_path.write_text(mlir_src)
        catalog["entries"][str(k_dim)] = {
            "k": k_dim,
            "mlir": mlir_path.name,
            "xclbin": f"q4_xdna2_gemm_K{k_dim}.xclbin",
            "insts": f"q4_xdna2_gemm_K{k_dim}.insts.bin",
            "peano_obj_built": peano_ok,
        }
        print(f"[IRON] Emitted NPU2 MLIR for K={k_dim} -> {mlir_path.name}")

    manifest_path = out_dir / "catalog.json"
    manifest_path.write_text(json.dumps(catalog, indent=2))
    print(f"[Catalog] Wrote {manifest_path} ({len(CATALOG_K_DIMS)} K shapes)")


if __name__ == "__main__":
    main()
