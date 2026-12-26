#!/usr/bin/env python3
"""Compiles the AIE2P Q4_XDNA2 GEMM kernel catalog into ~/.cache/ggml-xdna/kernels/."""

import argparse
import ctypes
import json
import pathlib
import shutil
import struct
import subprocess
import tempfile
import numpy as np
import aie

from q4_xdna2_gemm import build_q4_xdna2_gemm_mlir, Q4_XDNA2_TILE_BYTES, TILE_M, TILE_N, TILE_K

CATALOG_K_DIMS = [2048, 3072, 4096, 5120, 8192, 14336]
# Attention K/V projections in the Gemma E2B and Qwen verification models.
PREFILL_SHAPES = [(1536, 256), (5120, 1024)]
ARRAY_SHAPES = [
    # Gemma E2B
    (1536, 256), (1536, 512), (1536, 2048), (1536, 4096), (1536, 6144), (1536, 12288),
    (2048, 1536), (4096, 1536), (6144, 1536), (12288, 1536),
    # Qwen 27B and 32B
    (5120, 1024), (5120, 5120), (5120, 6144), (5120, 10240), (5120, 12288),
    (5120, 17408), (5120, 27648), (6144, 5120), (12288, 5120), (17408, 5120), (27648, 5120),
    # TinyLlama
    (2048, 256), (2048, 2048), (2048, 5632), (5632, 2048),
]


def find_peano_clang() -> str:
    clang = shutil.which("clang++")
    if not clang:
        raise RuntimeError("Could not locate Peano clang++ on PATH")
    targets = subprocess.check_output([clang, "--print-targets"], text=True)
    if not any(line.split()[:1] == ["aie2p"] for line in targets.splitlines()):
        raise RuntimeError(f"{clang} does not support AIE2P")
    return clang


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


def read_layout_constants(abi_include: pathlib.Path) -> dict[str, int]:
    constants = {}
    for line in (abi_include / "q4_xdna2_layout.h").read_text().splitlines():
        parts = line.split()
        if (len(parts) == 3 and parts[0] == "#define"
                and parts[1].startswith(("Q4_XDNA2_", "Q2_XDNA2_")) and parts[2][0].isdigit()):
            constants[parts[1]] = int(parts[2].rstrip("uUlL"), 0)
    return constants


def make_kernel_fixture(layout: dict[str, int], k_dim: int, seed: int = 42, n_dim: int = TILE_N,
                         m_dim: int = TILE_M, edge_factors: bool = False, compute_mode: str = "int8"):
    rng = np.random.default_rng(seed)
    k_tiles = k_dim // TILE_K
    a_fp32 = rng.standard_normal((m_dim, k_dim), dtype=np.float32)

    group_size = layout["Q4_XDNA2_GROUP_SIZE"]
    groups_per_tile = TILE_K // group_size
    if compute_mode == "int8":
        groups = a_fp32.reshape(m_dim, k_tiles, groups_per_tile, group_size)
        a_scales = np.max(np.abs(groups), axis=-1) / np.float32(127)
        inv = np.divide(np.float32(1), a_scales, out=np.zeros_like(a_scales), where=a_scales != 0)
        a_i8 = np.rint(groups * inv[..., None]).astype(np.int8)
        scaled_sums = a_i8.sum(axis=-1, dtype=np.int32).astype(np.float32) * a_scales
        activation_type = np.dtype([
            ("values", np.int8, (TILE_M, TILE_K)),
            ("scales", "<f4", (TILE_M, groups_per_tile)),
            ("scaled_sums", "<f4", (TILE_M, groups_per_tile)),
        ])
        if activation_type.itemsize != layout["Q4_XDNA2_ACTIVATION_TILE_BYTES"]:
            raise RuntimeError("Invalid activation tile size")
        m_tiles = m_dim // TILE_M
        a_tiles = np.empty((m_tiles, k_tiles), dtype=activation_type)
        a_tiles["values"] = a_i8.reshape(m_tiles, TILE_M, k_tiles, TILE_K).transpose(0, 2, 1, 3)
        a_tiles["scales"] = a_scales.astype(np.float16).reshape(m_tiles, TILE_M, k_tiles, groups_per_tile).transpose(0, 2, 1, 3)
        a_tiles["scaled_sums"] = scaled_sums.astype(np.float16).reshape(m_tiles, TILE_M, k_tiles, groups_per_tile).transpose(0, 2, 1, 3)
    else:
        from fp_activations import pack_fp_activations
        a_tiles = pack_fp_activations(a_fp32, compute_mode)

    # Exercise both row formats and compute the FP32 reference from the original factors.
    alignment = layout["Q4_XDNA2_TILE_ALIGN"]
    n_tiles = n_dim // TILE_N
    weight_bytes = n_tiles * k_tiles * Q4_XDNA2_TILE_BYTES
    tile_storage = np.zeros(weight_bytes + alignment - 1, dtype=np.uint8)
    tile_offset = -tile_storage.ctypes.data % alignment
    w_tiles = tile_storage[tile_offset : tile_offset + weight_bytes].reshape(n_tiles * k_tiles, Q4_XDNA2_TILE_BYTES)
    w_fp32 = np.zeros((n_dim, k_dim), dtype=np.float32)
    for ti, tile_buf in enumerate(w_tiles):
        tn, tk = divmod(ti, k_tiles)
        factors = rng.uniform(0.001, 0.012, size=(TILE_N, 2)).astype("<f2")
        if edge_factors:
            # Include zero, binary16 subnormals, and negative normal factors
            # in both the Q4_0 and Q4_K rows.
            factors[:6] = [[0.0, -0.0], [-0.0, 0.0],
                           [-2**-24, 2**-24], [2**-24, -2**-24],
                           [-0.007, 0.003], [-0.005, 0.004]]
        sc = rng.integers(0, 64, size=(TILE_N, 2))
        mn = rng.integers(0, 64, size=(TILE_N, 2))
        qs = rng.integers(0, 16, size=(TILE_N, TILE_K), dtype=np.uint8)
        q_microtiles = qs.reshape(TILE_N // 8, 8, TILE_K // 8, 8).transpose(0, 2, 1, 3)
        packed = q_microtiles[..., ::2] | (q_microtiles[..., 1::2] << 4)
        tile_buf[:layout["Q4_XDNA2_QWEIGHTS_BYTES"]] = packed.ravel()
        for n in range(TILE_N):
            d0, d1 = (float(value) for value in factors[n])
            struct.pack_into("<ee", tile_buf, 2048 + n * 4, d0, d1)
            if n % 2 == 0:
                scales = (d0, d1)
                offsets = (-8 * d0, -8 * d1)
            else:
                scales = d0 * sc[n]
                offsets = -d1 * mn[n]
                coeff = sc[n] | (mn[n] << layout["Q4_XDNA2_MIN_MULTIPLIER_SHIFT"])
                coeff[0] |= layout["Q4_XDNA2_Q4_K_TAG"]
                struct.pack_into("<HH", tile_buf, 2304 + n * 4, *coeff)
            row = w_fp32[tn * TILE_N + n, tk * TILE_K : (tk + 1) * TILE_K].reshape(groups_per_tile, group_size)
            row[:] = qs[n].reshape(groups_per_tile, group_size) * np.asarray(scales)[:, None] + np.asarray(offsets)[:, None]
    return a_tiles, w_tiles, a_fp32 @ w_fp32.T


def cosine_similarity(out, ref):
    a = out.astype(np.float64).ravel()
    b = ref.astype(np.float64).ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def verify_kernel_accuracy(so_path: pathlib.Path, layout: dict[str, int]):
    """Check the packed kernel against a FP32 reference on the host."""
    lib = ctypes.CDLL(str(so_path))
    lib.q4_xdna2_gemm_zero_64x64.argtypes = [ctypes.c_void_p]
    lib.q4_xdna2_gemm_zero_64x64.restype = None
    lib.q4_xdna2_gemm_tile_64x64.argtypes = [ctypes.c_void_p] * 3
    lib.q4_xdna2_gemm_tile_64x64.restype = None
    a_tiles, w_tiles, c_ref = make_kernel_fixture(layout, TILE_K)
    c_out = np.full((TILE_M, TILE_N), np.nan, dtype=np.float32)
    lib.q4_xdna2_gemm_zero_64x64(c_out.ctypes.data)
    lib.q4_xdna2_gemm_tile_64x64(a_tiles.ctypes.data, w_tiles.ctypes.data, c_out.ctypes.data)
    cos_sim = cosine_similarity(c_out, c_ref)
    print(f"[AIE2P Kernel Accuracy] 64x64x64 INT8xQ4_XDNA2 vs FP32 ref: cosine_sim={cos_sim:.6f}")
    if not cos_sim >= 0.999:
        raise RuntimeError(f"cosine_sim {cos_sim} < 0.999")


def compile_artifact(stage, stem, k_dim, n_dim, activation_bytes, kernel_obj, peano_root, control_bytes=0,
                     rms_obj=None, rms_width=0, row_bytes=0, swiglu_width=0, swiglu_hidden=0, timing_words=0,
                     m_dim=TILE_M, array_columns=0, profile_phases=False, compute_mode="int8", token_tiles=1,
                     weight_mode="q4", q2_tile_bytes=None, activation_slices=1, split_broadcast=1):
    mlir = stage / f"{stem}.mlir"
    xclbin = stage / f"{stem}.xclbin"
    insts_name = f"{stem}.{{0}}.insts.bin" if rms_obj else f"{stem}.insts.bin"
    if array_columns:
        from q4_xdna2_array import build_array_mlir
        mlir.write_text(build_array_mlir(m_dim, k_dim, n_dim, array_columns, activation_bytes,
                                         kernel_obj.name, token_tiles, weight_mode, q2_tile_bytes,
                                         activation_slices, split_broadcast))
    else:
        mlir.write_text(build_q4_xdna2_gemm_mlir(
            k_dim, activation_bytes, kernel_obj.name, n_dim, control_bytes,
            rms_obj.name if rms_obj else None, rms_width, row_bytes, swiglu_width, swiglu_hidden,
            timing_words, profile_phases, compute_mode,
        ))
    compile_dir = stage / stem
    audit = weight_mode in ("q2", "bfp16", "q4v3", "mxfp4") or activation_slices > 1
    subprocess.run([
        "aiecc", f"--peano={peano_root}", "--get-xclbin", "--get-npu-insts",
        *(["--dump-intermediates"] if audit else []),
        f"--xclbin-name={xclbin.name}", f"--npu-insts-name={insts_name}",
        f"--output-dir={stage}", f"--tmpdir={compile_dir}", mlir.name,
    ], cwd=stage, check=True)
    with xclbin.open("rb") as image:
        if image.read(8) != b"xclbin2\0":
            raise RuntimeError(f"Invalid xclbin: {xclbin}")
    if rms_obj:
        insts = next(stage.glob(f"{stem}.*projection.insts.bin"))
        rms_insts = next(stage.glob(f"{stem}.*rmsnorm.insts.bin"))
    else:
        insts = stage / insts_name
        rms_insts = None
    insts_size = insts.stat().st_size
    if not insts_size or insts_size % 4:
        raise RuntimeError(f"Invalid instruction file: {insts}")
    with tempfile.TemporaryDirectory(dir=stage) as extract:
        partition_json = pathlib.Path(extract) / "partition.json"
        subprocess.run([
            "xclbinutil", "--input", str(xclbin), "--dump-section", f"AIE_PARTITION:JSON:{partition_json.name}",
        ], cwd=extract, check=True, stdout=subprocess.DEVNULL)
        partition = json.loads(partition_json.read_text())["aie_partition"]
        if len(partition["PDIs"]) != 1:
            raise RuntimeError("Expected a single PDI for the GEMM partition")
        pdi = stage / f"{stem}.pdi"
        (pathlib.Path(extract) / partition["PDIs"][0]["file_name"]).replace(pdi)
    if not pdi.stat().st_size:
        raise RuntimeError(f"Empty PDI: {pdi}")
    print(f"[IRON] Built {stem} ({xclbin.stat().st_size} byte xclbin, {insts_size} byte instructions)", flush=True)
    files = [mlir, xclbin, insts, pdi]
    if audit:
        addresses = stage / "input_with_addresses.mlir"
        addresses.write_bytes((compile_dir / addresses.name).read_bytes())
        elfs = sorted(compile_dir.glob("elfs_main_core_*/*.elf"))
        if len(elfs) != 32:
            raise RuntimeError(f"Expected 32 worker ELFs, found {len(elfs)}")
        elf_sizes = stage / "elf-size.log"
        disassembly = stage / "elf-disassembly.log"
        with elf_sizes.open("w") as log:
            subprocess.run(["llvm-size", *elfs], stdout=log, check=True)
        with disassembly.open("w") as log:
            subprocess.run(["llvm-objdump", "-dr", elfs[0]], stdout=log, check=True)
        files.extend([addresses, elf_sizes, disassembly])
    entry = {
        "columns": int(partition["partition"]["column_width"]), "mlir": mlir.name,
        "xclbin": xclbin.name, "insts": insts.name, "pdi": pdi.name,
    }
    if timing_words:
        entry["timing_words"] = timing_words
    if profile_phases:
        entry["cycle_fields"] = [
            "core", "weight_metadata", "weight_unpack", "activation_pack",
            "mmul", "epilogue", "input_fifo", "output_acquire", "output_clear", "output_finalize",
        ]
    if array_columns:
        entry.update(m=m_dim, array_columns=array_columns)
    if token_tiles == 2:
        entry["pair_tokens"] = True
    elif token_tiles >= 4:
        entry["token_tiles"] = token_tiles
    if activation_slices > 1:
        entry["activation_slices"] = activation_slices
    if split_broadcast > 1:
        entry["split_broadcast"] = split_broadcast
    if weight_mode != "q4":
        entry["weight_mode"] = weight_mode
        if weight_mode == "q2":
            entry["weight_tile_bytes"] = q2_tile_bytes
        elif weight_mode == "q4v3":
            entry["weight_tile_bytes"] = 2304
        elif weight_mode == "mxfp4":
            entry["weight_tile_bytes"] = 2176
    if rms_insts:
        files.append(rms_insts)
        entry["rmsnorm"] = {"width": rms_width, "insts": rms_insts.name}
    if swiglu_width:
        swiglu_insts = next(stage.glob(f"{stem}.*swiglu.insts.bin"))
        files.append(swiglu_insts)
        entry["swiglu"] = {"width": swiglu_width, "hidden": swiglu_hidden, "insts": swiglu_insts.name}
    return files, entry


def build_catalog(out_dir: pathlib.Path, abi_include: pathlib.Path, legacy_fixed: bool = False,
                  include_rms: bool = False, include_swiglu: bool = False, single_tile: bool = False,
                  array_columns: int = 0, profile_phases: bool = False, epilogue: str = "compensated",
                  compute_mode: str = "int8", token_tiles: int = 1, weight_mode: str = "q4",
                  activation_slices: int = 1, split_broadcast: int = 1):
    layout = read_layout_constants(abi_include)
    kernel_cc = pathlib.Path(__file__).resolve().parent / "q4_xdna2_gemm_kernel.cc"
    clang = find_peano_clang()
    peano_root = pathlib.Path(clang).resolve().parent.parent
    aie_include = pathlib.Path(next(iter(aie.__path__))).resolve().parents[1] / "include"
    with tempfile.TemporaryDirectory(prefix=".build-", dir=out_dir) as work:
        stage = pathlib.Path(work)
        verify_so = stage / "libq4_xdna2_verify.so"
        compile_host_verify_so(kernel_cc, abi_include, verify_so)
        verify_kernel_accuracy(verify_so, layout)

        kernel_obj = stage / "q4_xdna2_gemm_kernel.o"
        compile_flags = [
            clang, "-O2", "-std=c++20", "--target=aie2p-none-unknown-elf",
            "-D__AIE_API_AIE_ADF_HPP__", "-fstack-size-section", f"-I{abi_include}", f"-I{aie_include}",
        ]
        timing_words = 32 if profile_phases else (16 if single_tile else 0)
        if timing_words:
            compile_flags.append(f"-DQ4_XDNA2_PROFILE_WORDS={timing_words}")
        if profile_phases:
            compile_flags.append("-DQ4_XDNA2_PROFILE_PHASES")
        if epilogue == "bf16-acc32":
            compile_flags.append("-DQ4_XDNA2_BF16_ACC32")
        if compute_mode != "int8":
            compile_flags.append(f"-DQ4_XDNA2_COMPUTE_{compute_mode.upper()}")
        if token_tiles > 1:
            compile_flags.append("-DQ4_XDNA2_PAIR_TOKENS")
        if token_tiles >= 4:
            compile_flags.append("-DQ4_XDNA2_QUAD_TOKENS")
        if activation_slices == 4:
            compile_flags.append("-DQ4_XDNA2_ROW_SLICED_ACTIVATIONS")
        mode_define = {
            "unified": "XDNA2_UNIFIED_WEIGHTS",
            "q2": "Q2_XDNA2_NATIVE_WEIGHTS",
            "bfp16": "BFP16_XDNA2_NATIVE_WEIGHTS",
            "q4v3": "Q4V3_XDNA2_NATIVE_WEIGHTS",
            "mxfp4": "MXFP4_XDNA2_NATIVE_WEIGHTS",
        }.get(weight_mode)
        if mode_define:
            compile_flags.append(f"-D{mode_define}")
        subprocess.run([*compile_flags, "-c", str(kernel_cc), "-o", str(kernel_obj)], check=True)
        print(f"[Peano] Compiled AIE2P kernel object: {kernel_obj.name}", flush=True)

        catalog = {"abi_version": layout["Q4_XDNA2_TILE_VERSION"], "tile_bytes": layout["Q4_XDNA2_TILE_BYTES"],
                   "activation_tile_bytes": layout["Q4_XDNA2_ACTIVATION_TILE_BYTES"],
                   "activation_tile_version": layout["Q4_XDNA2_ACTIVATION_TILE_VERSION"],
                   "epilogue": epilogue, "entries": {}}
        if compute_mode != "int8":
            from fp_activations import FP_TILE_BYTE_KEYS
            if activation_slices == 4:
                n_align = 256 if split_broadcast == 2 else 512
                catalog.update(
                    compute_mode=compute_mode,
                    activation_tile_bytes=layout["Q4_XDNA2_ACTIVATION_ROW16_BFP16_BYTES"],
                    activation_tile_version=layout["Q4_XDNA2_ACTIVATION_FP_ROW_SLICE_VERSION"],
                    activation_slices=activation_slices,
                    shape_policy="parametric",
                    shape_bounds={
                        "k_align": 256 if weight_mode in ("q4v3", "mxfp4", "q2") else 64,
                        "n_align": n_align,
                        "k_min": 256 if weight_mode in ("q4v3", "mxfp4", "q2") else 64,
                        "n_min": 512,
                        "max_k": 32768,
                        "max_n": 131072,
                        "max_weight_bytes": 1073741824,
                        "max_dma_ops": 1024,
                    },
                )
                if split_broadcast > 1:
                    catalog["split_broadcast"] = split_broadcast
            else:
                catalog.update(compute_mode=compute_mode, activation_tile_bytes=layout[FP_TILE_BYTE_KEYS[compute_mode]],
                               activation_tile_version=layout["Q4_XDNA2_ACTIVATION_FP_VERSION"])
        artifacts = [kernel_obj]
        shapes = [(k_dim, TILE_N) for k_dim in CATALOG_K_DIMS] + PREFILL_SHAPES
        if single_tile or token_tiles > 1:
            assembly = stage / "q4_xdna2_gemm_kernel.s"
            subprocess.run([*compile_flags, "-S", str(kernel_cc), "-o", str(assembly)], check=True)
            artifacts.append(assembly)
        if single_tile:
            shapes = [(2048, TILE_N)]
        if array_columns and legacy_fixed:
            shapes = [(2048, 2048)]
        elif array_columns:
            n_mod = (array_columns // split_broadcast) * TILE_N
            shapes = [(k, n) for k, n in ARRAY_SHAPES if n % n_mod == 0 and n >= 512]
            if token_tiles >= 4:
                shapes.extend([(6656, 19968), (19968, 6656)])
                if array_columns == 4 or split_broadcast == 2:
                    shapes.extend([(2048, 768), (768, 2048)])
                if split_broadcast == 2:
                    shapes.extend([
                        (2304, 2304), (1152, 2304), (2304, 3072), (3072, 2304), (4096, 2304),
                    ])
            k_align = 256 if weight_mode in ("q4v3", "mxfp4", "q2") else TILE_K
            shapes = [(k, n) for k, n in shapes if k % k_align == 0]
        rms_obj = None
        if include_rms:
            rms_obj = stage / "q4_xdna2_rmsnorm.o"
            rms_src = kernel_cc.with_name("q4_xdna2_rmsnorm.cc")
            subprocess.run([*compile_flags, "-c", str(rms_src), "-o", str(rms_obj)], check=True)
            artifacts.append(rms_obj)
        if not legacy_fixed:
            reference_k, reference_n = (2048, 2048) if array_columns else (1536, 256)
            files, entry = compile_artifact(
                stage, "q4_xdna2_gemm_runtime", reference_k, reference_n, catalog["activation_tile_bytes"], kernel_obj,
                peano_root, layout["Q4_XDNA2_GEMM_CONTROL_BYTES"],
                rms_obj, layout["Q4_XDNA2_RMS_WIDTH"] if rms_obj else 0,
                layout["Q4_XDNA2_ACTIVATION_ROW_BYTES"] if rms_obj else 0,
                layout["Q4_XDNA2_SWIGLU_WIDTH"] if include_swiglu else 0,
                layout["Q4_XDNA2_SWIGLU_HIDDEN"] if include_swiglu else 0,
                m_dim=token_tiles * TILE_M,
                array_columns=array_columns, token_tiles=token_tiles, weight_mode=weight_mode,
                q2_tile_bytes=layout.get("Q2_XDNA2_TILE_BYTES"),
                activation_slices=activation_slices,
                split_broadcast=split_broadcast,
            )
            entry.update(version=layout["Q4_XDNA2_GEMM_RUNTIME_VERSION"], k=reference_k, n=reference_n)
            if rms_obj:
                entry["rmsnorm"]["version"] = layout["Q4_XDNA2_RMS_VERSION"]
                shapes += [(2048, 256), (2048, 2048)]
            if include_swiglu:
                entry["swiglu"]["version"] = layout["Q4_XDNA2_SWIGLU_VERSION"]
                shapes += [(layout["Q4_XDNA2_SWIGLU_WIDTH"], layout["Q4_XDNA2_SWIGLU_HIDDEN"]),
                           (layout["Q4_XDNA2_SWIGLU_HIDDEN"], layout["Q4_XDNA2_SWIGLU_WIDTH"])]
            catalog["runtime_gemm"] = entry
            artifacts.extend(files)
        for k_dim, n_dim in shapes:
            key = str(k_dim) if n_dim == TILE_N else f"{k_dim}x{n_dim}"
            entry = {"k": k_dim, "n": n_dim}
            if legacy_fixed:
                stem = f"q4_xdna2_gemm_K{key.replace('x', '_N')}"
                files, fixed = compile_artifact(
                    stage, stem, k_dim, n_dim, catalog["activation_tile_bytes"], kernel_obj, peano_root,
                    timing_words=timing_words,
                    m_dim=512 if array_columns else TILE_M, array_columns=array_columns,
                    profile_phases=profile_phases, compute_mode=compute_mode, token_tiles=token_tiles,
                )
                artifacts.extend(files)
                entry.update(fixed)
            catalog["entries"][key] = entry
        # Standalone probes use a different binding layout than the plug-in.
        manifest = stage / ("benchmark.json" if single_tile or (array_columns and legacy_fixed) else "catalog.json")
        manifest.write_text(json.dumps(catalog, indent=2) + "\n")
        for artifact in artifacts:
            artifact.replace(out_dir / artifact.name)
        manifest.replace(out_dir / manifest.name)
        print(f"[Catalog] Wrote {out_dir / manifest.name} ({len(shapes)} shapes)")


def main():
    parser = argparse.ArgumentParser(description="Build AIE2P Q4_XDNA2 kernel catalog")
    parser.add_argument("--out-dir", required=True, type=pathlib.Path)
    parser.add_argument("--abi-include", required=True, type=pathlib.Path)
    parser.add_argument("--legacy-fixed", action="store_true", help="Build static per-shape artifacts")
    probes = parser.add_mutually_exclusive_group()
    probes.add_argument("--single-tile", action="store_true", help="Build only the fixed 64x2048x64 G5A probe")
    parser.add_argument("--profile-phases", action="store_true", help="Record per-phase tile cycles for --single-tile")
    parser.add_argument("--epilogue", choices=["compensated", "bf16-acc32"], default="compensated")
    parser.add_argument("--compute-mode", choices=["int8", "bfp16", "bf16"], default="bfp16",
                        help="Select the matrix operand format (default: bfp16)")
    probes.add_argument("--array-columns", type=int, choices=[4, 8], default=0, help="Build the standalone 512x2048x2048 array")
    probes.add_argument("--runtime-array", type=int, choices=[4, 8], default=0, help="Build a runtime-shaped array catalog")
    reuse = parser.add_mutually_exclusive_group()
    reuse.add_argument("--pair-tokens", action="store_true", help="Reuse weights across two BFP16 token tiles")
    reuse.add_argument("--quad-tokens", action="store_true", help="Reuse weights across four BFP16 token tiles")
    reuse.add_argument("--token-tiles", type=int, choices=[4, 6, 8], default=0,
                       help="Reuse weights across 4, 6, or 8 BFP16 token tiles")
    parser.add_argument("--activation-slices", type=int, choices=[1, 4], default=1,
                        help="Number of ShimDMA activation channels (4 for WP-19 row-sliced ABI v4)")
    parser.add_argument("--split-broadcast", type=int, choices=[1, 2], default=1,
                        help="Number of independent broadcast halves (2 for WP-25 Dual-4x4)")
    parser.add_argument("--rmsnorm", action="store_true", help="Include the fused RMSNorm input path")
    parser.add_argument("--swiglu", action="store_true", help="Include the MemTile SwiGLU path and RMSNorm")
    parser.add_argument("--unified-weights", action="store_true", help="Build the experimental Q4/BFP16 runtime catalog")
    parser.add_argument("--weight-mode", choices=["q4", "q4v3", "mxfp4", "q2", "bfp16"], default="q4",
                        help="Build a specialized Q4, Q4v3, MXFP4, Q2, or BFP16 weight catalog")
    args = parser.parse_args()
    fixed = args.legacy_fixed or args.single_tile or bool(args.array_columns)
    if (fixed or args.runtime_array) and (args.rmsnorm or args.swiglu):
        parser.error("Fusion requires the single-worker runtime catalog")
    if args.legacy_fixed and args.runtime_array:
        parser.error("--runtime-array and --legacy-fixed cannot be combined")
    if args.profile_phases and not args.single_tile:
        parser.error("--profile-phases requires --single-tile")
    if args.compute_mode != "int8" and (args.profile_phases or args.epilogue != "compensated"
                                       or args.rmsnorm or args.swiglu
                                       or (args.legacy_fixed and not (args.single_tile or args.array_columns))):
        parser.error("Use --compute-mode int8 for legacy fixed shapes, fusion, or INT8 epilogue and phase options")
    array_columns = args.array_columns or args.runtime_array
    if not array_columns and not args.single_tile and args.compute_mode != "int8":
        array_columns = 8
    if args.token_tiles:
        token_tiles = args.token_tiles
    elif args.pair_tokens:
        token_tiles = 2
    elif args.quad_tokens or (array_columns == 8 and args.compute_mode == "bfp16"):
        token_tiles = 4
    else:
        token_tiles = 1
    if token_tiles > 1 and (not array_columns or args.compute_mode != "bfp16"):
        parser.error("--pair-tokens, --quad-tokens, and --token-tiles require a BFP16 array")
    if args.activation_slices == 4 and (fixed or array_columns != 8 or args.compute_mode != "bfp16" or token_tiles < 4):
        parser.error("--activation-slices 4 requires the runtime 4x8 multi-strip BFP16 array")
    if args.split_broadcast == 2 and (args.activation_slices != 4 or array_columns != 8 or token_tiles < 4):
        parser.error("--split-broadcast 2 requires --activation-slices 4 on the 8-column multi-strip BFP16 array")
    if args.unified_weights and args.weight_mode != "q4":
        parser.error("--unified-weights cannot be combined with a specialized weight mode")
    weight_mode = "unified" if args.unified_weights else args.weight_mode
    if weight_mode != "q4" and (fixed or array_columns != 8 or token_tiles < 4):
        parser.error("Specialized weight modes require the runtime 4x8 multi-strip BFP16 array")

    out_dir = args.out_dir.resolve()
    if args.activation_slices == 4:
        suffix = f"-m{token_tiles * TILE_M}" if token_tiles != 4 else ""
        topo = "dual4x4" if args.split_broadcast == 2 else "4x8"
        out_dir = out_dir / f"{weight_mode}-{topo}-v4{suffix}"
    elif weight_mode != "q4":
        out_dir = out_dir / f"{weight_mode}-4x8"
    out_dir.mkdir(parents=True, exist_ok=True)
    build_catalog(out_dir, args.abi_include.resolve(), fixed, args.rmsnorm or args.swiglu, args.swiglu,
                  args.single_tile, array_columns, args.profile_phases,
                  args.epilogue, args.compute_mode, token_tiles, weight_mode, args.activation_slices,
                  args.split_broadcast)


if __name__ == "__main__":
    main()
