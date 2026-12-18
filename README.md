# ggml-xdna

> Hybrid AMD XDNA 2 NPU prefill + Vulkan iGPU decode backend for `llama.cpp` on Linux, using single-copy `Q4_XDNA2` weights over zero-copy `dma-buf`.

`ggml-xdna` is a dynamically loadable `llama.cpp` backend (`libggml-xdna.so`) written in Rust. It pairs **AMD XDNA 2 (AIE2P) NPU prompt prefill** with **RDNA 3.5 Vulkan iGPU token decode** over unified LPDDR5X memory—without duplicating model weights in RAM.

---

## Why Single-Copy Hybrid?

On AMD Ryzen AI SoCs (Strix Point, Krackan Point, Strix Halo), LLM inference splits cleanly across the two accelerators:
* **Prefill** is compute-bound—well-suited to the XDNA 2 spatial matrix array.
* **Decode** is memory-bandwidth-bound—well-suited to the Radeon iGPU's wider memory path.

However, keeping separate weight copies for the NPU and iGPU quickly exhausts unified memory (e.g., duplicating a 32B Q4 model consumes ~38 GB on a 48 GB Strix Halo before allocating KV cache). `ggml-xdna` solves this by repacking standard GGUF (`Q4_0` / `Q4_K`) weights on load into a single shared **`Q4_XDNA2`** tiled layout backed by Linux `dma-buf` slabs:

* **1× RAM Footprint:** Both the NPU (via `amdxdna` `PRIME_FD_TO_HANDLE`) and the iGPU (via custom RDNA 3.5 Wave32 `ggml-vulkan` shaders) read the exact same physical pages.
* **Zero-Copy KV Cache Handoff:** Prefill writes K/V projections directly into `llama.cpp`'s native `F16` KV cache layout and synchronizes via `drm_syncobj`.
* **18 GiB NPU BO Sliding Window:** Stays safely below the ~26 GiB `amdxdna` simultaneous BO mapping ceiling by mapping/unmapping Vulkan-owned `dma-buf` slabs on demand with zero byte copies.
* **Drop-in `llama.cpp` Integration:** Built as a dynamic backend plugin (`-DGGML_BACKEND_DL=ON`) alongside a minimal, rebase-friendly `ggml-vulkan` patch series.

---

## Target Hardware & Requirements

* **Hardware:** AMD Ryzen AI 300-series (Strix Point / Krackan Point) or Ryzen AI Max (Strix Halo) with an **XDNA 2 (AIE2P)** NPU and RDNA 3.5 iGPU.
* **OS:** Linux kernel **6.14+** (6.17+ recommended) with `amdxdna` (`/dev/accel/accel0`) and `amdgpu` (`/dev/dri/renderD128`).
* **Toolchains:** Rust (`stable`), `cbindgen`, CMake/Ninja, Vulkan SDK/headers, `just`, and `podman` (or Docker) for isolated IRON/MLIR-AIE kernel builds.

See [`SETUP.md`](SETUP.md) for full hardware, kernel (`tdr_timeout_ms`, `memlock`), and toolchain setup instructions.

---

## Repository Layout

```text
ggml-xdna/
├── crates/
│   ├── q4-xdna2-abi/       # no_std #[repr(C)] layout + cbindgen -> q4_xdna2_layout.h
│   ├── xdna-driver/        # Direct /dev/accel/accel0 ioctls, PRIME import, 18 GiB LRU BO window
│   ├── xdna-repack/        # Streaming GGUF (Q4_0 / Q4_K) -> Q4_XDNA2 repacker + .q4x cache
│   └── ggml-xdna/          # cdylib -> libggml-xdna.so (ggml_backend_reg_t C ABI)
├── kernels/
│   └── aie2p/              # IRON / MLIR-AIE Q4_XDNA2 GEMM sources + Containerfile
├── patches/
│   └── llama.cpp/          # Minimal patch series for ggml-vulkan + Wave32 GLSL shaders
├── tools/
│   └── interop-bench/      # Standalone Vulkan dma-buf <-> amdxdna benchmark & verifier
├── third_party/
│   └── llama.cpp/          # Forked llama.cpp submodule (branch: xdna-hybrid-v1)
├── docs/                   # Master specification & phased work packages
├── AGENTS.md               # Coding agent invariants & workflow
├── SETUP.md                # Host & driver setup guide
└── justfile                # Build, test, kernel-compile, and benchmark recipes
```

---

## Quick Start

After completing [`SETUP.md`](SETUP.md):

```bash
# Build Rust workspace and regenerate q4_xdna2_layout.h
just build-rust
just test-rust

# Build patched llama.cpp (Vulkan + dynamic backends) and install libggml-xdna.so
just build-llama
just install-plugin

# (WP-03+) Build the isolated IRON/MLIR-AIE container and compile AIE2P kernels
just build-kernels-image
just build-kernels

# Verify backend ops and run llama-bench
just test-ops
just bench
```

---

## Documentation & Implementation Roadmap

* **[`docs/SPEC.md`](docs/SPEC.md)** — Master technical specification (`Q4_XDNA2` layout, `dma-buf` C ABI, scheduler policy, targets).
* **[`docs/WP-01-interop-harness.md`](docs/WP-01-interop-harness.md)** — `q4-xdna2-abi`, `xdna-driver` ioctl layer, and Vulkan ↔ `amdxdna` `dma-buf` benchmark harness.
* **[`docs/WP-02-repack-and-vulkan.md`](docs/WP-02-repack-and-vulkan.md)** — Streaming `Q4_0`/`Q4_K` → `Q4_XDNA2` repacker and RDNA 3.5 Wave32 `ggml-vulkan` decode shaders.
* **[`docs/WP-03-xdna-plugin-and-kernels.md`](docs/WP-03-xdna-plugin-and-kernels.md)** — IRON/MLIR-AIE `Q4_XDNA2` GEMM kernels and `libggml-xdna.so` hybrid prefill/decode plugin.
* **[`docs/WP-04-fusion-and-cache.md`](docs/WP-04-fusion-and-cache.md)** — Runtime DMA BD patching, `.q4x` pre-repacked disk cache, and prefill subgraph fusion.
* **[`AGENTS.md`](AGENTS.md)** — Architectural invariants and verification commands for coding agents.

---

## License

Dual-licensed under MIT or Apache-2.0, at your option.
