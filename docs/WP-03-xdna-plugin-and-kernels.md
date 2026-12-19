# WP-03: IRON/MLIR-AIE `Q4_XDNA2` GEMM Kernels & `libggml-xdna.so` Hybrid Plugin

## Goal
Compile AIE2P tiled GEMM kernels reading `Q4Xdna2Tile` weights directly and ship `libggml-xdna.so` as a dynamic `llama.cpp` backend plugin that accelerates prompt prefill on the NPU and hands off zero-copy to `ggml-vulkan` for decode.

## Deliverables

1. **`kernels/aie2p/` (IRON / MLIR-AIE)**
   * Parameterized AIE2P GEMM kernel (`A[M, K]` dynamically quantized `INT8` per-token activations x `B[N, K]` `Q4Xdna2Tile` weights -> `C[M, N]` `FP16`/`BF16`).
   * Implements affine epilogue: `dot(A_i8, W_u4) * scale + sum(A_i8) * min` in AIE2P vector unit.
   * `build_catalog.py` compiling a fixed catalog of `.xclbin` + `insts.bin` binaries for common `K` dimensions (`2048, 3072, 4096, 5120, 8192, 14336`) via `just build-kernels` into `~/.cache/ggml-xdna/kernels/`.
   * Standalone Python/Rust kernel accuracy test comparing AIE2P GEMM output against FP32 reference (`cosine_sim >= 0.999`).
2. **`crates/ggml-xdna/` (`cdylib` -> `libggml-xdna.so`)**
   * `bindgen` bindings over `third_party/llama.cpp/ggml/src/ggml-backend-impl.h` and `ggml-backend.h`.
   * Exports `ggml_backend_init()` (`ggml_backend_reg_t`) compatible with `GGML_BACKEND_DL=ON`.
   * Resolves `ggml_vk_export_dmabuf` via `dlsym(RTLD_DEFAULT, ...)`.
   * Implements `supports_op()` routing policy (Section 5 of `SPEC.md`).
   * Implements `graph_compute()` for `GGML_OP_MUL_MAT`:
     * Pads `M` (`n_tokens`) to multiple of `TILE_M` (64).
     * Dynamically quantizes input activations to `INT8` + per-32-element row sums.
     * Acquires weight BO handle from `BoWindowManager` (triggering async prefetch for layer `L+1` / LRU eviction if > 18 GiB).
     * Waits on Vulkan `drm_syncobj`, submits AIE2P command, waits for completion, signals `drm_syncobj`.
     * Runs NaN/Inf watchdog on output tensor; falls back to `ggml-vulkan` on anomaly.

## Exit Criteria
- [ ] `llama-cli --list-devices` discovers both `XDNA2` (via `libggml-xdna.so`) and `Vulkan0` without modifying `llama-cli`.
- [ ] `just bench` runs hybrid prefill (NPU) + decode (Vulkan) on `gemma-4-E2B-it-Q4_K_M.gguf` and `Qwen3.8-27B-UD-Q4_K_M.gguf` with zero `ggml_backend_sched` cross-backend copies (verified with `GGML_SCHED_DEBUG=2`).
- [ ] Prefill logits cosine similarity >= `0.999` vs. CPU reference on a 1k-token prompt.
- [ ] Prefill -> decode handoff latency < `5 ms`; `tg128` within `2%` of WP-02 Vulkan-only baseline.
- [ ] `Qwen3.8-27B-UD-Q4_K_M.gguf` runs at 64k context on 48 GB RAM without OOM or NaN corruption.
