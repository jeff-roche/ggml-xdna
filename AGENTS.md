# Coding Agent Instructions (`ggml-xdna`)

You are implementing a Linux hybrid LLM inference backend (**XDNA 2 NPU prefill + RDNA 3.5 iGPU decode**) for `llama.cpp` using a **single-copy `Q4_XDNA2` weight layout** in shared `dma-buf` memory.

## Non-Negotiable Architectural Invariants

1. **Single-Copy Weights (Zero Duplication):** Never keep both GGUF and repacked weights resident in RAM. Stream-repack directly into shared `dma-buf` slabs and immediately `madvise(..., MADV_DONTNEED)` the source GGUF mmap pages.
2. **Single Source of Truth for Binary Layouts:** All structs shared across Rust, C++ (`ggml-vulkan`), and AIE2P host code MUST be defined in `crates/q4-xdna2-abi/src/lib.rs` (`#[repr(C)]`) and exported via `cbindgen` to `crates/q4-xdna2-abi/include/q4_xdna2_layout.h`. Never hand-edit the generated header.
3. **18 GiB `amdxdna` BO Mapping Ceiling:** Simultaneously mapped `amdxdna` BOs MUST NOT exceed `max_bo_bytes` (default `18 GiB`) to avoid known ~26 GiB silent NaN buffer corruption. Models larger than 18 GiB use a sliding window of `PRIME_FD_TO_HANDLE` / `GEM_CLOSE` over Vulkan-owned `dma-buf` slabs.
4. **NaN Watchdog:** Every NPU prefill output tensor MUST be checked (or sampled/verified per config) for NaN/Inf; if triggered, log a warning and fall back cleanly to `ggml-vulkan`.
5. **Minimal `llama.cpp` Diff:** Keep all upstream `llama.cpp` modifications strictly confined to `ggml/src/ggml-vulkan/` and export clean patches to `patches/llama.cpp/`. Do not modify core `llama.cpp` scheduler or model files unless explicitly authorized.
6. **Zero Cross-Backend Tensor Copies:** Both `ggml-vulkan` and `ggml-xdna` must recognize the shared `Vulkan_XDNA_Shared` buffer type so `ggml_backend_sched` never inserts hidden copy nodes between prefill and decode.

## Build & Verification Commands

* **Preferred command runner (`just`):**
  * `just build-rust` / `just test-rust` — Build & test Rust crates (auto-regenerates `q4_xdna2_layout.h`).
  * `just build-llama` / `just install-plugin` — Build patched `llama.cpp` and copy `libggml-xdna.so`.
  * `just build-kernels` — Compile `kernels/aie2p/` inside the isolated IRON container into `~/.cache/ggml-xdna/kernels/`.
  * `just bench-interop` — Run WP-01 Vulkan `dma-buf` <-> `amdxdna` interop harness.
  * `just test-ops` — Run `test-backend-ops -o MUL_MAT`.
  * `just bench` — Run `llama-bench` against the local test GGUF model.
  * `just export-patches` — Regenerate `patches/llama.cpp/*.patch` after editing `third_party/llama.cpp`.
* **Never commit binary artifacts:** `.xclbin`, `insts.bin`, `.q4x`, and `.gguf` files are gitignored and must stay in `~/.cache/ggml-xdna/`. Only commit kernel source files under `kernels/aie2p/`.

## Work Package Execution Order

Read `docs/SPEC.md` first, then execute work packages strictly in order (`WP-01` -> `WP-02` -> `WP-03` -> `WP-04`). Do not advance to the next work package until all exit criteria of the current one pass.
