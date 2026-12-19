# WP-02: Single-Copy `Q4_XDNA2` Repacker & `ggml-vulkan` Decode Shaders

## Goal
Implement streaming GGUF (`Q4_0` / `Q4_K`) -> `Q4_XDNA2` repacking with zero RAM duplication and add custom RDNA 3.5 Wave32 Vulkan shaders so `ggml-vulkan` runs end-to-end inference directly from `Q4_XDNA2` weights.

## Deliverables

1. **`crates/xdna-repack/`**
   * Parallelized (Rayon) repacking routines:
     * `repack_q4_0_to_xdna2(src: &[u8], dst: &mut [Q4Xdna2Tile], n: usize, k: usize)`
     * `repack_q4_k_to_xdna2(src: &[u8], dst: &mut [Q4Xdna2Tile], n: usize, k: usize)`
   * `madvise(src_ptr, len, MADV_DONTNEED)` helper called immediately per tensor after repack.
   * Unit tests comparing `dequantize_q4_xdna2()` against reference `Q4_0` and `Q4_K` dequantization across non-aligned shapes (testing zero-padding) and standard transformer dimensions (`4096x4096`, `14336x4096`).
2. **`patches/llama.cpp/0001-vk-dmabuf-export.patch`**
   * Adds `Vulkan_XDNA_Shared` buffer type in `ggml/src/ggml-vulkan/ggml-vulkan.cpp` allocating `VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT` slabs (1–2 GiB).
   * Exports C symbol `ggml_vk_export_dmabuf(const void* ggml_buffer, xdna_vk_slab_export_t* out)`.
   * Hooks `set_tensor()` for `Vulkan_XDNA_Shared` to invoke the `xdna-repack` C callback (or static library) when loading `Q4_0` / `Q4_K` weight tensors (excluding `token_embd` and `output.weight`).
3. **`patches/llama.cpp/0002-vk-q4-xdna2-shaders.patch`**
   * `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q4_xdna2.comp`:
     * RDNA 3.5 Wave32 GEMV decode shader (`n_tokens == 1`).
     * Uses coalesced `uvec4` loads over `Q4Xdna2Tile::qweights`, `bitfieldExtract` nibble unpacking, shared-memory (`LDS`) activation caching, and `subgroupAdd()` reduction.
   * `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_q4_xdna2.comp`:
     * Small-batch (`1 < n_tokens < 32`) and NaN-watchdog fallback GEMM shader reading `Q4Xdna2Tile`.
   * Registers both shaders in `vulkan-shaders/CMakeLists.txt` and dispatches them in `ggml-vulkan.cpp` when `Q4_XDNA2` flag is set.

## Exit Criteria
- [ ] `cargo test -p xdna-repack` passes with max abs error <= `1e-5` on `Q4_0` and `Q4_K`.
- [ ] `just test-ops` passes for `Q4_XDNA2` tensors on Vulkan.
- [ ] End-to-end `just bench` on `gemma-4-E2B-it-Q4_K_M.gguf` and `Qwen3.8-27B-UD-Q4_K_M.gguf` (Vulkan-only over `Q4_XDNA2`):
  * Decode `tg128` is within `3%` of stock `ggml-vulkan`.
  * Peak RSS on `Qwen3.8-27B-UD-Q4_K_M.gguf` is <= `18 GiB` (confirming single-copy weights).
  * WikiText-2 perplexity delta vs. stock `ggml-vulkan` is <= `0.05`.
