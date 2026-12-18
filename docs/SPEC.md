# `ggml-xdna` Technical Specification (Path 1: Rust `cdylib` + Single-Copy `ggml-vulkan`)

## 1. Objective & Scope

Build a dynamically loadable `llama.cpp` backend (`libggml-xdna.so`) in Rust that pairs **AMD XDNA 2 (AIE2P) NPU prefill** with **RDNA 3.5 Vulkan iGPU decode** over unified LPDDR5X memory on Linux.

* **Target Hardware:** AMD Ryzen AI 300-series (Strix Point, Krackan Point) and Ryzen AI Max (Strix Halo, 48 GB+ unified RAM).
* **Primary Constraint:** On a 48 GB Strix Halo running a 32B Q4 model (~19 GB), duplicating weights leaves almost no room for long contexts. Both NPU and iGPU MUST read from a single shared weight format (`Q4_XDNA2`) and a single shared `F16` KV cache via Linux `dma-buf`.
* **Execution Split:**
  * **Prefill (`n_tokens >= min_prefill_tokens`, default 32):** Heavy `GGML_OP_MUL_MAT` projections (and WP4 fused blocks) run on the XDNA 2 NPU.
  * **Decode (`n_tokens == 1`) & Small Batches (`1 < n_tokens < 32`):** Execute on `ggml-vulkan` reading the exact same `Q4_XDNA2` slabs.

---

## 2. Workspace & Module Boundaries

```text
ggml-xdna/
├── Cargo.toml
├── justfile
├── AGENTS.md
├── SETUP.md
├── crates/
│   ├── q4-xdna2-abi/      # no_std #[repr(C)] structs + cbindgen -> q4_xdna2_layout.h
│   ├── xdna-driver/       # Direct /dev/accel/accel0 ioctls, PRIME import, 18 GiB LRU BO window
│   ├── xdna-repack/       # Streaming GGUF (Q4_0 / Q4_K) -> Q4_XDNA2 repacker + .q4x cache
│   └── ggml-xdna/         # cdylib -> libggml-xdna.so (ggml_backend_reg_t C ABI)
├── kernels/
│   └── aie2p/             # IRON / MLIR-AIE Q4_XDNA2 GEMM sources + Containerfile
├── patches/
│   └── llama.cpp/         # Minimal git patch series for ggml-vulkan + GLSL shaders
└── tools/
    └── interop-bench/     # Standalone Vulkan dma-buf <-> amdxdna benchmark & verifier
```

---

## 3. Canonical `Q4_XDNA2` Binary Format

* **Super-Tile Geometry:** `TILE_N = 64`, `TILE_K = 64` (tile-major storage: `tile_idx = tn * (K / 64) + tk`).
* **Inner Micro-Block Layout:** 64 inner `8x8` AIE2P micro-blocks per super-tile (32 bytes each = 2,048 bytes). Unsigned 4-bit weights packed 2 nibbles/byte (low nibble = even element, high nibble = odd element).
* **Quantization Scheme:** Affine group quantization, `GROUP_SIZE = 32` (`128` groups per `64x64` tile), stored Structure-of-Arrays (SoA) after the weight nibbles:
  * `scales: [u16; 128]` (IEEE-754 `f16` bits)
  * `mins: [u16; 128]` (IEEE-754 `f16` bits)
  * Dequantization formula: `w = (q as f32) * f16(scale) + f16(min)`
* **Total Tile Size:** `2048 + 256 + 256 = 2560 bytes` (exact multiple of 256 bytes; `5.0 bits/weight`).
* **Lossless GGUF Mapping:**
  * `Q4_K`: `Q4_K` uses 32-element sub-blocks with `(scale, min)` -> maps 1:1 into `G = 32` affine groups with zero requantization loss.
  * `Q4_0`: 32-element symmetric blocks (`q_signed = q_u4 - 8`) -> maps losslessly via `scale = d`, `min = -8.0 * d`.
* **Padding Rule:** If `N` or `K` is not a multiple of 64, pad trailing rows/cols with zeros (`q = 0, scale = 0, min = 0`).

---

## 4. Zero-Copy `dma-buf` Memory & Sync Architecture

### 4.1 Ownership Model
* **`ggml-vulkan` owns physical memory** via a new `Vulkan_XDNA_Shared` buffer type backed by 1–2 GiB `VkDeviceMemory` slabs allocated with `VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT` (`HOST_VISIBLE | HOST_COHERENT` or explicit flush).
* **`libggml-xdna.so` imports slabs on demand** via `dlsym(RTLD_DEFAULT, "ggml_vk_export_dmabuf")`.

### 4.2 C ABI Between `ggml-vulkan` and `libggml-xdna.so`
```c
#define XDNA_VK_ABI_MAGIC   0x58444E41u // "XDNA"
#define XDNA_VK_ABI_VERSION 1u

typedef struct {
    uint32_t magic;
    uint32_t version;
    int32_t  dmabuf_fd;       // dup'd or borrowed fd from vkGetMemoryFdKHR
    uint64_t byte_offset;     // tensor offset inside slab
    uint64_t byte_size;       // tensor byte size
    uint32_t syncobj_handle;  // drm_syncobj for timeline handoff
    uint32_t flags;           // bit 0: is_q4_xdna2_repacked
} xdna_vk_slab_export_t;

// Exported by patched ggml-vulkan
bool ggml_vk_export_dmabuf(const void* ggml_buffer, xdna_vk_slab_export_t* out);
```

### 4.3 Sliding-Window BO Manager (`xdna-driver`)
* Tracks active `DRM_IOCTL_PRIME_FD_TO_HANDLE` imports in an LRU map keyed by `(dmabuf_inode, slab_id)`.
* Hard cap: `max_bo_bytes = 18 * 1024^3` (configurable via `GGML_XDNA_MAX_BO_GB`).
* When a layer slab is needed and `mapped_bytes + slab_bytes > max_bo_bytes`, evict least-recently-used slabs via `DRM_IOCTL_GEM_CLOSE` before importing. Zero bytes of RAM are copied.

### 4.4 Shared KV Cache Layout
* Allocated in `Vulkan_XDNA_Shared` using `llama.cpp`'s native contiguous `F16` layout (`[n_embd_k_gqa, n_ctx]` per layer).
* NPU prefill writes K/V projections directly into this layout and signals the `drm_syncobj` timeline point before Vulkan decode begins.

---

## 5. Scheduler Routing Policy (`libggml-xdna.so`)

`libggml-xdna.so` registers ahead of `ggml-vulkan` in `ggml_backend_sched`. Its `supports_op(dev, op)` returns `true` ONLY when ALL hold:
1. `op->op == GGML_OP_MUL_MAT` (WP3) or fused subgraph root (WP4).
2. `op->src[1]->ne[1] >= min_prefill_tokens` (default `32`, env `GGML_XDNA_MIN_TOKENS`).
3. `M * N * K >= min_mac_threshold` (default `32768`).
4. `op->src[0]` resides in `Vulkan_XDNA_Shared` with `Q4_XDNA2` flag set.
5. `op->src[0]` is NOT `token_embd.weight` or `output.weight` (LM head stays on Vulkan).

---

## 6. Verification & Performance Targets

| Metric | Target |
| :--- | :--- |
| **Repack / Shader Numerical Accuracy** | Max abs diff vs. `ggml-cpu` FP32 reference <= `1e-3`; WikiText-2 PPL delta <= `0.05` |
| **NPU Prefill Accuracy** | Cosine similarity >= `0.999` vs. FP32 ref on 1k-token prompt; PPL delta <= `0.15` |
| **Memory Footprint (32B Q4 on 48 GB)** | Peak RSS <= `1.05x` model file size + KV cache (~19.5 GB weights) |
| **Decode Throughput (`tg128`)** | Within `3%` of stock `ggml-vulkan` on `Q4_K_M` |
| **Prefill -> Decode Handoff Latency** | `< 5 ms` between final NPU op and first Vulkan decode token |
