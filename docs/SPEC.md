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
  * `scales: [u16; 128]` at byte 2048: two IEEE-754 binary16 factors per row.
  * `mins: [u16; 128]` at byte 2304: two coefficient words per row. Zero denotes Q4_0; a Q4_K row has bit 15 set in the first word. Each Q4_K word stores its group's six-bit scale multiplier in bits 0–5 and minimum multiplier in bits 6–11.
  * Compute the effective scale and minimum in FP32 from the stored factors.
* **Total Tile Size:** `2048 + 256 + 256 = 2560 bytes` (exact multiple of 256 bytes; `5.0 bits/weight`).
* **Lossless GGUF Mapping:**
  * `Q4_K`: Each tile row stores the original shared binary16 `d` and `dmin` and its two groups' six-bit multipliers `sc` and `m`. The dequantization formula is `q * (d * sc) - dmin * m`; neither product is rounded to binary16.
  * `Q4_0`: Each tile row stores the original binary16 `d` for each group. The dequantization formula is `(q - 8) * d`.
* **Padding Rule:** If `N` or `K` is not a multiple of 64, pad trailing rows/cols with zeros (`q = 0, scale = 0, min = 0`).

* **Compact `Q4_XDNA2` v3 (`Q4Xdna2SuperBlock`, `4.500 bits/weight`):** For `Q4_K` tensors (`q4v3-4x8-v4-m512`), four consecutive `64×64` K-tiles are stored as one `9,216 B` 256-byte-aligned `64×256` super-block (`0%` byte overhead vs. GGUF `Q4_K`, `K` aligned to 256). Each super-block packs `8,192 B` of weight nibbles followed by a `1,024 B` shared scale/min header (`d`, `dmin`, and 6-bit `sc`/`m` multipliers across 8 groups of 32), preserving lossless FP32 dequantization while closing Vulkan decode bandwidth overhead. `Q4_0` models continue to use the `2,560 B` (`5.0 bpw`) `Q4_XDNA2` v2 layout via `q4-4x8-v4-m512`.

Native prefill defaults to four-channel row-sliced BFP16 activation ABI v4 (`ACT_ABI_V4`, `1,152 B` per 16-row slice) on the 4×8 array with `token_tiles = 8` (`M_group = 512`), so each weight pass serves a full `-ub 512` microbatch. Vulkan compute shaders (`pack_bfp16_xdna2.comp` and `check_finite_xdna2.comp`) pack F32/F16 activations directly into the shared `AMDXDNA_BO_SHARE` scratch buffer and run the NaN/Inf watchdog on the GPU (`GGML_XDNA_GPU_PACK=0` or `GGML_XDNA_GPU_WATCHDOG=0` falls back to CPU packing/watchdog). Matching-shape sibling projections (`ffn_gate`/`ffn_up`, `attn_k`/`attn_v`) pipeline at queue depth 2 (`GGML_XDNA_QUEUE_DEPTH`, default `2`). Older explicit M256 catalogs retain activation ABI v3 (`Bfp16`) and explicit INT8 catalogs retain ABI v2 (`Q8_1`).

In `auto` mode (`GGML_XDNA_KERNEL_DIR` unset or `auto`), the loader inspects the model's eligible dense tensor histogram (`[q4_k, q8_0, q2_k, other, q4_0]`, patch `0012`) and selects:
* `q4v3-4x8-v4-m512` (falling back to `q4-4x8-v4-m512`, then legacy `wp08-m256-runtime`) for `Q4_K` models,
* `q4-4x8-v4-m512` (falling back to legacy `wp08-m256-runtime`) for `Q4_0` models,
* `bfp16-4x8-v4-m512` (falling back to legacy `bfp16-4x8`) for dominant `Q8_0` models.

Reproduce the verified v0.9.0 catalogs with `bash scripts/build-v4-catalogs.sh <out_dir>`, or build individual catalogs with `just build-kernels --activation-slices 4 --token-tiles 8 --weight-mode <q4v3|q4|bfp16>`. An explicit `GGML_XDNA_KERNEL_DIR` path selects another catalog; setting it to an empty string disables native prefill.

The `v4-m512` catalogs declare `shape_policy: "parametric"` with `shape_bounds` (`k_align = 256` for `q4v3`/`q2`, `64` for `q4`/`bfp16`; `n_align = 512`). Legacy M256 catalogs use [parametric shape bounds](../crates/ggml-xdna/catalogs/wp08-m256-shapes.json). Set `GGML_XDNA_STRICT_ALLOWLIST=1` to admit only explicitly listed shapes.

`GGML_XDNA_MIN_WEIGHT_ELEMS` sets the minimum `K * N` for native weight placement (default `8388608`; `0` disables the cutoff). `GGML_XDNA_MIN_MODEL_ELEMS` sets the minimum total eligible dense weight elements for `auto` offload: default **`1_000_000_000` (1.0B)** when a `v4-m512` catalog and GPU pack are active, and `2_500_000_000` (2.5B) when only legacy M256 catalogs or `GGML_XDNA_GPU_PACK=0` are used (`GGML_XDNA_FORCE=1` disables the floor). `GGML_XDNA_MIN_TOKENS` still controls when shared weights can be dispatched to the NPU.

`GGML_XDNA_WATCHDOG=sampled` (default) checks a strided sample in every output row and 64-column tile, including the floating-point kernel's NaN sentinel lanes (via `check_finite_xdna2.comp` on GPU or CPU fallback). Set `full` to check every value or `off` to disable the numerical watchdog. `GGML_XDNA_PROFILE_PREFILL=1` reports packing, shared cache flushes, BO binding, scratch and instruction sync, DMA patching, watchdog, and trace time.

For `interop-bench --telemetry`, `GGML_XDNA_BENCH_UBATCH` overrides the microbatch size. The batch remains 512; the default microbatch is 128 with `--large` and 512 otherwise.

`xdna-ctl set-power-mode <default|performance|turbo>` (and `interop-bench --set-power-mode ...`) are manual, privileged device-wide controls. `performance` selects the kernel's `POWER_MODE_HIGH`. The inference plugin does not set a power mode.

---

## 4. Zero-Copy `dma-buf` Memory & Sync Architecture

### 4.1 Ownership Model
* **`ggml-vulkan` owns the slab lifetime** via `Vulkan_XDNA_Shared`. With a native catalog enabled, it imports XDNA shmem-backed `dma-buf` storage for catalog-eligible weights and shared graph buffers, and maps the original fd for CPU access. XDNA and Vulkan access the same bytes. Weights used only by Vulkan can use its regular device memory.
* Repacking flushes the shared weight tiles to memory before marking the tensor ready. The NPU runtime skips first-use weight flushing when the Vulkan registry reports this state.
* **`libggml-xdna.so` imports slabs on demand** through the Vulkan backend registry. The registry works with `RTLD_LOCAL` plugin loading.

### 4.2 C ABI Between `ggml-vulkan` and `libggml-xdna.so`
```c
#define XDNA_VK_ABI_MAGIC   0x58444E41u // "XDNA"
#define XDNA_VK_ABI_VERSION 2u

typedef struct {
    uint32_t magic;
    uint32_t version;
    int32_t  dmabuf_fd;       // dup'd or borrowed fd from vkGetMemoryFdKHR
    uint64_t byte_offset;     // tensor offset inside slab
    uint64_t byte_size;       // tensor byte size
    uint32_t syncobj_handle;  // drm_syncobj for timeline handoff
    uint32_t flags;           // bit 0: Q4_XDNA2; bit 1: XDNA shmem backing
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
* NPU prefill writes projection results directly into the Vulkan compute buffer. The NPU signals its `drm_syncobj` timeline point before Vulkan consumes those results and runs the existing KV-cache updates.

### 4.5 Experimental Weight Cache
* `GGML_XDNA_CACHE_WEIGHTS=0` is the default. `GGML_XDNA_CACHE_WEIGHTS=1` opts in to `.q4x` caching. Cold-load speed is no longer an acceptance gate: on the Qwen3.8-27B fixture, uncached repacking took about 270 ms, and loading `.q4x` added SSD reads after the GGUF's `MAP_POPULATE`.

---

## 5. Scheduler Routing Policy (`libggml-xdna.so`)

Vulkan keeps graph allocation and scheduling ownership and calls `libggml-xdna.so` through the backend registry for eligible nodes. This preserves the existing tensor allocations for downstream Vulkan ops and allows Vulkan to recompute a failed projection in place. Native GEMM eligibility requires:
1. `op->op == GGML_OP_MUL_MAT` with K and N accepted by the catalog's shape and placement policy, contiguous F32 output, and contiguous F32 activations (F16 is also supported by ABI v3). Kernels process full 64-token blocks; runtime projections can submit up to 32 blocks in one command, subject to activation scratch capacity.
2. `op->src[1]->ne[1] >= min_prefill_tokens` (default `32`, env `GGML_XDNA_MIN_TOKENS`).
3. `M * N * K >= min_mac_threshold` (default `32768`).
4. Weights, activations and output reside in XDNA-mappable `Vulkan_XDNA_Shared` buffers; the weight tensor has the `Q4_XDNA2` flag set.
5. `op->src[0]` is NOT `token_embd.weight` or `output.weight` (LM head stays on Vulkan).

---

## 6. Verification & Performance Targets

| Metric | Target |
| :--- | :--- |
| **Repack / Shader Numerical Accuracy** | Max abs diff vs. `ggml-cpu` FP32 reference <= `1e-3`; WikiText-2 PPL delta <= `0.05` |
| **NPU Prefill Accuracy** | Cosine similarity >= `0.999` on a 1k-token prompt; relative WikiText-2 PPL degradation `(hybrid_ppl - stock_ppl) / stock_ppl <= 0.01` vs. same-build stock Vulkan. Lower PPL always passes. |
| **Memory Footprint (32B Q4 on 48 GB)** | Peak RSS <= `1.05x` model file size + KV cache (~19.5 GB weights) |
| **Decode Throughput (`tg128`)** | Within `3%` of stock `ggml-vulkan` on `Q4_K_M`. The accepted v0.1 selective-placement baseline is `−2.450%` vs. tiled Vulkan. |
| **NPU -> Vulkan Backend Handoff** | `< 5 ms` from the final successful NPU timeline wait returning to the first dependent Vulkan submission (v0.1: `0.351 ms`). Remaining Vulkan prefill and decode execution are outside this interval. |
