# WP-23: Native `MXFP4_XDNA2` Zero-Overhead Layout, AIE2P LUT Kernel, & Vulkan Decode

## Context & Motivation

`GGML_TYPE_MXFP4` (`39`, OCP Microscaling FP4: 32 × 4-bit `E2M1` weights sharing one 8-bit power-of-two `E8M0` scale = `17 B / 32` weights = **`4.250 bpw`**) is already supported in our pinned `third_party/llama.cpp` (`5fd721e94`), and dense MXFP4 GGUFs are increasingly published for Blackwell-targeted and compact 4-bit local inference.

Today, `ggml-xdna` v0.9.0 routes `Q4_K` (`q4v3-4x8-v4-m512`, `4.500 bpw`), `Q4_0` (`q4-4x8-v4-m512`, `5.000 bpw`), and `Q8_0` (`bfp16-4x8-v4-m512`, `9.000 bpw`), while `GGML_TYPE_MXFP4` falls into the `other` histogram bucket and executes entirely on Vulkan.

Unlike `Q4_K` and `Q4_0`, `MXFP4` has an unusually strong structural match with AMD XDNA 2's native `bfp16ebs8` matrix engine:

* **Bit-exact `MXFP4 → bfp16ebs8` conversion (zero FP math):** In `llama.cpp`, `dequantize_row_mxfp4` computes `kvalues_mxfp4[q] * 2^(e - 128)`, where `kvalues_mxfp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}` (doubled `E2M1`). A native AIE2P `bfp16ebs8` block ([`Q4Xdna2Bfp16Block`](../crates/q4-xdna2-abi/src/lib.rs)) decodes `mantissa * 2^(exp_bfp16 - 133)` with signed `int8` mantissas. Scaling `kvalues_mxfp4[q]` by `8` (`±{0, 8, 16, 24, 32, 48, 64, 96} ⊂ [-128, 127]`) and setting `exp_bfp16 = e + 2` satisfies:
  $$(8 \cdot \text{kvalues\_mxfp4}[q]) \cdot 2^{(e + 2) - 133} = \text{kvalues\_mxfp4}[q] \cdot 2^{e - 128}$$
  for every valid `0 <= e <= 252` with **zero rounding error**.
* **Eliminating the `q4v3` dequantization bottleneck:** In [q4_xdna2_gemm_kernel.cc](../kernels/aie2p/q4_xdna2_gemm_kernel.cc), `q4v3` spends significant AIE2P cycles on FP16 `HalfFactor` decoding, `FloatParts` BF16-pair decomposition, dual `mac_elem_32` affine dequantization, and `.to_vector<bfp16ebs8>()` per-block max-exponent reduction — capping standalone 4×8 throughput at **9.28 TOPS** vs. **12.18 TOPS** for native `bfp16`. For `MXFP4`, on-tile weight preparation collapses to a 16-entry `int8` LUT (or branchless nibble decode) plus a byte addition (`e + 2`), bypassing FP32 dequantization and dynamic exponent search completely while keeping weight DMA traffic **5.5% lower than `q4v3`** and **52.8% lower than `bfp16`**.
* **Exact 0% memory overhead:** Four `64×64` K-quarters form a `64×256` super-block of `512 B` `E8M0` scales + `8,192 B` `E2M1` nibbles = **`8,704 B`**, which is an exact multiple of both `256 B` (alignment) and `512 B` (AIE2P `ObjectFifo` chunk size), at **`4.250 bpw`** — `0%` bloat over GGUF `MXFP4`.

## Goal

Add first-class, single-copy, zero-overhead **`MXFP4_XDNA2`** support (`mxfp4-4x8-v4-m512` catalog + Wave32 Vulkan decode shaders + auto-routing) so dense `GGML_TYPE_MXFP4` models achieve **> 10.5 TOPS** standalone 4×8 NPU throughput (beating `q4v3` and approaching `bfp16`), clear `pp512`/`pp2048` prefill and PPT energy wins over stock Vulkan, and `tg128` decode throughput within **`-3.0%`** of stock Vulkan.

## Non-Negotiable Constraints

* **Single-copy weights:** Stream-repack `GGML_TYPE_MXFP4` directly into shared `Vulkan_XDNA_Shared` `dma-buf` slabs and immediately `madvise(..., MADV_DONTNEED)` source GGUF pages. Never keep both GGUF and `MXFP4_XDNA2` copies resident.
* **Single source of truth for ABI:** Define `Mxfp4Xdna2SuperBlock`, `XDNA2_WEIGHT_MODE_MXFP4`, and `XDNA_VK_FLAG_MXFP4_XDNA2` in [`crates/q4-xdna2-abi/src/lib.rs`](../crates/q4-xdna2-abi/src/lib.rs) (`#[repr(C)]`) and regenerate `q4_xdna2_layout.h` via `cbindgen`.
* **18 GiB `amdxdna` BO ceiling:** Preserve the existing sliding-window `PRIME_FD_TO_HANDLE` / `GEM_CLOSE` manager; never exceed `max_bo_bytes`.
* **NaN Watchdog preserved:** Guard extreme/invalid `E8M0` scales (`e >= 253`, including OCP NaN `e == 255`) in the AIE2P kernel by writing the output NaN sentinel so the GPU/CPU watchdog cleanly falls back to Vulkan.
* **Minimal `llama.cpp` diff:** Confine all upstream edits strictly to `ggml/src/ggml-vulkan/` and export as clean numbered patch `0013` under `patches/llama.cpp/`.
* **Lossless GGUF fidelity:** Preserve exact FP32 dequantization (`kvalues_mxfp4[q] * ggml_e8m0_to_fp32_half(e)`) and exact byte-for-byte `ggml_backend_vk_buffer_get_tensor` readback.
* **Scope boundary (Dense first):** Keep existing MoE bypass ([`moe.rs`](../crates/ggml-xdna/src/moe.rs)) intact; `MUL_MAT_ID` expert batching is out of scope for WP-23.

## Deliverables

### 1. Canonical `MXFP4_XDNA2` ABI (`crates/q4-xdna2-abi/src/lib.rs`)
* Define `Mxfp4Xdna2SuperBlock` (`#[repr(C, align(256))]`, `64 rows × 256 cols`, exact **`8,704 B`** = **`4.250 bpw`**):
  * `scales: [u8; 512]` (offset `0`, `512 B`): `8` K-groups of 32 columns × `64` rows, stored group-major as `[quarter (0..4)][sub_group (0..2)][row (0..64)]` so each 16-row strip load is a contiguous 16-byte vector read on AIE2P and coalesced across Wave32 lanes on Vulkan.
  * `qweights: [u8; 8192]` (offset `512`, `8,192 B`): 4 consecutive `64×64` K-quarters (`2,048 B` each), using the exact same inner `8×8` micro-block nibble order as `Q4Xdna2SuperBlock::qweights` (low nibble = even `in_k`, high nibble = odd `in_k`, storing the raw 4-bit `E2M1` code `0..15`).
* Add constants:
  * `MXFP4_XDNA2_TILE_K = 256`, `MXFP4_XDNA2_HEADER_BYTES = 512`, `MXFP4_XDNA2_QWEIGHTS_BYTES = 8192`, `MXFP4_XDNA2_SUPERBLOCK_BYTES = 8704`, `MXFP4_XDNA2_CHUNK_BYTES = 512`, `MXFP4_XDNA2_TILE_BYTES = 2176` (equivalent bytes per `64×64` K-quarter).
  * `XDNA2_WEIGHT_MODE_MXFP4 = 4` and `XDNA_VK_FLAG_MXFP4_XDNA2 = 1 << 5`.
* Add compile-time `size_of` / `align_of` / `offset_of` assertions and unit tests verifying bit-exact round-trip against `dequantize_row_mxfp4` across all 16 `E2M1` codes and `E8M0` scales (`0..=254`).

### 2. Streaming Repacker & Unpacker (`crates/xdna-repack/src/mxfp4.rs`)
* Implement `repack_mxfp4_to_xdna2` and `unpack_xdna2_to_mxfp4` (mirroring [`q4v3.rs`](../crates/xdna-repack/src/q4v3.rs)):
  * Source GGUF `block_mxfp4` is `17 B` per 32 elements (`e: u8`, `qs: [u8; 16]` with low nibbles `0..15` and high nibbles `16..31`, matching `Q4_0` split-half nibble order).
  * Validate `k % 256 == 0`, `n % 64 == 0`, and reject/flag `e >= 253` during repack if nonfinite (or preserve `e` for NPU sentinel fallback — decide cleanly in G23A and enforce consistently with `ggml_backend_vk_buffer_get_tensor`).
  * Export C FFI entry points `xdna_repack_shared_mxfp4_to_xdna2` (with `CacheFlush` + `madvise_dontneed`) and `xdna_unpack_xdna2_to_mxfp4` (including arbitrary byte-range readback for `get_tensor`).
  * Unit tests: byte-exact GGUF round-trip (`repack` → `unpack`), exact FP32 dequantization parity (`max_abs_diff == 0.0`), and exact equivalence between `Mxfp4Xdna2SuperBlock` dequantization and the direct `bfp16ebs8` LUT + `e + 2` transform.

### 3. AIE2P LUT-Only `mxfp4-4x8-v4-m512` Kernel & Catalog (`kernels/aie2p/`)
* **Micro-kernel (`kernels/aie2p/q4_xdna2_gemm_kernel.cc`, `#ifdef MXFP4_XDNA2_NATIVE_WEIGHTS`):**
  * `mxfp4_xdna2_decode_scales(const uint8_t * hdr_512, uint8_t * scale_buf)`: check `max(e) < 253` across the 512 scale bytes (writing `finite` flag word) and compute `e_bfp16 = e + 2` in vectorized `uint8` ops (~16 vector instructions total for an entire `64×256` super-block!).
  * `mxfp4_xdna2_prepare_strip_pair(const uint8_t * scale_buf, const uint8_t * qw_512, uint32_t * workspace, int32_t quarter, int32_t pair)`:
    * Unpack `512 B` (= 16 rows × 64 cols = 1,024 nibbles, matching `FpStripCount = 2` directly!) into `int8` mantissas via 16-entry LUT (`{0, 8, 16, 24, 32, 48, 64, 96, 0, -8, -16, -24, -32, -48, -64, -96}`) or branchless AIE2P vector ops (benchmark both in G23A; keep the lower-cycle sequence).
    * Pack directly into the `1,152 B` `bfp16ebs8` strip-pair workspace (each 8-element K-block gets the shared `e_bfp16` from its 32-element group) without touching `Acc32Float` or `.to_vector<bfp16ebs8>()`.
    * Reuse the exact existing `q4_xdna2_gemm_stream_16x64` / `fp_update_strip<16>` / `q4_xdna2_gemm_emit_16x64` (`ACT_ABI_V4`, 4-channel row-sliced activations, `token_tiles = 8`, `M_group = 512`).
* **Array Dataflow (`kernels/aie2p/q4_xdna2_array.py` & `build_catalog.py`):**
  * Add `--weight-mode mxfp4` using `512 B` `ObjectFifo` chunks (`1` scale chunk + `4 × 4` weight strip-pair chunks = `17 × 512 B = 8,704 B` per `64×256` super-block).
  * Confirm L1 data-memory and program-memory fit cleanly inside AIE2P tile limits with `stack_size` headroom; update `scripts/build-v4-catalogs.sh` to build `mxfp4-4x8-v4-m512`.

### 4. Driver, Runtime, & Auto-Selection (`crates/xdna-driver/`, `crates/ggml-xdna/`)
* Add `ArrayWeights::Mxfp4` (`weight_mode: "mxfp4"`, `weight_tile_bytes: 2176`, `k_align: 256`, `n_align: 512`) to [`catalog.rs`](../crates/xdna-driver/src/catalog.rs), [`gemm.rs`](../crates/xdna-driver/src/gemm.rs), [`dma_patch.rs`](../crates/xdna-driver/src/dma_patch.rs), and [`native_prefill.rs`](../crates/ggml-xdna/src/native_prefill.rs).
* Extend the `ggml_xdna_begin_catalog_v2` histogram (from 5 to 6 buckets: `[q4_k, q8_0, q2_k, other, q4_0, mxfp4]`) so dominant `GGML_TYPE_MXFP4` dense models automatically select `mxfp4-4x8-v4-m512` and count toward `total_eligible` (`DEFAULT_MIN_MODEL_ELEMS = 1.0B`).
* Ensure GPU activation packing (`pack_bfp16_xdna2.comp`), GPU NaN watchdog (`check_finite_xdna2.comp`), and queue-depth-2 sibling pipelining work seamlessly with `mxfp4-4x8-v4-m512` (zero changes needed to activation/watchdog shaders since `ACT_ABI_V4` and FP32 outputs are unchanged).

### 5. Vulkan Decode & Fallback Shaders (`patches/llama.cpp/0013-vk-add-MXFP4_XDNA2-support.patch`)
* Add Wave32 GEMV (`mul_mat_vec_mxfp4_xdna2.comp`) and small-batch fallback (`mul_mat_mxfp4_xdna2.comp`) shaders reading `Mxfp4Xdna2SuperBlock`:
  * Vectorized `uvec4` nibble loads + shared/constant 16-entry `E2M1` LUT (`kvalues_mxfp4`) + bit-shifted `E8M0` scale decode (`uintBitsToFloat((e - 1u) << 23)` with `e < 2` subnormal handling).
  * Follow the coalesced Wave32 lane mapping established in [WP-20](WP-20-vulkan-decode-and-layout-parity.md) (`mul_mat_vec_q4_xdna2_v3.comp`) so `M=1` decode matches stock `mul_mat_vec_mxfp4` bandwidth.
* Wire `GGML_TYPE_MXFP4` tensor planning, repack (`xdna_repack_shared_mxfp4_to_xdna2`), `get_tensor` unpack (`xdna_unpack_xdna2_to_mxfp4`), `XDNA_VK_FLAG_MXFP4_XDNA2` export, and histogram reporting in `ggml/src/ggml-vulkan/ggml-vulkan.cpp`.

---

## Dense MXFP4 Test Models

Because `llama-quantize ... MXFP4_MOE` only quantizes MoE expert tensors (`*_exps.weight`) and silently leaves dense linear weights as `Q8_0`, testing requires either **verified dense MXFP4 GGUFs** or **locally quantized dense MXFP4 fixtures** using explicit `--tensor-type` overrides.

### Recommended Published Dense MXFP4 GGUFs (Hugging Face)

| Tier | Model | Hugging Face Repo | Size / BPW | Why It Matters for WP-23 |
| :--- | :--- | :--- | :--- | :--- |
| **Small / Fast (~9B)** | GLM-4.6V-Flash (9B dense) | `FreedomAISVR/GLM-4.6V-Flash-MXFP4-GGUF` | `4.82 GB` (`4.41 bpw`) | Fast inner-loop dev/CI test; `hidden=4096`, `40` layers, clean 256/512 alignment. |
| **Primary Mid (12B)** | Gemma 4 12B IT (dense) | `FreedomAISVR/Gemma-4-12B-it-MXFP4-GGUF` *(or `FreedomAISVR/Gemma-4-12B-it-QAT-MXFP4-GGUF`)* | `6.30–6.88 GB` (`4.45–4.62 bpw`) | Verified all `328` transformer weight tensors in `GGML_TYPE_MXFP4` (`norms=F32`, `embd=Q8_0`); pairs directly with [gemma-4-12b-it.md](benchmarks/gemma-4-12b-it.md). |
| **Primary Large (24B)** | Devstral Small 2 24B *(or Magistral Small 2509 24B)* | `FreedomAISVR/Devstral-Small-2-MXFP4-GGUF` · `FreedomAISVR/Magistral-Small-2509-MXFP4-GGUF` | `~11.85 GB` (`4.32 bpw`) | Dense Mistral3 `hidden=5120`; pairs directly with [devstral-small-2-24b-instruct-2512.md](benchmarks/devstral-small-2-24b-instruct-2512.md) and [mistral-small-3.2-24b-instruct-2506.md](benchmarks/mistral-small-3.2-24b-instruct-2506.md). |
| **Hybrid Dense SSM (27B)** | Qwen3.8-27B (dense hybrid SSM/attn) | `quark75/Qwen3.8-27B-MXFP4-GGUF` | `~14–15 GB` | Genuine dense MXFP4 (`attn_qkv`, `attn_gate`, `ffn_gate/up/down`, `ssm_out`); tests mixed MXFP4 + Q8_0 fallback tensors; pairs with [qwen3.8-27b.md](benchmarks/qwen3.8-27b.md). |
| **Upper BO Limit (31B)** | Gemma 4 31B IT (dense) | `tianrui6641/gemma-4-31b-gguf-mxfp4` | `~16–17 GB` | High-residency dense 31B test near the 18 GiB PRIME limit; pairs with [gemma-4-31b-it.md](benchmarks/gemma-4-31b-it.md). *(Avoid `FreedomAISVR/Gemma-4-31B-it-QAT-MXFP4-GGUF`, which keeps transformer weights in `Q4_0`.)* |
| **BO Eviction Stress (70B, optional)** | Llama 3.3 70B Instruct (dense) | `FreedomAISVR/Llama-3.3-70B-Instruct-MXFP4-GGUF` | `~35.2 GB` | Optional Strix Halo / 64 GB+ test exercising 18 GiB sliding-window `PRIME` LRU eviction on MXFP4. |

> **Verification rule before benchmarking any third-party MXFP4 GGUF:** Always inspect tensor types with `GGML_XDNA_TRACE=1` (or `gguf-dump`) to confirm that dense `attn_*` and `ffn_*` projections are actually `GGML_TYPE_MXFP4` (type `39`) and not `Q4_0`/`Q8_0` hybrids.

### Reproducible Local Apples-to-Apples Fixtures (`llama-quantize`)

To compare `MXFP4_XDNA2` directly against our existing WP-20/21 `Q4_K_M` and `Q8_0` baselines on **Qwen3-14B** ([qwen3-14b.md](benchmarks/qwen3-14b.md)) or **Qwen2.5-32B-Instruct** ([qwen2.5-32b-instruct.md](benchmarks/qwen2.5-32b-instruct.md)), quantize from an F16/BF16 GGUF with explicit `--tensor-type` overrides (keeping `token_embd`, `output`, and norms outside MXFP4):

```sh
./third_party/llama.cpp/build/bin/llama-quantize \
  --tensor-type '\.attn_(q|k|v|output|qkv|gate)\.weight=mxfp4' \
  --tensor-type '\.ffn_(gate|up|down)\.weight=mxfp4' \
  <model-bf16.gguf> <model-dense-mxfp4.gguf> Q8_0
```

---

## Staged Verification Gates

| Gate | Scope | Pass Criteria | Stop / Pivot Rule |
| :--- | :--- | :--- | :--- |
| **G23A** | ABI (`q4-xdna2-abi`), Rust repacker (`xdna-repack`), & standalone AIE2P kernel (`interop-bench --kernel-dir .../mxfp4-4x8-v4-m512`) | • Compile-time ABI layout checks pass (`8,704 B`, 256-byte aligned)<br>• Rust repack/unpack is byte-exact and FP32 dequant matches `dequantize_row_mxfp4` (`max_abs_diff == 0.0`)<br>• Standalone 4×8 NPU `mxfp4` throughput **≥ 10.5 TOPS** (beating `q4v3`'s `9.28 TOPS`) with cosine **≥ 0.9999** vs. FP32 reference across `4096×4096`, `4096×14336`, `5120×17408`<br>• Synthetic `e = 253` and `e = 255` scales trigger the output NaN sentinel 100% of the time. | If `512 B` `ObjectFifo` chunk overhead limits AIE2P DMA throughput below `10.0 TOPS`, evaluate packing `1,024 B` weight chunks with a padded `1,024 B` header (`9,216 B` = `4.500 bpw`) vs. unrolling strip-pair fetches, and document the cycle/bandwidth tradeoff. |
| **G23B** | Vulkan decode & fallback shaders (`test-backend-ops -o MUL_MAT` + `M=1` / `M=4` microbench) | • `test-backend-ops -o MUL_MAT` passes 100% of `MXFP4` cases (zero regressions on `Q4_K`, `Q4_0`, `Q8_0`, `Q2_K`, `MUL_MAT_ID`)<br>• `M=1` and `M=4` `MXFP4_XDNA2` cosine `>= 0.99999` vs. FP32 reference<br>• `M=1` GEMV latency within `+3.0%` of stock `ggml-vulkan` `MXFP4` on `4096×14336`, `5120×5120`, `5120×17408`. | If scalar LUT indexing in GLSL hurts RADV Wave32 occupancy, test `uvec4` bit-math E2M1 decode (`ldexp` / `uintBitsToFloat` sign+exp+mantissa assembly) vs. `shared` / register LUT and keep the faster variant. |
| **G23C** | End-to-end dense model A/B (`xdna-ctl bench --compare --energy --trace`) on **Gemma 4 12B MXFP4**, **Devstral Small 2 24B MXFP4** (or **Magistral Small 2509 24B MXFP4**), and **Qwen3.8-27B MXFP4** (plus optional **Qwen3-14B** / **Qwen2.5-32B** local MXFP4 fixture) | • Auto-routing selects `mxfp4-4x8-v4-m512` with no manual env flags<br>• `pp512` and `pp2048` beat same-build stock Vulkan on all 12B–27B dense MXFP4 models (target **≥ +40% `pp2048`** on 12B–24B pure dense models) and reduce `pp2048` PPT `J/token` by **≥ 30%**<br>• `tg128` within **`-3.0%`** of stock Vulkan (and decode PPT `J/token` within `+3.0%`)<br>• Peak RSS `<= 1.05×` model size + KV cache; peak `PRIME + reserves <= 18 GiB`<br>• 1k-token prompt cosine `>= 0.999`, relative WikiText-2 PPL delta `<= +1.0%`, 0 TDRs, 0 NaN fallbacks on valid models. | Export clean patch `0013` under `patches/llama.cpp/` and verify clean forward/reverse apply + `just test-rust` + `just build-llama`. |

## Reporting

Record results in `test-results/report-wp23.md` with:
* G23A standalone 4×8 NPU TOPS comparison (`q4` vs. `q4v3` vs. `mxfp4` vs. `bfp16`) and AIE2P core L1/stack resource audit.
* G23B `M=1` and `M=4` Vulkan GEMV/GEMM µs/op parity vs. stock `ggml-vulkan` `MXFP4`.
* G23C full-model `pp512`, `pp2048`, `tg128`, PPT `J/token`, peak RSS, peak `PRIME`, and WikiText-2 PPL tables across the dense MXFP4 test suite (plus apples-to-apples comparison against `Q4_K_M` where available).
* Individual model benchmark records added under `docs/benchmarks/` via the `benchmark-model` skill.
