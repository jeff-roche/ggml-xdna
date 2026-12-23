# WP-20: Close the Vulkan Decode Regression (`Q4_XDNA2` GEMV Tuning & Optional Compact Layout) (Path A.2)

## Context & Motivation

[`SPEC.md`](SPEC.md#6-verification--performance-targets) targets decode throughput (`tg128`) within **3%** of stock `ggml-vulkan` on `Q4_K_M`. Across the 15-model dense crossover matrix ([WP-13](../test-results/report-wp13.md#unified-15-model-dense-crossover)), **14 of 15 models miss that target**, regressing by **-5.82% to -9.50%** (e.g., Llama 3.1 8B `-8.74%`, Qwen3-14B `-8.96%`, Mistral Small 3.2 24B `-9.28%`, Qwen2.5-32B `-7.80%`).

Two distinct causes explain this gap:
1. **Untuned GEMV shader (`mul_mat_vec_q4_xdna2.comp`):** Explicitly parked in [WP-05](WP-05-aie2p-throughput.md) and never revisited. It uses scalar `bitfieldExtract`, scalar `float` activation reads, strided tile indexing (`(tn * kt + tk) * 640`), and no quantized `Q8_1` dot4 or `uvec2`/`uvec4` vectorized memory loads—unlike upstream `ggml-vulkan`'s tuned `mul_mat_vec_q4_k.comp`.
2. **Structural 11.1% metadata bloat in `Q4_XDNA2` v2:** Standard `Q4_K` is **4.50 bits/weight** (sharing FP16 `d`, `dmin` across 256 weights). `Q4_XDNA2` v2 is **5.00 bits/weight** (`2,560 B` per `64×64` tile), repeating `d` and `dmin` every 64 columns (`512 B` of metadata per `2,048 B` of nibbles). On LPDDR5X-bandwidth-bound `M=1` decode, reading +11.1% more bytes imposes a hard ~8–10% floor unless compacted.

## Goal

Bring `tg128` decode throughput within **`-3.0%`** of same-build stock `ggml-vulkan` across representative 8B–32B `Q4_K_M` models while preserving single-copy weight residency and zero NPU prefill regression.

## Staged Strategy (Shader First, ABI Change Only If Needed)

To minimize blast radius, WP-20 is strictly two-stage:
* **Stage 1 (G20A — Shader-only, zero ABI change):** Optimize `mul_mat_vec_q4_xdna2.comp` against the existing `Q4_XDNA2` v2 layout. If shader tuning alone brings 14B/32B `tg128` within `-3.5%` of stock Vulkan, **bank Stage 1 and skip Stage 2**.
* **Stage 2 (G20B — Compact `Q4_XDNA2` v3 Super-Block, gated on G20A):** Only if LPDDR5X bandwidth saturation prevents Stage 1 from reaching `-3.5%`, introduce a compact `64×256` super-tile sharing `d`/`dmin` across all 4 K-quarters (`~4.50–4.625 bpw`).

## Non-Negotiable Constraints

* **Single-copy weights:** Never keep both GGUF and repacked weights resident in RAM; `madvise(..., MADV_DONTNEED)` source pages immediately during repack.
* **Minimal `llama.cpp` diff:** Confine all upstream edits strictly to `ggml/src/ggml-vulkan/` and export a clean numbered patch to `patches/llama.cpp/`.
* **Lossless GGUF fidelity:** Preserve exact FP32 dequantization (`q * (d * sc) - dmin * m` for `Q4_K`, `(q - 8) * d` for `Q4_0`) and exact `ggml_backend_vk_buffer_get_tensor` readback.

## Deliverables

### Stage 1: Optimized `Q4_XDNA2` Wave32 GEMV Shader (Zero ABI Change)
1. **Vectorized GEMV (`ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q4_xdna2.comp`)**
   * Replace scalar `uint` nibble loads and scalar `float` activation reads with `uvec4` weight loads and `vec4` (or shared-memory staged `Q8_1` / `f16`) activation reads.
   * Re-map Wave32 lanes to coalesce adjacent 32-bit/128-bit reads within each `8×8` micro-block and across rows (`in_n = 0..7` contiguous per `mb_k` slice), eliminating the 2,560-byte stride between adjacent lanes.
   * Evaluate `GL_EXT_integer_dot_product` (`dotPacked4x8EXT`) against `Q8_1`-quantized `M=1` activations (reusing `ggml-vulkan`'s existing `quantize_q8_1` path) vs. vectorized `fma` with `vec4` activations; keep whichever wins on RDNA 3.5 (Radeon 860M).
   * Check whether `M=2..4` small-batch decode (`mul_mat_q4_xdna2.comp`) also benefits from the same coalescing without exceeding register occupancy.
2. **Decode Microbenchmark (`tools/interop-bench/` or `test-backend-ops`)**
   * Measure `M=1` and `M=4` µs/op and cosine vs. stock `Q4_K` on `4096×14336`, `5120×5120`, `5120×17408`, and `5120×27648` (51 warm synchronized executions after 5 warmups).

### Stage 2 (Conditional): Compact `Q4_XDNA2` v3 Super-Block (`~4.50–4.625 bpw`)
*Triggered only if G20A cannot achieve `tg128 >= -3.5%` vs. stock due to the 5.0 bpw bandwidth floor.*
1. **ABI v3 Layout (`crates/q4-xdna2-abi/src/lib.rs` → `q4_xdna2_layout.h`)**
   * Pack 4 consecutive `64×64` K-tiles (`64 × 256 = 16,384` weights) into one 256-byte-aligned super-block:
     * `qweights`: `8,192 B` (4 × `2,048 B`, identical inner `8×8` AIE2P micro-blocks per 64-col quarter).
     * `factors`: `256 B` (one FP16 `d` + FP16 `dmin` per row shared across all 256 K-columns for `Q4_K`; `Q4_0` remains either v2 or stores 8 FP16 scales in `1,024 B` — keep `Q4_0` on its exact `4.5 bpw` / `Q4_XDNA2` path).
     * `coefficients`: `768 B` (6-bit packed `sc`/`m` for 8 groups × 64 rows = `6,144` bits = `768 B`) or `1,024 B` (16-bit unpacked words for simpler AIE2P decode → `9,472 B / 16,384 = 4.625 bpw`, saving **7.5% bandwidth** with negligible AIE2P cycle impact).
   * Exact size: `9,216 B` (`4.500 bpw`, **0% bloat vs. GGUF `Q4_K`**) or `9,472 B` (`4.625 bpw`, `+2.8%` vs. GGUF `Q4_K`), aligned to 256 B.
2. **Repacker, Kernel, & Shader Updates**
   * Stream-repack `Q4_K` directly into v3 super-blocks in `crates/xdna-repack/` (with exact byte-for-byte unpack verification).
   * Update `decode_weights` in `kernels/aie2p/q4_xdna2_gemm_kernel.cc` to decode shared super-block factors once per 4 K-tiles (reducing `decode_weights` calls on the NPU by **4×**!).
   * Update `mul_mat_vec_q4_xdna2.comp` to read the compact super-block.

## Staged Verification Gates

| Gate | Scope | Pass Criteria | Stop / Pivot Rule |
| :--- | :--- | :--- | :--- |
| **G20A** | Stage 1 shader-only `M=1` microbench + full `tg128` on **Qwen3-14B** and **Qwen2.5-32B** | `M=1` cosine `>= 0.99999` vs. FP32 ref; `3,013/3,013` Vulkan `MUL_MAT` pass; measure exact `tg128` Δ vs. stock Vulkan. | If both models achieve **`tg128 >= -3.5%`** (stretch `>= -3.0%`), **stop here, export patch, and skip Stage 2**. If `tg128 < -3.5%` while memory-bandwidth-bound, proceed to G20B. |
| **G20B** | Stage 2 compact `Q4_XDNA2` v3 (if triggered) | Rust round-trip repack/unpack cosine `1.000000000` and byte-exact GGUF recovery; standalone 4×8 NPU `q4` throughput **≥ 99%** of WP-19 baseline (no prefill regression); `M=1` microbench within `+3%` of stock `Q4_K`. | If compacting `sc`/`m` to 6-bit hurts AIE2P cycles by `> 2%`, choose the `4.625 bpw` (16-bit coefficient word, shared `d`/`dmin`) variant. |
| **G20C** | Full regression & 4-model decode/prefill check (**Llama 3.1 8B**, **Qwen3-14B**, **Mistral Small 3.2 24B**, **Qwen2.5-32B**) | `tg128` within **`-3.0%`** of same-build stock Vulkan on all 4 models (and decode PPT J/token within `+3.0%`); `pp2048` ≥ 98% of WP-19; Gemma 20-chunk PPL `<= +1.0%`; `3,013/3,013` `MUL_MAT` and `1,728/1,728` `MUL_MAT_ID`; peak PRIME `<= 18 GiB` (and drops ~8–10% if Stage 2 is taken). | Export clean patch to `patches/llama.cpp/` and verify forward/reverse apply. |

## Reporting

Record results in `test-results/report-wp20.md` with before/after `M=1` and `M=4` µs/op tables, `tg128` throughput and PPT J/token deltas, memory/PRIME footprints, and confirmation of whether Stage 1 sufficed or Stage 2 was required.
