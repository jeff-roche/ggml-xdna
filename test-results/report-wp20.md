# WP-20 Verification Report: Close the Vulkan Decode Regression (`Q4_XDNA2` v3 Compact 4.500 bpw Layout)

- **Date:** 2026-12-23
- **Host:** AMD Ryzen AI 7 PRO 350 (Krackan Point, 38 GiB unified RAM), Radeon 860M (RADV `KRACKAN1`, 8 CUs), XDNA 2 4×8 NPU (`/dev/accel/accel0`), power mode `TURBO (4)` (read-only).
- **Evidence directory:** `~/.cache/ggml-xdna/wp20-evidence/`

## Executive Summary

- **Stage 1 (G20A — Shader-only on `Q4_XDNA2` v2 `5.00 bpw`):** Rewriting `mul_mat_vec_q4_xdna2.comp` to a coalesced 64-row 4-wave Wave32 GEMV shader with `vec4` activations and `subgroupShuffleXor` reduction passed `3,013/3,013` `MUL_MAT` tests, but `tg128` remained **-6.33% to -8.28%** vs. stock Vulkan (`Phi-4 14B`: `-7.16%` to `-7.55%`, `Ornith-1.5-9B`: `-8.28%`, `Gemma 4 E2B`: `-6.33%`). This confirmed the LPDDR5X bandwidth floor imposed by `Q4_XDNA2` v2's `+11.1%` metadata bloat (`5.00 bpw` vs. GGUF `Q4_K`'s `4.50 bpw`) and triggered **Stage 2** per the G20A stop/pivot rule.
- **Stage 2 (G20B & G20C — Compact `Q4_XDNA2` v3 `Q4Xdna2SuperBlock`, exact `4.500 bpw`):**
  - Defined `Q4Xdna2SuperBlock` (`9,216 B` per `64×256` super-block, 256-byte aligned, **0% byte overhead vs. GGUF `Q4_K`**) in [`crates/q4-xdna2-abi/src/lib.rs`](../crates/q4-xdna2-abi/src/lib.rs) and exported `q4_xdna2_superblock_t` via `cbindgen`.
  - Implemented zero-duplication streaming repacker & byte-exact range unpacker in [`crates/xdna-repack/src/q4v3.rs`](../crates/xdna-repack/src/q4v3.rs) (`max_err = 0.0`, byte-exact GGUF `Q4_K` round-trip).
  - Compiled `q4v3-4x8-v4-m512` AIE2P kernel (`9 × 1,024 B` weight chunks per super-block, `HalfFactor` decoded once per 4 K-tiles, `.text = 8,688 B`, `depth = 4` weight FIFO). Standalone `5120×17408 M=512` reached **9.283 TOPS** (**99.44%** of WP-19 `q4` baseline, passing G20B `>= 99%`) with cosine `0.999996` and 0 TDRs.
  - Added coalesced 128-byte unit-stride Vulkan shaders `mul_mat_vec_q4v3_xdna2.comp` (`M=1`, 64 rows/WG, 2 `mb_n` blocks/wave) and 4-token-tiled `mul_mat_q4v3_xdna2.comp` (`M>1`).
  - **G20C Passed on all 4 models:** `tg128` within **`-0.79%` to `-2.66%`** of same-build stock Vulkan (clearing the `-3.0%` target), PRIME footprint reduced **-10.4% to -12.5%**, `pp2048` up to **+34.90%** over stock, Gemma 20-chunk PPL exact match (**`185.8600`**), `3,013/3,013` `MUL_MAT` and `1,728/1,728` `MUL_MAT_ID` passed.

## Stage 1 (G20A) Diagnostic Results (`Q4_XDNA2` v2, `5.00 bpw`)

| Model | Stock `tg128` | Stage 1 v2 `tg128` | Δ vs. Stock | Decision |
| :--- | ---: | ---: | ---: | :--- |
| Gemma 4 E2B `Q4_K_M` | 25.406 tok/s | 23.797 tok/s | -6.33% | Trigger Stage 2 |
| Ornith-1.5-9B `Q4_K_M` | 7.455 tok/s | 6.838 tok/s | -8.28% | Trigger Stage 2 |
| Phi-4 14B `Q4_K_M` | 4.491 tok/s | 4.152 tok/s | -7.55% (-7.16% on `tg64`) | Trigger Stage 2 |

## Stage 2 (G20B) Standalone 4×8 NPU Throughput (`q4v3-4x8-v4-m512`)

| Shape (`K×N`) | `M` | Cosine vs. BFP16 Ref | Wait ms | TOPS | vs. WP-19 `q4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `1536×1024` | 512 | `0.999998319` | 0.2883 | 5.586 | 99.8% |
| `2560×10240` | 512 | `0.999997594` | 3.3264 | 8.070 | 99.6% |
| `5120×5120` | 512 | `0.999995657` | 2.9463 | 9.111 | 99.2% |
| `5120×17408` | 512 | `0.999995663` | 9.8314 | **9.283** | **99.4%** |

- Alternating & tail dispatch probe (20 dispatches across `M=64, 192, 320, 512`): **PASS** (0 reloads, 0 TDRs).

## Stage 2 (G20C) Full-Model Decode & Prefill Results (`q4v3-4x8-v4-m512` vs. Same-Build Stock Vulkan)

| Model | Stock `tg128` | WP-20 v3 `tg128` | `tg128` Δ | Decode PPT (Stock → v3) | Decode J/tok Δ | Stock `pp512` → v3 (`Δ`) | Stock `pp2048` → v3 (`Δ`) | Peak PRIME (vs. WP-19 v2) | Warnings |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemma 4 E2B `Q4_K_M`** | 25.396 | **24.946** | **-1.77%** | 26.9W → 27.8W | +5.50% | 1922.1 → **1962.1** (**+2.08%**) | 1953.4 → **2000.4** (**+2.41%**) | **1.185 GiB** (-12.5%) | 0 |
| **Ornith-1.5-9B `Q4_K_M`** | 7.437 | **7.239** | **-2.66%** | 33.0W → 34.8W | +8.15% | 220.2 → **285.1** (**+29.47%**) | 217.7 → **286.2** (**+31.46%**) | **3.442 GiB** | 0 |
| **Phi-4 14B `Q4_K_M`** | 4.495 | **4.446** | **-1.09%** | 27.9W → 27.9W | **+1.16%** | 125.5 → **173.6** (**+38.32%**) | 124.5 → **167.9** (**+34.90%**) | **5.557 GiB** (-11.0%) | 0 |
| **Qwen3.8-27B `UD-Q4_K_M`** | 2.442 | **2.423** | **-0.79%** | 27.9W → 27.7W | **+0.40%** | 69.6 → 67.4 (-3.22%) | 69.9 → 67.8 (-2.94%) | **2.751 GiB** (-10.4%) | 0 |

## Conformance & Quality Gates

- **Rust Unit Tests (`q4-xdna2-abi` + `xdna-repack`):** Byte-exact GGUF `Q4_K` round-trip (full & arbitrary byte ranges) and `max_err == 0.0` FP32 dequantization.
- **`test-backend-ops -b Vulkan0 -o MUL_MAT` (`GGML_XDNA_REPACK_V3=1`):** **`3,013/3,013` passed**.
- **`test-backend-ops -b Vulkan0 -o MUL_MAT` (`GGML_XDNA_REPACK=1`, v2):** **`3,013/3,013` passed**.
- **`test-backend-ops -b Vulkan0 -o MUL_MAT_ID` (`GGML_XDNA_REPACK_V3=1`):** **`1,728/1,728` passed**.
- **Gemma 4 E2B 20-chunk WikiText-2 PPL (`q4v3-4x8-v4-m512`):** **`185.8600 +/- 13.94056`** (exact match to v0.8.0 and WP-19, `0` warnings).
