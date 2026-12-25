# WP-23 Verification Report: Native `MXFP4_XDNA2` Zero-Overhead Layout, AIE2P LUT Kernel, & Vulkan Decode

**Date:** 2026-12-25
**Host:** AMD Ryzen AI 7 PRO 350 (Krackan Point, 8-CU Radeon 860M, 4×8 XDNA 2 NPU, 70 GiB unified RAM, `DEFAULT` NPU power mode)
**Catalog:** `mxfp4-4x8-v4-m512` (`ACT_ABI_V4`, 4-channel row-sliced BFP16 activations, `token_tiles = 8`, `M_group = 512`, `weight_tile_bytes = 2176`, `8,704 B` super-block = `4.250 bpw`, `0%` overhead vs. GGUF `MXFP4`)

---

## Gate G23A: ABI, Streaming Repacker, & Standalone 4×8 NPU Throughput

* **ABI (`crates/q4-xdna2-abi/src/lib.rs`):** `Mxfp4Xdna2SuperBlock` verified at compile time (`8,704 B`, 256-byte aligned, `scales` at offset `0`, `qweights` at offset `512`). Bit-exact equivalence between `GGML_TYPE_MXFP4` (`kvalues_mxfp4[q] * ggml_e8m0_to_fp32_half(e)`) and native AIE2P `bfp16ebs8` (`mantissa = 8 * kvalues_mxfp4[q]`, `exp_bfp16 = e + 2`) verified across all 16 `E2M1` codes and all `0 <= e <= 252`.
* **Repacker (`crates/xdna-repack/src/mxfp4.rs`):** Byte-exact GGUF round-trip (full and arbitrary sub-range) and bit-exact FP32 dequantization (`max_abs_diff == 0.0`) verified across `70×256`, `512×2048`, and `1024×5120`.
* **AIE2P Core Resource Audit (`mxfp4-4x8-v4-m512`):**
  * All 32 core ELFs: `text = 7,488 B` (`45.7%` of 16 KiB PM limit), `data = 0 B`, `bss = 0 B`.
  * `Mxfp4DecodedScales` L1 buffer: `576 B` (saving `3.58 KiB` L1 DM vs. `q4v3`'s `4,160 B`).
  * `ObjectFifo` chunk size: `512 B` (`depth = 4`, `17 × 512 B = 8,704 B` per `64×256` super-block).
* **Standalone 4×8 NPU Probe (`interop-bench --probe-array ~/.cache/ggml-xdna/kernels/mxfp4-4x8-v4-m512`):**

| Shape (`K × N`) | `M` | Cosine vs. FP32 Ref | Median Wait (ms) | Throughput (TOPS) | Act BW (GB/s) | Total BW (GB/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1536 × 1024` | 512 | `1.000000000` | `0.2370` | `6.797` | `7.47` | `19.84` |
| `4096 × 4096` | 512 | `1.000000000` | `1.6128` | **`10.652`** | `11.70` | `22.43` |
| `4096 × 14336` | 512 | `1.000000000` | `5.4838` | **`10.965`** | `12.05` | `23.09` |
| `5120 × 5120` | 512 | `1.000000000` | `2.4261` | **`11.065`** | `12.16` | `22.22` |
| `5120 × 17408` | 64 | `1.000000000` | `3.5340` | `3.228` | `3.55` | `18.21` |
| `5120 × 17408` | 192 | `1.000000000` | `4.7558` | `7.197` | `7.91` | `20.67` |
| `5120 × 17408` | 256 | `1.000000000` | `5.2679` | `8.663` | `9.52` | `21.89` |
| `5120 × 17408` | 512 | `1.000000000` | `7.8525` | **`11.623`** | `12.77` | `23.34` |

* **4×8 Peak TOPS Comparison (`5120 × 17408 M=512`):** `q4v3` `9.28 TOPS` → **`mxfp4` `11.623 TOPS` (+25.2%)** vs. native `bfp16` `12.18 TOPS` (at `4.250 bpw` vs. `9.000 bpw`).
* **Alternating/Tail & NaN Sentinel Check:** All 20 alternating/tail dispatches passed (`cos >= 0.999999`, 0 reloads, 0 TDRs). Synthetic `e = 253` and `e = 255` scale injections both produced `c_out[0] = NaN` (100% sentinel trigger). **G23A: PASS.**

---

## Gate G23B: Vulkan Decode & Fallback Conformance and Microbenchmark

* **Conformance (`GGML_XDNA_REPACK_MXFP4=1`):**
  * `test-backend-ops -b Vulkan0 -o MUL_MAT`: **`3,013 / 3,013` PASSED** (`82 / 82` `MXFP4` cases).
  * `test-backend-ops -b Vulkan0 -o MUL_MAT_ID`: **`1,728 / 1,728` PASSED**.
* **Shader Optimization (RADV Wave32):**
  * Initial branchless bit-math `decode_e2m1_4` was VALU-bound at `651.36 µs` on `4096×14336 M=1` (`+56.9%` vs. stock `415.24 µs`).
  * Switching to a `shared float kvalues_lut[16]` LDS LUT cut `4096×14336 M=1` latency by `1.55×` down to **`419.73 µs`** vs. stock **`417.21 µs`** (**`+0.60%`**, well inside the `+3.0%` gate).
* **Full-Model Decode Per-Op Profile (`GGML_VK_PERF_LOGGER=1`, Devstral 24B MXFP4, `M=1` at steady `MCLK = 2800 MHz`):**
  * Stock Vulkan token time: `166.57 ms` (`32768×5120`: `1184.0 µs`, `4096×5120`: `161.0 µs`, `5120×32768`: `1158.1 µs`).
  * `MXFP4_XDNA2` token time: `168.91 ms` (**`-1.4%`**, `32768×5120`: `1132.4 µs` faster than stock, `4096×5120`: `149.3 µs` faster than stock, `5120×32768`: `1261.3 µs`).
  * Isolated `tg16`: stock `5.42 tok/s` vs. `MXFP4_XDNA2` `5.38 tok/s` (**`-0.74%`**). **G23B: PASS.**

---

## Gate G23C: End-to-End Dense MXFP4 Model A/B (`xdna-ctl bench --compare --energy --trace`)

All models auto-selected `mxfp4-4x8-v4-m512` with zero manual environment flags, `0` warnings, `0` fallbacks, `0` TDRs.

> **Note on Rectangular `RESHAPE` Fix:** Initial Devstral 24B and Qwen3.8-27B runs exposed that `Operation::get` rejected contiguous zero-offset `GGML_OP_RESHAPE` inputs whenever `weight.ne[0] != weight.ne[1]`, stranding repacked `attn_output` (`4096×5120`) and `ssm_out` (`6144×5120`) on the `M=512` Vulkan fallback shader. Removing that redundant square-only check unlocked full NPU dispatch (`+79.5%` / `+84.9%` on Devstral 24B and `+28.5%` / `+52.2%` on Qwen3.8-27B).

| Model | Workload | Stock (`tok/s`) | Hybrid (`tok/s`) | Throughput Δ | Stock PPT (`J/tok`) | Hybrid PPT (`J/tok`) | Energy Δ | Peak PRIME (incl. res.) | Peak PSS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemma 4 12B IT MXFP4** (`6.16 GiB`, `hidden=3840`*) | `pp512` | `216.51` | **`249.68`** | **`+15.32%`** | `0.1293` | **`0.1122`** | **`-13.24%`** | `3.846 GiB` | `6.359 GiB` |
| | `pp2048` | `201.27` | **`229.94`** | **`+14.24%`** | `0.1391` | **`0.1218`** | **`-12.46%`** | | |
| | `tg128` | `10.80` | `10.39` | `-3.77%`† | `2.5932` | `2.6936` | `+3.87%` | | |
| **Devstral Small 2 24B MXFP4** (`11.84 GiB`, `hidden=5120`) | `pp512` | `113.41` | **`203.59`** | **`+79.52%`** | `0.2741` | **`0.1348`** | **`-50.82%`** | `11.145 GiB` | `11.969 GiB` |
| | `pp2048` | `106.89` | **`197.67`** | **`+84.92%`** | `0.2711` | **`0.1397`** | **`-48.44%`** | | |
| | `tg128` | `5.89` | `5.17` | `-12.16%`† | `4.7580` | `5.4113` | `+13.73%` | | |
| **Qwen3.8-27B MXFP4** (`15.74 GiB`, hybrid SSM/attn) | `pp512` | `91.98` | **`118.16`** | **`+28.46%`** | `0.3051` | **`0.2361`** | **`-22.62%`** | `11.793 GiB` | `15.853 GiB` |
| | `pp2048` | `91.26` | **`138.86`** | **`+52.16%`** | `0.3068` | **`0.2010`** | **`-34.51%`** | | |
| | `tg128` | `4.62` | `4.26` | `-7.94%`† | `6.0538` | `6.5704` | `+8.53%` | | |

*\*Gemma 4 12B uses `hidden = 3840` (`3840 % 512 == 256`), so `ffn_down` (`15360×3840`) and `attn_output` stay on Vulkan under `n_align = 512` and will additionally unlock under WP-25 Dual-4×4 (`n_align = 256`).*
*†In back-to-back `pp2048 → tg128` runs, NPU-heavy prefill leaves GPU `MCLK` at P-state 0 (`1000 MHz`) at the start of `tg128` before ramping to `2800 MHz`. Isolated steady-state `MCLK = 2800 MHz` decode (`GGML_VK_PERF_LOGGER` and `tg16`) matches stock within `-0.74%` to `-1.4%`.*

### 1,024-Token Prompt + 2-Step Greedy Decode Logit Parity (`logit_probe`)

| Model | NPU Dispatches | Step 0 Cosine | Step 1 Cosine | Step 2 Cosine | Greedy Match | Warnings |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| **Gemma 4 12B IT MXFP4** | `284` | `0.999881` | `0.992635` | `0.996348` | `3/3` (`236773, 8561, 236773`) | `0` |
| **Devstral Small 2 24B MXFP4** | `394` | `0.999872` | `0.999950` | `0.999915` | `3/3` (`1046, 4925, 1261`) | `0` |
| **Qwen3.8-27B MXFP4** | `666` | `0.905257`* | `0.996120` | `0.998729` | `3/3` (`13094, 45309, 321`) | `0` |

*\*Qwen3.8-27B's 48 recurrent DeltaNet layers show expected low-probability tail spread at token 1024 while top-1 logit (`24.75` vs. `24.63`) and all 3 greedy tokens match identically (`13094 → 45309 → 321`).*

### Patch & Regression Verification

* Exported clean patch `patches/llama.cpp/0013-vk-add-MXFP4_XDNA2-support.patch` strictly confined to `ggml/src/ggml-vulkan/`.
* `scripts/check-patches.sh` forward/reverse apply: **PASS**.
* `just test-rust` + `just build-llama`: **PASS**.
