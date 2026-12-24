# WP-21 Verification Report: Zero-CPU-Middleman Prefill, Async Dispatch, & Smart Routing

- **Date:** 2026-12-23
- **Host:** AMD Ryzen AI 7 PRO 350 (Krackan Point, 38 GiB unified RAM), Radeon 860M (RADV `KRACKAN1`, 8 CUs), XDNA 2 4×8 NPU (`/dev/accel/accel0`), Linux `7.3.10`, power mode `TURBO (4)` (read-only).
- **Evidence directory:** `~/.cache/ggml-xdna/wp21-evidence/`

## Executive Summary

- **G21A (GPU Activation Packing + GPU NaN Watchdog):**
  - Implemented bit-exact Vulkan compute shader `pack_bfp16_xdna2.comp` (`F32`/`F16` -> ABI v4 row-sliced / ABI v3 BFP16) writing directly into `libggml-xdna`'s `AMDXDNA_BO_SHARE` scratch BO imported into Vulkan via `VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT`, plus atomic nonfinite input flagging.
  - Implemented `check_finite_xdna2.comp` (`sampled` and `full` modes) replacing CPU output `CLFLUSHOPT` + CPU watchdog loops while preserving Invariant #4 (NaN watchdog with clean in-place Vulkan fallback).
  - Checked kernel UAPI `/usr/include/drm/amdxdna_accel.h`: `amdxdna_drm_exec_cmd` does not expose an external `in_sync_handles` array (`ext`/`ext_flags` MBZ); per G21A's pivot rule, kept CPU timeline wait while banking GPU packing and GPU watchdog (which already eliminate >98.9% of CPU native overhead).
  - **Gemma 4 E2B 20-chunk WikiText-2 PPL (GPU pack + GPU watchdog):** **`185.8600 +/- 13.94056`** (1,260 NPU dispatches, 0 warnings — exact bit-for-bit match to v0.8.0 and CPU-pack baseline).
  - **Synthetic NaN injection (`GGML_XDNA_INJECT_NAN=1`):** Caught and cleanly fell back to Vulkan in both `sampled` (46/46 triggers, rc=0) and `full` (46/46 triggers, rc=0) modes.
- **G21B (Queue Depth 2 Sibling Pipelining):**
  - Added dual command/instruction slots (`MAX_QUEUE_SLOTS = 2`) with `submit_runtime_batch_slot` and `wait_slot` to [`crates/xdna-driver/src/gemm.rs`](../crates/xdna-driver/src/gemm.rs) and enabled depth-2 pipelining for matching-shape siblings (`ffn_gate`/`ffn_up`, `attn_k`/`attn_v`).
  - **500-burst alternating stress probe (`interop-bench --stress-depth2`, 1,000 dispatches at `M=512`):** **PASS** in `6.42 s`, `depth=1` `12.9827 ms` → `depth=2` `12.7716 ms` (**`-1.63%`** wait reduction), `c0 == c1` bit-exact, `cos = 0.999995663`, **0 TDRs**.
- **G21C (Full-Model Speedup, CPU Overhead Reduction, Auto-Routing, & WP-18 RADV Fix):**
  - **CPU native overhead reduced by `-98.94%` on Phi-4 14B (`2,702.8 ms → 28.75 ms`) and `-99.27%` on Qwen3-14B `Q8_0` (`4,745.4 ms → 34.65 ms`)**, smashing the ≥80% target.
  - **`Qwen3-14B Q8_0` prefill doubled (+105.24% `pp512`, +100.52% `pp2048`)** while drawing less PPT power (`27.9 W → 26.7 W`, **-52.3% J/token**).
  - **`Phi-4 14B Q4_K_M` (+50.49% `pp512`, +49.41% `pp2048`)** and **`Ornith-1.5-9B Q4_K_M` (+51.59% `pp512`, +52.13% `pp2048`)** both beat stock Vulkan decisively on `pp512` and `pp2048`.
  - **Small-model auto-routing (`GGML_XDNA_MIN_MODEL_ELEMS=2_500_000_000` in `auto` mode, overridden by `GGML_XDNA_FORCE=1`):** Gemma 4 E2B auto-bypasses cleanly (`pp512 +0.77%`, `pp2048 +0.40%`, `tg128 -0.06%`) and when forced with WP-21 beats stock Vulkan by **`+15.39%` `pp512`** and **`+15.55%` `pp2048`**.
  - **WP-18 RADV `ErrorDeviceLost` Root Cause & Fix:** Non-64-aligned tail batches (`M > 1`) in `llama-cli` multi-chunk prompts (`> 512` tokens) fell back to `mul_mat_vec_bfp16_xdna2.comp` across all 40 layers inside a single Vulkan command buffer submission, exceeding AMDGPU's 10s `comp_1.3.0` ring timeout. Fixed with 8-token-tiled `mul_mat_bfp16_xdna2.comp` + per-node Vulkan submit splitting for `M > 1` XDNA2-layout fallback `MUL_MAT` nodes. Verified **5/5 `Qwen3-14B Q8_0` multi-chunk `llama-cli` runs PASS** (~31s each, 0 `ErrorDeviceLost`, 0 ring resets).

## Wall-Time Split: CPU-Pack vs. WP-21 GPU-Pack + GPU-Watchdog (`pp2048`, 1 rep + warmup)

| Model | Mode | Total Native (ms) | CPU Pack (ms) | CPU Flush (ms) | CPU Watchdog (ms) | Scratch Sync (ms) | Binding (ms) | Total CPU Overhead (ms) | CPU Overhead Δ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Phi-4 14B `Q4_K_M`** | CPU-pack (d=1) | 11,774.4 | 1,341.4 | 857.1 | 417.4 | 60.98 | 23.37 | **2,702.81** | — |
| **Phi-4 14B `Q4_K_M`** | **WP-21 GPU-pack (d=2)** | **8,976.3** | **0.0** | **0.0** | **0.0** | **0.31** | 24.20 | **28.75** | **-98.94%** |
| **Qwen3-14B `Q8_0`** | CPU-pack (d=1) | 11,924.3 | 2,050.8 | 1,281.8 | 1,273.0 | 100.43 | 34.41 | **4,745.44** | — |
| **Qwen3-14B `Q8_0`** | **WP-21 GPU-pack (d=2)** | **8,188.6** | **0.0** | **0.0** | **0.0** | **0.36** | 30.96 | **34.65** | **-99.27%** |

## G21C Full-Model Prefill Comparison (WP-21 vs. Same-Build Stock Vulkan)

| Model | Catalog | Stock `pp512` | WP-21 `pp512` | `pp512` Δ | Stock `pp2048` | WP-21 `pp2048` | `pp2048` Δ | PPT Power (Stock → WP-21) | Warnings |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen3-14B `Q8_0`** | `bfp16-4x8-v4-m512` | 150.49 | **308.87** | **+105.24%** | 146.48 | **293.72** | **+100.52%** | 27.9W → 26.7W | 0 |
| **Ornith-1.5-9B `Q4_K_M`** | `q4v3-4x8-v4-m512` | 216.99 | **328.95** | **+51.59%** | 217.17 | **330.37** | **+52.13%** | 27.9W → 27.1W | 0 |
| **Phi-4 14B `Q4_K_M`** | `q4v3-4x8-v4-m512` | 131.68 | **198.17** | **+50.49%** | 127.67 | **190.76** | **+49.41%** | 30.6W → 26.9W | 0 |
| **Gemma 4 E2B `Q4_K_M`** | Forced `q4v3-4x8-v4-m512` | 1924.7 | **2221.0** | **+15.39%** | 1964.7 | **2270.3** | **+15.55%** | — | 0 |
| **Gemma 4 E2B `Q4_K_M`** | `auto` bypass | 1924.7 | 1939.5 | +0.77% | 1964.7 | 1972.5 | +0.40% | — (`tg128 -0.06%`) | 0 |
| **Qwen2.5-32B-Instruct `Q4_K_M`** *(Issue #3)* | `q4v3-4x8-v4-m512` | 57.98 | **82.03** | **+41.49%** | 57.18 | **93.24** | **+63.08%** | 31.4W → 27.3W (`pp2048` **-46.61%** J/tok) | 0 |
| **Gemma 4 E4B `Q4_K_M`** *(Issue #4, warmed `-r 3`)* | `q4v3-4x8-v4-m512` | 639.41 | **802.81** | **+25.56%** | 623.03 | **772.74** | **+24.03%** | 39.98W → 32.83W (`pp2048` **-33.23%** J/tok) | 0 |

### Full-Scale 32B Dense `Q4_K_M` Validation (`Qwen2.5-32B-Instruct`, Issue #3)

- **Build & Evidence:** `ggml-xdna` `1aa8f3e`, `llama.cpp` `38a69b8d7`, guarded same-build pair at `-b 512 -ub 512` (`~/.cache/ggml-xdna/benchmarks/qwen2.5-32b-wp21-1798044207/`, full tables in [`docs/benchmarks/qwen2.5-32b-instruct.md`](../docs/benchmarks/qwen2.5-32b-instruct.md#wp-21-retest-q4v3-4x8-v4-m512--gpu-packwatchdog--depth-2)).
- **Throughput & PPT Energy:** `pp512` `57.977 → 82.032 tok/s` (**`+41.49%`**, `0.5530 → 0.3299 J/tok`, **`-40.34%`**), `pp2048` `57.177 → 93.242 tok/s` (**`+63.08%`**, `0.5484 → 0.2928 J/tok`, **`-46.61%`**), `tg128` `2.056 → 2.036 tok/s` (**`-0.93%`**, `13.7377 → 13.7499 J/tok`, `+0.09%`).
- **PRIME & Memory Guards:** Model buffer size identical to stock (`18,508.35 MiB`); peak PRIME + reserves dropped from `15.540 GiB` (WP-10/11 v2) to **`14.026 GiB`** (`13.933 GiB` import window, **`-1.514 GiB` / `-9.74%`**); `min MemAvailable = 21,120,636 KiB` (`20.14 GiB`), `peak swap growth = 19,676 KiB` (`19.2 MiB`), `286` / `1,144` / `0` NPU dispatches (`pp512` / `pp2048` / `tg128`), `0` TDRs/fallbacks/reloads.
- **CPU Overhead Profile (`pp512`):** `223` bursts (`63` depth-2 sibling pairs, `286` projections), `0.000 ms` CPU packing, `0.000 ms` CPU flush, `0.000 ms` CPU watchdog, `24.444 ms` total CPU overhead vs. `2,960.877 ms` native time (`0.82%`).
- **Exact Greedy Parity (`512`-token WikiText-2 + 2 decode steps):** All `152,064` FP32 logits finite; exact greedy token match **`553, 21315, 75923`**; matched-input cosines **`0.999876612` / `0.999958197` / `0.999954224`**.

### Small-Model Cutoff Re-evaluation (`Gemma 4 E2B` & `Gemma 4 E4B`, Issue #4)

- **Build & Evidence:** `ggml-xdna` `069a326`, `llama.cpp` `38a69b8d7`, guarded same-build pairs at `-b 512 -ub 512` (`~/.cache/ggml-xdna/benchmarks/issue4-gemma-e2b-1798123705/`, `~/.cache/ggml-xdna/benchmarks/issue4-gemma-e4b-1798123742/`, `~/.cache/ggml-xdna/benchmarks/issue4-repeat-and-warm-1798123903/`; full tables in [`docs/benchmarks/gemma-4-e2b-it.md`](../docs/benchmarks/gemma-4-e2b-it.md#wp-21-retest-q4v3-4x8-v4-m512--gpu-packwatchdog--depth-2) and [`docs/benchmarks/gemma-4-e4b-it.md`](../docs/benchmarks/gemma-4-e4b-it.md#wp-21-retest-q4v3-4x8-v4-m512--gpu-packwatchdog--depth-2)).
- **Gemma 4 E2B (`1,302,331,392` eligible elements):** Cold `--telemetry --large` `pp2048` beat stock in both pairs (`+2.66%` / `+8.06%`, PPT energy **`-13.53%` / `-2.03%`**), `tg128` stayed within `-1.89%` (`+0.01%` / `-1.89%`), warmed `-r 3` beat stock on `pp512` (**`+14.76%`**) and `pp2048` (**`+9.06%`**), and WikiText-2 parity matched greedily (`691, 6984, 528`; cosines `0.999992140` / `0.999992676` / `0.999960806`). Legacy `xdna2-m256-4x8-bfp16` still regressed (`pp2048 -9.7%`, `tg128 -5.5%`).
- **Gemma 4 E4B (`2,815,426,560` eligible elements, already above `2.5B`):** Cold `--telemetry --large` `pp2048` beat stock decisively in both pairs (**`+22.96%` / `+24.36%`**, PPT energy **`-33.23%` / `-31.62%`**; `auto` `+25.32%` / `-36.51%`), `tg128` stayed within `-2.54%` / `-2.41%`, warmed `-r 3` beat stock on `pp512` (**`+25.56%`**) and `pp2048` (**`+24.03%`**), and WikiText-2 parity matched greedily (`691, 6984, 528`; cosines `0.999960665` / `0.999981476` / `0.999914113`).
- **Policy Update (`crates/ggml-xdna/src/native_prefill.rs`):** Lowered `DEFAULT_MIN_MODEL_ELEMS` from `2_500_000_000` to **`1_000_000_000` (1.0B)** when a WP-20/21 `v4-m512` catalog (`q4v3-4x8-v4-m512` / `bfp16-4x8-v4-m512`) and GPU pack are active, while keeping `LEGACY_MIN_MODEL_ELEMS = 2_500_000_000` when only legacy M256 catalogs or `GGML_XDNA_GPU_PACK=0` are used. Verified post-change `auto` on Gemma 4 E2B dispatches `38 / 152 / 0` NPU commands automatically (`pp2048` `2,004.308 tok/s`, `0.0140 J/tok`, `tg128` `25.123 tok/s`) without `GGML_XDNA_FORCE=1`.
