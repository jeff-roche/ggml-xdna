# WP-22 Verification Report: Concurrent GPU + NPU Prefill Co-Execution (G22A Contention & Stop/Go Gate)

- **Date:** 2026-12-23
- **Host:** AMD Ryzen AI 7 PRO 350 (Krackan Point, 38 GiB unified RAM), Radeon 860M (RADV `KRACKAN1`, 8 CUs, 128-bit LPDDR5X ~40.6 GB/s), XDNA 2 4×8 NPU (`/dev/accel/accel0`), package PPT ~34 W, power mode `TURBO (4)` (read-only).

## Executive Summary & G22A Stop/Go Decision

- **Gate G22A Result: HARD STOP on 8-CU Krackan Point (G22B/G22C Deferred to Strix Point / Strix Halo).**
- After WP-19, WP-20, and WP-21, the 4×8 XDNA 2 NPU delivers **9.28 TOPS (`Q4_XDNA2` v3)** and **12.04 TOPS (`BFP16_XDNA2` `Q8_0`)** — **2.3× to 3.0× faster** than the 8-CU Radeon 860M's `4.06 TFLOPS` `ggml-vulkan` `mul_mmq` kernel.
- Running `ggml-vulkan` `mul_mmq` (`Q4_K`, `M=512`) simultaneously with the XDNA 2 NPU saturates the Krackan Point ~34 W package PPT budget and 40.6 GB/s LPDDR5X memory bus:
  - Radeon 860M shader clock (`sclk`) throttles from `~2900 MHz` down to **`1640 MHz`** (`q4v3` concurrent) and **`1527 MHz`** (`bfp16` concurrent).
  - GPU `mul_mmq` slows down by **`+53.7%`** (`4.06 → 2.79 TFLOPS`) alongside `q4v3` and **`+133.9%`** (`3.94 → 2.17 TFLOPS`) alongside `bfp16`, while NPU throughput drops **`-5.6%`** (`9.28 → 8.76 TOPS`) and **`-6.3%`** (`12.04 → 11.28 TOPS`).
  - **50/50 sibling co-execution (`ffn_gate` on NPU ‖ `ffn_up` on GPU)** achieves **`0.569×`** (`q4v3`) and **`0.280×`** (`bfp16`) relative to sequential NPU execution — strictly slower because the GPU sibling takes `34.5–54.1 ms` while the NPU finishes BOTH siblings sequentially in `15.2–19.7 ms`.
  - **Theoretical proportional N-split ceiling** achieves **`1.244×`** (`q4v3`, below the `1.25×` go bar) and **`1.117×`** (`bfp16`, below the `1.15×` hard-stop threshold).
- Per WP-22's G22A stop/pivot rule, we **stop before G22B/G22C on Krackan Point**, keep Path A sequential execution (WP-19 + WP-20 + WP-21) as the proven optimal policy for low-TDP 8-CU APUs, and retain both the `interop-bench --concurrent-bench` harness and `GemmKernel::{submit_runtime_batch_slot, wait_slot}` async submission primitives for future Strix Point / Strix Halo evaluation.

## G22A Measured Contention, Clock Scaling, & Power Table (`M = 512`)

Measured by pairing `ggml-vulkan` `test-backend-ops perf` (`MUL_MAT`, `Q4_K`, `4096×14336 M=512`, `60.13 GFLOP`, scaled linearly to `5120×17408 M=512`, `91.27 GFLOP`) concurrently against XDNA 2 NPU 4×8 v4 depth-2 bursts (`5120×5120` + `5120×17408` `M=512`, 450 bursts).

| Metric | `q4v3-4x8-v4-m512` ‖ Vulkan `mul_mmq Q4_K` | `bfp16-4x8-v4-m512` ‖ Vulkan `mul_mmq Q4_K` |
| :--- | ---: | ---: |
| **Isolated GPU `mul_mmq`** (`4096×14336` / scaled `5120×17408`) | `14.80 ms` (`4.06 TFLOPS`) / `22.47 ms` | `15.25 ms` (`3.94 TFLOPS`) / `23.15 ms` |
| **Concurrent GPU `mul_mmq`** (slowdown vs. isolated) | `22.75 ms` (`2.79 TFLOPS`, **+53.7%**) / `34.54 ms` | `35.66 ms` (`2.17 TFLOPS`, **+133.9%**) / `54.13 ms` |
| **Isolated NPU** (`5120×17408 M=512`) | `9.83 ms` (**9.28 TOPS**) | `7.58 ms` (**12.04 TOPS**) |
| **Concurrent NPU** (slowdown vs. isolated) | `10.42 ms` (**8.76 TOPS**, **+6.0%**) | `8.09 ms` (**11.28 TOPS**, **+6.7%**) |
| **Concurrent PPT Power / GPU `sclk`** | **34.8 W** / **1640 MHz** (down from ~2900 MHz) | **33.7 W** / **1527 MHz** (down from ~2900 MHz) |
| **NPU Clocks (Isolated → Concurrent)** | MP-NPU `1243 → 1261 MHz`, H-Clk `1776 → 1801 MHz` | MP-NPU `1243 → 1261 MHz`, H-Clk `1776 → 1801 MHz` |
| **2× `5120×17408` Sequential NPU** | `19.66 ms` (9.28 TOPS) | `15.16 ms` (12.04 TOPS) |
| **50/50 Sibling (`1 GPU ‖ 1 NPU`)** | `34.54 ms` (**0.569×** vs. `max(GPU, NPU)`) | `54.13 ms` (**0.280×** vs. `max(GPU, NPU)`) |
| **Proportional N-Split Theoretical Ceiling** | `11.55 TOPS` (**1.244×** vs. `max(GPU, NPU)`) | `13.45 TOPS` (**1.117×** vs. `max(GPU, NPU)`) |
| **G22A Gate Verdict (`>= 1.25×` go, `< 1.15×` hard stop)** | **FAIL / STOP** (`0.569×` sibling, `1.244×` ceiling) | **HARD STOP** (`0.280×` sibling, `1.117×` ceiling) |

## Hardware-Class Policy Recommendations

| Hardware Class | iGPU vs. NPU Compute Ratio | Shared PPT & Memory Headroom | Recommended Prefill Policy |
| :--- | :--- | :--- | :--- |
| **Krackan Point** (Radeon 860M, 8 CUs, 28–35 W, 128-bit LPDDR5X) | GPU `~4.0 TFLOPS` vs. NPU `9.3–12.0 TOPS` (**NPU 2.3–3.0× faster**) | Tight (34 W PPT throttles GPU to ~1.5–1.6 GHz; 40.6 GB/s RAM) | **Path A Sequential (WP-19–21):** Highest throughput (**+50% to +105%** vs. stock) AND lowest energy (**-36% to -52% J/token**). |
| **Strix Point** (Radeon 890M, 16 CUs, 45–65 W, 128-bit LPDDR5X) | GPU `~8–9 TFLOPS` vs. NPU `9.3–12.0 TOPS` (**~1:1 parity**) | Moderate (higher PPT allows closer to full clocks; watch LPDDR5X) | Re-run **G22A**; if `>= 1.25×`, enable **G22B 50/50 sibling co-execution** (`GGML_XDNA_MODE=throughput`) alongside sequential (`efficiency`). |
| **Strix Halo** (Radeon 8060S, 40 CUs, 70–120 W, 256-bit LPDDR5X 256 GB/s) | GPU `~20+ TFLOPS` vs. NPU `9.3–12.0 TOPS` (**GPU ~2× faster**) | High (120 W PPT + 6× LPDDR5X bandwidth eliminates throttling) | Re-run **G22A**; pursue **G22B sibling + G22C proportional N-split** (~65–70% GPU / ~30–35% NPU) as the only path to beat stock GPU-only. |
