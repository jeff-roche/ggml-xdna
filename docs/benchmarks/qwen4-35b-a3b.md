---
title: Qwen4-35B-A3B (UD-Q4_K_XL, WP-24 Subspace MoE Hybrid)
---

[Dense crossover matrix](../../dense-matrix/) · [MoE & MXFP4 benchmarks](../../moe-and-mxfp4/)

- **Model:** `Qwen4-35B-A3B-UD-Q4_K_XL` (`33.74 GiB`, `56.38 B` total incl. `20.5 B` PLE + MTP, `3.32 B` active)
- **Host:** AMD Ryzen AI 7 PRO 350 (Krackan Point, 8-CU Radeon 860M, 4×8 XDNA 2 NPU, 80 GB unified RAM, `DEFAULT` NPU power mode)
- **Auto-Selected Catalog:** `bfp16-4x8-v4-m512` (zero environment flags)
- **Peak PRIME Window:** `2.171 GiB` mapped (`2.265 GiB` incl. reserves / `18.000 GiB` ceiling, `0` BO evictions)
- **Warnings / Fallbacks / Errors:** `0 / 0 / 0`

## Same-Build Stock Vulkan vs. WP-24 Hybrid (`xdna-ctl bench --compare --energy -r 2`)

### Cold STAPM Window (36–44 W)

| Workload | Stock tok/s | Hybrid tok/s | Throughput Δ | Stock PPT J/tok | Hybrid PPT J/tok | Energy Δ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 319.61 | **339.03** | **+6.07%** | 0.1315 | **0.1204** | **-8.46%** |
| `pp2048` | 311.75 | **329.80** | **+5.79%** | 0.1409 | **0.1097** | **-22.18%** |
| `tg128` | 18.85 | **19.22** | **+1.98%** | 1.9328 | **1.8753** | **-2.98%** |

### Sustained 28 W STAPM Window (Deferred GPU Watchdog)

| Workload | Stock tok/s | Hybrid tok/s | Throughput Δ | Stock PPT J/tok | Hybrid PPT J/tok | Energy Δ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 307.62 | **316.73** | **+2.96%** | 0.1008 | **0.0921** | **-8.63%** |
| `pp2048` | 303.19 | **308.50** | **+1.75%** | 0.1010 | **0.0925** | **-8.47%** |
| `tg128` | 18.80 | **19.01** | **+1.11%** | 1.5997 | **1.4734** | **-7.89%** |

## Numerical Parity (`logit_probe`, 512-Token Prefill + 2 Greedy Decode Steps)

| Step | Stock Greedy Token | Hybrid Greedy Token | Exact Match | Full-Vocab Cosine |
| :--- | ---: | ---: | :---: | ---: |
| Step 0 (prefill) | `79046` | `79046` | Yes | `0.996480` |
| Step 1 (decode) | `2424` | `2424` | Yes | `0.992104` |
| Step 2 (decode) | `86569` | `86569` | Yes | `0.994839` |

---

## WP-25 Addendum: Dual-`4×4` Split-Broadcast (`bfp16-dual4x4-v4-m512`) & Spatial Sibling Co-Dispatch

* **Auto-Selected Catalog:** `bfp16-dual4x4-v4-m512` (zero env flags, `8`-channel activation DMA)
* **Peak PRIME Window:** `1.428 GiB` (`1,533,542,400 B` / `18.000 GiB` ceiling, `0` evictions, `0` warnings/fallbacks)
* **Mode 2 Spatial Sibling Co-Dispatch (`EXEC_CMD` Reduction):**
  * All `98` narrow `2048×512` projections per pass (`40× ffn_gate_shexp + 40× ffn_up_shexp` + GQA KV pairs) fuse into **49 Mode 2 spatial co-dispatch `EXEC_CMD`s** (`98 → 49`), cutting total NPU `EXEC_CMD`s per forward pass from **`178` (WP-24 `4×8`) → `129` (WP-25 Dual-`4×4`, `-27.5%`)**.

### Steady-State Head-to-Head: Stock vs. WP-24 (`4×8`) vs. WP-25 (`Dual-4×4`) (`-r 2`)

| Workload | Stock Vulkan (t/s) | WP-24 `4×8` (t/s) | WP-25 `Dual-4×4` (t/s) | Dual-`4×4` vs. Stock | Dual-`4×4` vs. `4×8` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 302.46 | 315.59 | **315.95** | **+4.46%** | +0.11% |
| `pp2048` | 300.01 | 305.19 | **309.52** | **+3.17%** | **+1.42%** |

### WP-25 Energy A/B (`xdna-ctl bench --compare --energy -r 2`, Stock 30.5–31.6 W vs. Hybrid 27.9–28.0 W)

| Workload | Stock tok/s | Hybrid tok/s | Throughput Δ | Stock PPT J/tok | Hybrid PPT J/tok | Energy Δ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 311.53 | 308.07 | -1.11% | 0.1013 | **0.0906** | **-10.56%** |
| `pp2048` | 304.75 | 303.18 | -0.52% | 0.1002 | **0.0924** | **-7.73%** |
| `tg128` | 18.72 | 18.47 | -1.35% | 1.5668 | **1.5156** | **-3.27%** |

### Gate G25D Low-`M` Speculative Verification (`MTP` / `Tree-DFlash2`)

| Batch (`-ub`) | Stock tok/s | Hybrid Dual-`4×4` tok/s | Throughput Δ | Stock PPT J/tok | Hybrid PPT J/tok | Energy Δ | Default Routing |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `M = 64` (`-ub 64`) | 137.06 | 136.37 | -0.51% | 0.2043 | **0.2038** | **-0.24%** | Vulkan (`GGML_XDNA_MIN_TOKENS=64` opts in) |
| `M = 128` (`-ub 128`) | 181.18 | **200.76** | **+10.81%** | 0.1554 | **0.1400** | **-9.88%** | **XDNA 2 (auto default `M >= 128`)** |
| `M = 256` (`-ub 256`) | 261.92 | **265.25** | **+1.27%** | 0.1070 | **0.1052** | **-1.68%** | **XDNA 2 (auto)** |

### WP-25 Numerical Parity (`bfp16-dual4x4-v4-m512`, 512-Token Prefill + 2 Greedy Decode Steps)

| Step | Stock Greedy Token | Hybrid Greedy Token | Exact Match | Full-Vocab Cosine |
| :--- | ---: | ---: | :---: | ---: |
| Step 0 (prefill) | `79046` | `79046` | Yes | `0.995062` |
| Step 1 (decode) | `2424` | `2424` | Yes | `0.994185` |
| Step 2 (decode) | `86569` | `86569` | Yes | `0.993463` |
