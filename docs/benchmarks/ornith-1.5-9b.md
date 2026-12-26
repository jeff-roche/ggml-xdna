---
title: Ornith-1.5-9B
---

[Dense crossover matrix](../../dense-matrix/) · [MoE & MXFP4 benchmarks](../../moe-and-mxfp4/)

## v0.9.0 results (`Q4_K_M`, `q4v3-4x8-v4-m512`)

- Sources: [WP-20 report](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp20.md) and [WP-21 report](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp21.md), same-build stock Vulkan vs. hybrid on AMD Ryzen AI 7 PRO 350 / Radeon 860M (`RADV KRACKAN1`, `-b 512 -ub 512`, `TURBO (4)`).
- Auto-selected catalog: `q4v3-4x8-v4-m512` (compact `Q4_XDNA2` v3, `4.500 bpw`, `0%` byte overhead vs. GGUF `Q4_K`).
- Peak PRIME + reserves: `3.442 GiB` (`0` warnings, `0` fallbacks, `0` TDRs).

| Phase | Workload | Stock tok/s | Hybrid tok/s | Throughput Δ | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| WP-21 (+ GPU pack/watchdog + d=2) | `pp512` | 216.99 | **328.95** | **+51.59%** | PPT power 27.9W → 27.1W, 0 warnings |
| WP-21 (+ GPU pack/watchdog + d=2) | `pp2048` | 217.17 | **330.37** | **+52.13%** | PPT power 27.9W → 27.1W, 0 warnings |
| WP-20 (`q4v3-4x8-v4-m512`) | `pp512` | 220.2 | **285.1** | +29.47% | Peak PRIME **3.442 GiB**, 0 warnings |
| WP-20 (`q4v3-4x8-v4-m512`) | `pp2048` | 217.7 | **286.2** | +31.46% | 0 warnings |
| WP-20 (`q4v3-4x8-v4-m512`) | `tg128` | 7.437 | **7.239** | **-2.66%** | Decode PPT 33.0W → 34.8W (+8.15% J/tok) |

<details>
<summary>WP-20 Stage 1 diagnostic (Q4_XDNA2 v2, 5.00 bpw)</summary>

Before compact `Q4_XDNA2` v3 (`4.500 bpw`), the shader-only optimization on `Q4_XDNA2` v2 (`5.00 bpw`) achieved `6.838` vs. `7.455 tok/s` (`-8.28%`) on `tg128`. Moving to `Q4_XDNA2` v3 closed the LPDDR5X decode bandwidth gap from `-8.28%` down to `-2.66%`.

</details>
