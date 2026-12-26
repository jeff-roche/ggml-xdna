---
title: Qwen3.8-27B
---

[Methodology and model index](https://github.com/jeff-roche/ggml-xdna/tree/main/docs/benchmarks) · [WP-10 measurements](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp10.md#g10c--full-model-verification)

- GGUF: `Qwen3.8-27B-UD-Q4_K_M.gguf` (`UD-Q4_K_M`, 16,564,259,744 bytes). A digest for the banked input is unavailable.
- Crossover evidence: WP-10/11, llama.cpp build `a80e7300c`. Local logs: `~/.cache/ggml-xdna/wp10-evidence/final-qwen27-*`.

## Crossover baseline

| Workload | Stock tok/s | Hybrid tok/s | Stock PPT J/token | Hybrid PPT J/token | Throughput Δ | PPT J/token Δ | Hybrid NPU commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 66.218 | 62.273 | 0.4173 | 0.4370 | -5.96% | +4.72% | 68 |
| `pp2048` | 68.805 | 68.829 | 0.4070 | 0.4060 | +0.03% | -0.25% | 272 |
| `tg128` | 2.352 | 2.305 | 11.8241 | 12.0896 | -2.00% | +2.25% | 0 |

| Mode | Peak PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | PRIME + reserves (GiB) | Configs / reloads / fallbacks / timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 15,244,032 | 26,535,408 | 87,768 | 0.000 | 0 / 0 / 0 / 0 |
| Hybrid | 16,413,658 | 26,176,432 | 0 | 3.095 | 1 / 0 / 0 / 0 |

Guards passed. Both `pp2048` results were effectively tied in the single timed pair. The result applies to this Unsloth Dynamic quantization, whose tensor mix differs from a standard `Q4_K_M` GGUF. The banked result does not report a three-step greedy-token comparison.

## WP-20 retest (`q4v3-4x8-v4-m512`)

- Source: [WP-20 report](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp20.md) (`~/.cache/ggml-xdna/wp20-evidence/`), same-build stock Vulkan vs. hybrid on AMD Ryzen AI 7 PRO 350 / Radeon 860M (`-b 512 -ub 512`, `TURBO (4)`).
- Compact `Q4_XDNA2` v3 cut peak PRIME from `3.095` to **`2.751 GiB`** (`-10.4%`) and brought `tg128` to **`2.423 vs. 2.442 tok/s` (`-0.79%`, `+0.40%` J/tok, 27.9W → 27.7W)** with `0` warnings. Because `UD-Q4_K_M` keeps most projections in non-`Q4_K` quantizations on Vulkan, `pp512` (`69.6 → 67.4 tok/s`, `-3.22%`) and `pp2048` (`69.9 → 67.8 tok/s`, `-2.94%`) remained near parity.

## WP-23 native `MXFP4_XDNA2` (`mxfp4-4x8-v4-m512`)

- Source: [WP-23 report](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp23.md) — `Qwen3.8-27B-MXFP4.gguf` (`15.74 GiB`, hybrid SSM/attention), auto-selected `mxfp4-4x8-v4-m512`, `DEFAULT` NPU power mode (`xdna-ctl bench --compare --energy --trace`).

| Workload | Stock tok/s | Hybrid tok/s | Throughput Δ | Stock PPT J/token | Hybrid PPT J/token | Energy Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 91.98 | **118.16** | **+28.46%** | 0.3051 | **0.2361** | **-22.62%** |
| `pp2048` | 91.26 | **138.86** | **+52.16%** | 0.3068 | **0.2010** | **-34.51%** |
| `tg128` | 4.62 | 4.26 | -7.94% | 6.0538 | 6.5704 | +8.53% |

Peak PRIME + reserves: `11.793 GiB` (peak PSS `15.853 GiB`, `0` warnings/fallbacks/TDRs). 1,024-token prompt + 2-step greedy decode parity: **3/3 exact greedy match** (`13094, 45309, 321`, cosines `0.905257 / 0.996120 / 0.998729`, `666` NPU dispatches).
