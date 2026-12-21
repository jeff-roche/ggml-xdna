---
title: Qwen2.5-32B-Instruct
---

[Methodology and model index](https://github.com/jeff-roche/ggml-xdna/tree/main/docs/benchmarks) · [WP-10 measurements](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp10.md#g10c--full-model-verification)

- GGUF: `Qwen2.5-32B-Instruct-Q4_K_M.gguf` (`Q4_K_M`, 19,851,336,576 bytes). A digest for the banked input is unavailable.
- Crossover evidence: WP-10/11, llama.cpp build `a80e7300c`. Local logs: `~/.cache/ggml-xdna/wp10-evidence/` (`selected-qwen32-stock*`, `final-qwen32-hybrid*`).

## Crossover baseline

| Workload | Stock tok/s | Hybrid tok/s | Stock PPT J/token | Hybrid PPT J/token | Throughput Δ | PPT J/token Δ | Hybrid NPU commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 54.259 | 51.588 | 0.5153 | 0.4931 | -4.92% | -4.31% | 222 |
| `pp2048` | 54.809 | 61.186 | 0.5140 | 0.4290 | +11.63% | -16.54% | 888 |
| `tg128` | 1.974 | 1.820 | 14.1291 | 15.3308 | -7.80% | +8.51% | 0 |

| Mode | Peak PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | PRIME + reserves (GiB) | Configs / reloads / fallbacks / timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 18,212,298 | 22,278,576 | 835,572 | 0.000 | 0 / 0 / 0 / 0 |
| Hybrid | 20,348,959 | 18,307,960 | 489,640 | 15.540 | 1 / 0 / 0 / 0 |

Guards passed. Hybrid accelerated `pp2048` and reduced PPT energy, while `pp512` and decode were slower. The banked result does not report a three-step greedy-token comparison.
