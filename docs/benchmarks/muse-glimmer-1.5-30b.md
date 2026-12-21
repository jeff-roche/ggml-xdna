---
title: Muse-Glimmer-1.5-30B
---

[Methodology and model index](https://github.com/jeff-roche/ggml-xdna/tree/main/docs/benchmarks) · [WP-10 measurements](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp10.md#g10c--full-model-verification)

- GGUF: `Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`Q4_K_M`, 19,246,235,712 bytes). A digest for the banked input is unavailable.
- Crossover evidence: WP-10/11, llama.cpp build `a80e7300c`. Local logs: `~/.cache/ggml-xdna/wp10-evidence/final-muse-*`.

## Crossover baseline

| Workload | Stock tok/s | Hybrid tok/s | Stock PPT J/token | Hybrid PPT J/token | Throughput Δ | PPT J/token Δ | Hybrid NPU commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 71.862 | 63.057 | 0.3835 | 0.3944 | -12.25% | +2.84% | 153 |
| `pp2048` | 72.334 | 83.151 | 0.3872 | 0.3086 | +14.95% | -20.30% | 612 |
| `tg128` | 2.129 | 2.005 | 13.0749 | 13.9097 | -5.82% | +6.38% | 0 |

| Mode | Peak PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | PRIME + reserves (GiB) | Configs / reloads / fallbacks / timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 18,951,521 | 24,218,204 | 0 | 0.000 | 0 / 0 / 0 / 0 |
| Hybrid | 18,962,665 | 21,863,384 | 0 | 12.573 | 1 / 0 / 0 / 0 |

Guards passed. All 612 `pp2048` commands used parametric shape admission without per-shape catalog entries. Hybrid was slower on `pp512` and `tg128`. The banked result does not report a three-step greedy-token comparison.
