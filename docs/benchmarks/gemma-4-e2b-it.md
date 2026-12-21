---
title: Gemma 4 E2B IT
---

[Methodology and model index](https://github.com/jeff-roche/ggml-xdna/tree/main/docs/benchmarks) · [WP-10 measurements](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp10.md#g10c--full-model-verification)

- GGUF: `gemma-4-E2B-it-Q4_K_M.gguf` (`Q4_K_M`, 3,106,738,272 bytes). A digest for the banked input is unavailable.
- Crossover evidence: WP-10/11, llama.cpp build `a80e7300c`. Local logs: `~/.cache/ggml-xdna/wp10-evidence/` (`selected-gemma-stock*`, `final-gemma-hybrid*`).

## Crossover baseline

| Workload | Stock tok/s | Hybrid tok/s | Stock PPT J/token | Hybrid PPT J/token | Throughput Δ | PPT J/token Δ | Hybrid NPU commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 677.457 | 439.698 | 0.0374 | 0.0519 | -35.10% | +38.77% | 38 |
| `pp2048` | 1,808.128 | 1,562.619 | 0.0163 | 0.0171 | -13.58% | +4.91% | 152 |
| `pp8192` | 1,637.496 | 1,441.748 | 0.0182 | 0.0194 | -11.95% | +6.59% | 608 |
| `tg128` | 25.657 | 23.782 | 1.1527 | 1.1772 | -7.31% | +2.13% | 0 |

| Mode | Peak PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | PRIME + reserves (GiB) | Configs / reloads / fallbacks / timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 2,018,740 | 34,915,740 | 0 | 0.000 | 0 / 0 / 0 / 0 |
| Hybrid | 3,504,840 | 33,382,552 | 0 | 1.358 | 1 / 0 / 0 / 0 |

Guards passed. WikiText-2 perplexity over 20 chunks was 186.3932 stock and 185.8600 hybrid; warm NPU-to-Vulkan handoff was 0.195387 ms. Stock was faster at every measured workload. The banked result does not report a three-step greedy-token comparison.
