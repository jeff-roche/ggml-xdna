---
title: Phi-4 14B
---

[Methodology and model index](https://github.com/jeff-roche/ggml-xdna/tree/main/docs/benchmarks)

- GGUF: `phi-4-Q4_K_M.gguf` from `bartowski/phi-4-GGUF` (`Q4_K_M`, 9,053,114,816 bytes); SHA-256 `009aba717c09d4a35890c7d35eb59d54e1dba884c7c526e7197d9c13ab5911d9`.
- Crossover evidence: WP-12 square-reshape fix, llama.cpp build `a80e7300c`. Local logs: `~/.cache/ggml-xdna/wp12-evidence/phi-final-*`.

## Crossover baseline

| Workload | Stock tok/s | Hybrid tok/s | Stock PPT J/token | Hybrid PPT J/token | Throughput Δ | PPT J/token Δ | Hybrid NPU commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 126.519 | 112.478 | 0.3288 | 0.2737 | -11.10% | -16.76% | 99 |
| `pp2048` | 129.039 | 133.684 | 0.3606 | 0.2337 | +3.60% | -35.19% | 396 |
| `tg128` | 4.445 | 4.149 | 7.9934 | 7.7655 | -6.66% | -2.85% | 0 |

| Mode | Peak PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | PRIME + reserves (GiB) | Configs / reloads / fallbacks / timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 8,925,321 | 31,689,068 | 0 | 0.000 | 0 / 0 / 0 / 0 |
| Hybrid | 8,963,531 | 27,013,848 | 0 | 6.246 | 1 / 0 / 0 / 0 |

Guards passed. Of 101 Q4_K tensors (6,039,797,760 payload bytes), 100 were placed. The fix admitted all 40 square attention output projections, increasing `pp512` NPU calls from 59 to 99. The last layer's fused gate/up projection used `M=1` on Vulkan. The earlier WP-11 baseline lost 25.75% at `pp2048`; the baseline above uses the corrected build.

WikiText-2 logits were finite; both modes selected `1461, 439, 330`. Matched-input cosine: `0.999969599`, `0.999979858`, `0.999986018`.

## WP-20 / WP-21 retest (`q4v3-4x8-v4-m512` + GPU pack/watchdog + depth 2)

- Sources: [WP-20 report](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp20.md) (`~/.cache/ggml-xdna/wp20-evidence/`) and [WP-21 report](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp21.md) (`~/.cache/ggml-xdna/wp21-evidence/`), same-build stock Vulkan vs. hybrid on AMD Ryzen AI 7 PRO 350 / Radeon 860M (`-b 512 -ub 512`, `TURBO (4)`).

| Phase | Workload | Stock tok/s | Hybrid tok/s | Throughput Δ | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| WP-20 (`q4v3-4x8-v4-m512`) | `pp512` | 125.5 | 173.6 | +38.32% | Peak PRIME **5.557 GiB** (-11.0% vs. v2), 0 warnings |
| WP-20 (`q4v3-4x8-v4-m512`) | `pp2048` | 124.5 | 167.9 | +34.90% | 0 warnings |
| WP-20 (`q4v3-4x8-v4-m512`) | `tg128` | 4.495 | 4.446 | **-1.09%** | Decode PPT 27.9W → 27.9W (+1.16% J/tok) |
| WP-21 (+ GPU pack/watchdog + d=2) | `pp512` | 131.68 | **198.17** | **+50.49%** | CPU native overhead **-98.94%** (2,702.8 ms → 28.75 ms) |
| WP-21 (+ GPU pack/watchdog + d=2) | `pp2048` | 127.67 | **190.76** | **+49.41%** | PPT power 30.6W → 26.9W, 0 warnings |
