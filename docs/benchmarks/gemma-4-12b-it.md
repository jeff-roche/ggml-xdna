---
title: Gemma 4 12B IT
---

[Dense crossover matrix](../../dense-matrix/) · [MoE & MXFP4 benchmarks](../../moe-and-mxfp4/)

## WP-23 native `MXFP4_XDNA2` (`mxfp4-4x8-v4-m512`)

- Source: [WP-23 report](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp23.md) — `gemma-4-12b-it-mxfp4.gguf` (`6.16 GiB`, `hidden = 3840`), auto-selected `mxfp4-4x8-v4-m512`, `DEFAULT` NPU power mode (`xdna-ctl bench --compare --energy --trace`).

| Workload | Stock tok/s | Hybrid tok/s | Throughput Δ | Stock PPT J/token | Hybrid PPT J/token | Energy Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 216.51 | **249.68** | **+15.32%** | 0.1293 | **0.1122** | **-13.24%** |
| `pp2048` | 201.27 | **229.94** | **+14.24%** | 0.1391 | **0.1218** | **-12.46%** |
| `tg128` | 10.80 | 10.39 | -3.77% | 2.5932 | 2.6936 | +3.87% |

Peak PRIME + reserves: `3.846 GiB` (peak PSS `6.359 GiB`, `0` warnings/fallbacks/TDRs). 1,024-token prompt + 2-step greedy decode parity: **3/3 exact greedy match** (`236773, 8561, 236773`, cosines `0.999881 / 0.992635 / 0.996348`, `284` NPU dispatches). Note: `hidden = 3840` (`3840 % 512 == 256`) unlocks additional projections under WP-25 `mxfp4-dual4x4-v4-m512` (`n_align = 256`).

<details>
<summary>Historical v0.8.0 (WP-11) Q4_K_M banked baseline</summary>

- GGUF: `gemma-4-12b-it-Q4_K_M.gguf` from `unsloth/gemma-4-12b-it-GGUF` (`Q4_K_M`, 7,121,861,440 bytes); SHA-256 `0a270ec9fe6b34f4a0d33992b484ebc4766ab76b51d4ae8c457e4c42`.
- Crossover evidence: WP-11, llama.cpp build `a80e7300c`.

## Crossover baseline

| Workload | Stock tok/s | Hybrid tok/s | Stock PPT J/token | Hybrid PPT J/token | Throughput Δ | PPT J/token Δ | Hybrid NPU commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 149.229 | 127.486 | 0.2545 | 0.2611 | -14.57% | +2.59% | 142 |
| `pp2048` | 154.147 | 153.616 | 0.3089 | 0.2324 | -0.34% | -24.77% | 568 |
| `tg128` | 5.369 | 5.003 | 6.9515 | 6.9772 | -6.82% | +0.37% | 0 |

| Mode | Peak PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | PRIME + reserves (GiB) | Configs / reloads / fallbacks / timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 7,140,894 | 33,560,556 | 4 | 0.000 | 0 / 0 / 0 / 0 |
| Hybrid | 7,182,946 | 29,299,040 | 0 | 4.417 | 1 / 0 / 0 / 0 |

Guards passed. Of 285 Q4_K tensors (5,812,715,520 payload bytes), 144 were eligible for placement and 142 ran on the NPU during `pp512`. WikiText-2 logits were finite, but greedy sequences differed: stock `532, 691, 6984`, hybrid `691, 6984, 657`. With stock tokens fed back to both arms, the decode argmaxes agreed. Matched-input cosine: `0.999637061`, `0.999550090`, `0.999733316`.

</details>
