---
title: Devstral Small 2 24B Instruct (2512)
---

[Dense crossover matrix](../../dense-matrix/) · [MoE & MXFP4 benchmarks](../../moe-and-mxfp4/)

## WP-23 native `MXFP4_XDNA2` (`mxfp4-4x8-v4-m512`)

- Source: [WP-23 report](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp23.md) — `devstral-small-2-mxfp4.gguf` (`11.84 GiB`, `hidden = 5120`), auto-selected `mxfp4-4x8-v4-m512`, `DEFAULT` NPU power mode (`xdna-ctl bench --compare --energy --trace`).

| Workload | Stock tok/s | Hybrid tok/s | Throughput Δ | Stock PPT J/token | Hybrid PPT J/token | Energy Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 113.41 | **203.59** | **+79.52%** | 0.2741 | **0.1348** | **-50.82%** |
| `pp2048` | 106.89 | **197.67** | **+84.92%** | 0.2711 | **0.1397** | **-48.44%** |
| `tg128` | 5.89 | 5.17 | -12.16%* | 4.7580 | 5.4113 | +13.73% |

*\*Back-to-back `pp2048 → tg128` P-state MCLK ramp artifact (`1000 → 2800 MHz`); isolated steady-state `MCLK = 2800 MHz` decode (`tg16`: `5.38` vs. `5.42 tok/s`, `-0.74%`; `GGML_VK_PERF_LOGGER`: `168.91` vs. `166.57 ms`, `-1.4%`) matches stock.*

Peak PRIME + reserves: `11.145 GiB` (peak PSS `11.969 GiB`, `0` warnings/fallbacks/TDRs). Rectangular `GGML_OP_RESHAPE` admission covers **277/277** eligible projections per pass including `4096×5120` `attn_output`. 1,024-token prompt + 2-step greedy decode parity: **3/3 exact greedy match** (`1046, 4925, 1261`, cosines `0.999872 / 0.999950 / 0.999915`, `394` NPU dispatches).

<details>
<summary>Historical v0.8.0 (WP-11) Q4_K_M banked baseline</summary>

- GGUF: `Devstral-Small-2-24B-Instruct-2512-Q4_K_M.gguf` from `unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF` (`Q4_K_M`, 14,334,446,752 bytes); SHA-256 `d14ba9edee1bb4c4996a726deb81e49ae81800a3216f0774634238c380aee496`.
- Crossover evidence: WP-11, llama.cpp build `a80e7300c`.

## Crossover baseline

| Workload | Stock tok/s | Hybrid tok/s | Stock PPT J/token | Hybrid PPT J/token | Throughput Δ | PPT J/token Δ | Hybrid NPU commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 78.735 | 74.106 | 0.4820 | 0.4009 | -5.88% | -16.83% | 138 |
| `pp2048` | 80.353 | 87.168 | 0.5088 | 0.3413 | +8.48% | -32.92% | 552 |
| `tg128` | 2.728 | 2.538 | 11.6679 | 12.4144 | -6.96% | +6.40% | 0 |

| Mode | Peak PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | PRIME + reserves (GiB) | Configs / reloads / fallbacks / timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 14,120,836 | 26,304,220 | 97,744 | 0.000 | 0 / 0 / 0 / 0 |
| Hybrid | 14,524,817 | 21,645,556 | 3,212 | 10.888 | 1 / 0 / 0 / 0 |

Guards passed. Of 241 Q4_K tensors (10,935,336,960 payload bytes), 180 were eligible for placement and 138 ran on the NPU during `pp512`. WikiText-2 logits were finite; both modes selected `1531, 15011, 1486`. Initial stock telemetry and parity attempts failed on truncated multibyte text in diagnostics; the completed attempts used a reader that tolerates invalid UTF-8.

### WP-12 regression run

The separate `pp2048` pair was 78.818 / 83.603 tok/s (+6.07%) and 0.4953 / 0.3447 PPT J/token (-30.41%). It retained 552 NPU commands and a 10.888 GiB PRIME peak including reserves. The site matrix uses the WP-11 three-workload pair above.

</details>
