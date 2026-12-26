---
title: Qwen3-14B
---

[Dense crossover matrix](../../dense-matrix/) · [MoE & MXFP4 benchmarks](../../moe-and-mxfp4/)

## v0.9.0 retest (`Q8_0`, `bfp16-4x8-v4-m512`)

- Sources: [WP-21 report](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp21.md), same-build stock Vulkan vs. hybrid on AMD Ryzen AI 7 PRO 350 / Radeon 860M (`RADV KRACKAN1`, `-b 512 -ub 512`, `TURBO (4)`).
- Auto-selected catalog: `bfp16-4x8-v4-m512` (four-channel row-sliced `ACT_ABI_V4`, GPU activation packing + GPU NaN watchdog, queue depth 2).
- Peak PRIME + reserves: `13.797 GiB` (`0` warnings, `0` fallbacks, `0` TDRs).

| Workload | Stock tok/s | Hybrid tok/s | Throughput Δ | PPT Power (Stock → Hybrid) | PPT J/token Δ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 150.49 | **308.87** | **+105.24%** | 27.9W → 26.7W | — |
| `pp2048` | 146.48 | **293.72** | **+100.52%** | 27.9W → 26.7W | **-52.3%** |

- **CPU native overhead (`pp2048`):** Reduced by **`-99.27%`** (`4,745.44 ms` CPU-pack d=1 → `34.65 ms` GPU-pack d=2; total native time `11,924.3 ms → 8,188.6 ms`, CPU pack/flush/watchdog all `0.0 ms`, scratch sync `100.43 ms → 0.36 ms`).
- **Multi-chunk stability (`llama-cli`, `> 512` tokens):** Resolved WP-18 RADV `ErrorDeviceLost` ring timeouts with 8-token-tiled `mul_mat_bfp16_xdna2.comp` + per-node Vulkan submit splitting for `M > 1` fallback nodes; verified **5/5** multi-chunk runs passing (~31 s each, `0` ring resets).

<details>
<summary>Historical v0.8.0 (WP-13) Q4_K_M banked baseline</summary>

- GGUF: [`Qwen_Qwen3-14B-Q4_K_M.gguf`](https://huggingface.co/bartowski/Qwen_Qwen3-14B-GGUF/blob/bd080f768a6401c2d5a7fa53a2e50cd8218a9ce2/Qwen_Qwen3-14B-Q4_K_M.gguf) (`Q4_K_M`, 9,001,753,632 bytes); SHA-256 `915913e22399475dbe6c968ac014d9f1fbe08975e489279aede9d5c7b2c98eb6`.
- Crossover evidence: WP-13, llama.cpp build `b6c1ac264`.

## Crossover baseline

| Workload | Stock tok/s | Hybrid tok/s | Stock PPT J/token | Hybrid PPT J/token | Throughput Δ | PPT J/token Δ | Hybrid NPU commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 126.702 | 117.998 | 0.2167 | 0.2153 | -6.87% | -0.65% | 178 |
| `pp2048` | 131.468 | 139.047 | 0.2131 | 0.1871 | +5.76% | -12.20% | 712 |
| `tg128` | 4.637 | 4.222 | 6.0222 | 6.6171 | -8.96% | +9.88% | 0 |

| Mode | Peak PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | PRIME + reserves (GiB) | Configs / reloads / fallbacks / timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 8,890,601 | 31,734,164 | 0 | 0.000 | 0 / 0 / 0 / 0 |
| Hybrid | 8,890,898 | 26,653,344 | 0 | 6.802 | 1 / 0 / 0 / 0 |

Guards passed. Of 241 Q4_K tensors (6,807,674,880 payload bytes), 180 were repacked and 178 ran on the NPU during `pp512`. The last block's gate and up projections lacked a full-width prefill call. WikiText-2 logits were finite; both modes selected `553, 21315, 75923`. Matched-input cosine: `0.999762189`, `0.999980357`, `0.999954935`.

</details>
