---
title: Qwen3-14B
---

[Methodology and model index](https://github.com/jeff-roche/ggml-xdna/tree/main/docs/benchmarks)

- GGUF: [`Qwen_Qwen3-14B-Q4_K_M.gguf`](https://huggingface.co/bartowski/Qwen_Qwen3-14B-GGUF/blob/bd080f768a6401c2d5a7fa53a2e50cd8218a9ce2/Qwen_Qwen3-14B-Q4_K_M.gguf) (`Q4_K_M`, 9,001,753,632 bytes); SHA-256 `915913e22399475dbe6c968ac014d9f1fbe08975e489279aede9d5c7b2c98eb6`.
- Crossover evidence: WP-13, llama.cpp build `b6c1ac264`. Local logs: `~/.cache/ggml-xdna/wp13-evidence/qwen14-*`.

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
