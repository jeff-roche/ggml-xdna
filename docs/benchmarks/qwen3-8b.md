---
title: Qwen3-8B
---

[Methodology and model index](https://github.com/jeff-roche/ggml-xdna/tree/main/docs/benchmarks)

- GGUF: [`Qwen3-8B-Q4_K_M.gguf`](https://huggingface.co/Qwen/Qwen3-8B-GGUF/blob/7c41481f57cb95916b40956ab2f0b139b296d974/Qwen3-8B-Q4_K_M.gguf) (`Q4_K_M`, 5,027,783,488 bytes); SHA-256 `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`.
- Crossover evidence: WP-13, llama.cpp build `b6c1ac264`. Local logs: `~/.cache/ggml-xdna/wp13-evidence/qwen8-*`.

## Crossover baseline

| Workload | Stock tok/s | Hybrid tok/s | Stock PPT J/token | Hybrid PPT J/token | Throughput Δ | PPT J/token Δ | Hybrid NPU commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 204.124 | 181.416 | 0.1331 | 0.1441 | -11.12% | +8.26% | 160 |
| `pp2048` | 230.559 | 237.246 | 0.1214 | 0.1128 | +2.90% | -7.08% | 640 |
| `tg128` | 8.426 | 7.646 | 3.3132 | 3.6538 | -9.26% | +10.28% | 0 |

| Mode | Peak PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | PRIME + reserves (GiB) | Configs / reloads / fallbacks / timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 3,925,921 | 32,451,024 | 0 | 0.000 | 0 / 0 / 0 / 0 |
| Hybrid | 5,099,395 | 31,022,128 | 0 | 3.731 | 1 / 0 / 0 / 0 |

Guards passed. Of 217 Q4_K tensors (3,704,979,456 payload bytes), 162 were repacked and 160 ran on the NPU during `pp512`. The last block's gate and up projections lacked a full-width prefill call. WikiText-2 logits were finite; both modes selected `553, 21315, 75923`. Matched-input cosine: `0.999943750`, `0.999938321`, `0.999971589`.
