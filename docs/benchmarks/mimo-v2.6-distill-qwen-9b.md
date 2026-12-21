---
title: MiMo-V2.6-Distill-Qwen-9B
---

[Methodology and model index](https://github.com/jeff-roche/ggml-xdna/tree/main/docs/benchmarks)

- GGUF: [`MiMo-V2.6-Distill-Qwen-9B-Q4_K_M.gguf`](https://huggingface.co/bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF/blob/4371da10c84fb26da3592d4cf312d24aa82b7b65/MiMo-V2.6-Distill-Qwen-9B-Q4_K_M.gguf) (`Q4_K_M`, 5,841,049,120 bytes); SHA-256 `4bca6f18c73f72270c7a20c2ea2bea581de8246e318714277120369d34048c81`.
- Crossover evidence: WP-13, llama.cpp build `b6c1ac264`. Local logs: `~/.cache/ggml-xdna/wp13-evidence/mimo9-*`.

## Crossover baseline

| Workload | Stock tok/s | Hybrid tok/s | Stock PPT J/token | Hybrid PPT J/token | Throughput Δ | PPT J/token Δ | Hybrid NPU commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 195.575 | 168.207 | 0.1383 | 0.1599 | -13.99% | +15.62% | 130 |
| `pp2048` | 218.830 | 223.264 | 0.1280 | 0.1231 | +2.03% | -3.83% | 520 |
| `tg128` | 7.011 | 6.417 | 3.9610 | 4.3550 | -8.47% | +9.95% | 0 |

| Mode | Peak PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | PRIME + reserves (GiB) | Configs / reloads / fallbacks / timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 4,003,421 | 34,375,972 | 14,968 | 0.000 | 0 / 0 / 0 / 0 |
| Hybrid | 5,865,368 | 30,580,388 | 0 | 3.767 | 1 / 0 / 0 / 0 |

The initial hybrid arm was stopped at 1,403,396 KiB swap growth; its partial timings were excluded. The retry passed. Of 131 Q4_K tensors (3,648,651,264 payload bytes), 130 were repacked and all 130 ran on the NPU during `pp512`. WikiText-2 logits were finite; both modes selected `15, 16, 506`. Matched-input cosine: `0.999439379`, `0.999846477`, `0.999890800`.
