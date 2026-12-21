---
title: DeepSeek-R1-Distill-Qwen-14B
---

[Methodology and model index](https://github.com/jeff-roche/ggml-xdna/tree/main/docs/benchmarks)

- GGUF: [`DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf`](https://huggingface.co/unsloth/DeepSeek-R1-Distill-Qwen-14B-GGUF/blob/7b05b58b41f623e66fc74cd27b35475267b2f3e3/DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf) (`Q4_K_M`, 8,988,109,984 bytes); SHA-256 `67a7933cf2ad596a393c8e13b30bc4da2d50b283e250b78554aed18817eca31c`.
- Crossover evidence: WP-13, llama.cpp build `b6c1ac264`. Local logs: `~/.cache/ggml-xdna/wp13-evidence/deepseek14-*`.

## Crossover baseline

| Workload | Stock tok/s | Hybrid tok/s | Stock PPT J/token | Hybrid PPT J/token | Throughput Δ | PPT J/token Δ | Hybrid NPU commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 126.297 | 114.297 | 0.2171 | 0.2271 | -9.50% | +4.61% | 214 |
| `pp2048` | 128.049 | 133.141 | 0.2187 | 0.1993 | +3.98% | -8.87% | 856 |
| `tg128` | 4.615 | 4.177 | 6.0487 | 6.6884 | -9.50% | +10.58% | 0 |

| Mode | Peak PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | PRIME + reserves (GiB) | Configs / reloads / fallbacks / timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 8,712,507 | 32,012,260 | 4,868 | 0.000 | 0 / 0 / 0 / 0 |
| Hybrid | 8,809,358 | 26,868,772 | 948 | 6.812 | 1 / 0 / 0 / 0 |

Guards passed. Of 289 Q4_K tensors (6,843,432,960 payload bytes), 216 were repacked and 214 ran on the NPU during `pp512`. The last block's gate and up projections lacked a full-width prefill call. WikiText-2 logits were finite; both modes selected `1154, 5326, 553`. Matched-input cosine: `0.999913020`, `0.999938672`, `0.999954930`.
