---
title: Mistral Small 3.2 24B Instruct (2506)
---

[Methodology and model index](https://github.com/jeff-roche/ggml-xdna/tree/main/docs/benchmarks)

- GGUF: [`mistralai_Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf`](https://huggingface.co/bartowski/mistralai_Mistral-Small-3.2-24B-Instruct-2506-GGUF/blob/b3592d09be469bedab6be51f577824b3b6b76ba1/mistralai_Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf) (`Q4_K_M`, 14,333,915,264 bytes); SHA-256 `80f5bda68f156f12650ca03a0a2dbfae06a215ac41caa773b8631a479f82415e`.
- Crossover evidence: WP-13, llama.cpp build `b6c1ac264`. Local logs: `~/.cache/ggml-xdna/wp13-evidence/mistral24-*`.

## Crossover baseline

| Workload | Stock tok/s | Hybrid tok/s | Stock PPT J/token | Hybrid PPT J/token | Throughput Δ | PPT J/token Δ | Hybrid NPU commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 75.111 | 76.106 | 0.3685 | 0.3488 | +1.32% | -5.35% | 138 |
| `pp2048` | 75.996 | 86.857 | 0.3685 | 0.2911 | +14.29% | -21.00% | 552 |
| `tg128` | 2.838 | 2.575 | 9.8403 | 10.8498 | -9.28% | +10.26% | 0 |

| Mode | Peak PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | PRIME + reserves (GiB) | Configs / reloads / fallbacks / timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 13,409,178 | 27,384,176 | 61,932 | 0.000 | 0 / 0 / 0 / 0 |
| Hybrid | 14,868,665 | 22,531,468 | 47,396 | 10.888 | 1 / 0 / 0 / 0 |

Guards passed. Of 241 Q4_K tensors (10,935,336,960 payload bytes), 180 were repacked and 138 ran on the NPU during `pp512`. The 40 attention output projections have non-square `4096×5120` weights with reshaped Flash Attention input and remained on Vulkan; the final gate/up calls also lacked full-width input. WikiText-2 logits were finite; both modes selected `2409, 1486, 7125`. Matched-input cosine: `0.999976829`, `0.999916355`, `0.999478794`.
