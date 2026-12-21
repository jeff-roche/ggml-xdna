---
title: Gemma 4 31B IT
---

[Methodology and model index](https://github.com/jeff-roche/ggml-xdna/tree/main/docs/benchmarks)

- GGUF: [`google_gemma-4-31B-it-Q4_K_M.gguf`](https://huggingface.co/bartowski/google_gemma-4-31B-it-GGUF/blob/619aca7589c72be65dd968de8602ad23d68b5c14/google_gemma-4-31B-it-Q4_K_M.gguf) (`Q4_K_M`, 19,598,489,952 bytes); SHA-256 `2959c1b0a4f792493bb0092846ea06aec54547e47be979c282634d938d501b75`.
- Crossover evidence: WP-13, llama.cpp build `b6c1ac264`. Local logs: `~/.cache/ggml-xdna/wp13-evidence/gemma31-*`.

## Crossover baseline

| Workload | Stock tok/s | Hybrid tok/s | Stock PPT J/token | Hybrid PPT J/token | Throughput Δ | PPT J/token Δ | Hybrid NPU commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 59.982 | 56.371 | 0.6177 | 0.5203 | -6.02% | -15.77% | 173 |
| `pp2048` | 59.544 | 58.821 | 0.6061 | 0.4934 | -1.21% | -18.59% | 692 |
| `tg128` | 2.016 | 1.862 | 16.2483 | 15.1923 | -7.65% | -6.50% | 0 |

| Mode | Peak PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | PRIME + reserves (GiB) | Configs / reloads / fallbacks / timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 19,277,915 | 19,704,612 | 917,596 | 0.000 | 0 / 0 / 0 / 0 |
| Hybrid | 19,455,122 | 19,054,344 | 700,008 | 9.948 | 1 / 0 / 0 / 0 |

Guards passed. Of 205 Q4_K tensors (10,980,458,496 payload bytes), 175 were repacked and 173 ran on the NPU during `pp512`. The last block's gate and up projections lacked a full-width prefill call. WikiText-2 logits were finite; both modes selected `691, 6984, 528`. Matched-input cosine: `0.999571703`, `0.998120281`, `0.998732425`.
