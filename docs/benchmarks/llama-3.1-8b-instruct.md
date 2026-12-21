---
title: Llama 3.1 8B Instruct
---

[Methodology and model index](https://github.com/jeff-roche/ggml-xdna/tree/main/docs/benchmarks)

- GGUF: [`Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf`](https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/blob/bf5b95e96dac0462e2a09145ec66cae9a3f12067/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf) (`Q4_K_M`, 4,920,739,232 bytes); SHA-256 `7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c`.
- Crossover evidence: WP-13, llama.cpp build `b6c1ac264`. Local logs: `~/.cache/ggml-xdna/wp13-evidence/llama8-*`.

## Crossover baseline

| Workload | Stock tok/s | Hybrid tok/s | Stock PPT J/token | Hybrid PPT J/token | Throughput Δ | PPT J/token Δ | Hybrid NPU commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 218.703 | 182.874 | 0.1232 | 0.1386 | -16.38% | +12.50% | 142 |
| `pp2048` | 234.262 | 243.561 | 0.1196 | 0.1089 | +3.97% | -8.95% | 568 |
| `tg128` | 8.551 | 7.804 | 3.2666 | 3.5795 | -8.74% | +9.58% | 0 |

| Mode | Peak PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | PRIME + reserves (GiB) | Configs / reloads / fallbacks / timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 4,793,484 | 35,208,812 | 0 | 0.000 | 0 / 0 / 0 / 0 |
| Hybrid | 4,990,411 | 30,967,240 | 0 | 3.713 | 1 / 0 / 0 / 0 |

Guards passed. Of 193 Q4_K tensors (3,655,139,328 payload bytes), 144 were repacked and 142 ran on the NPU during `pp512`. The last block's gate and up projections lacked a full-width prefill call. WikiText-2 logits were finite; both modes selected `11224, 430, 568`. Matched-input cosine: `0.999933925`, `0.999891915`, `0.999928255`.
