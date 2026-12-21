---
title: Gemma 4 12B IT
---

[Methodology and model index](https://github.com/jeff-roche/ggml-xdna/tree/main/docs/benchmarks)

- GGUF: `gemma-4-12b-it-Q4_K_M.gguf` from `unsloth/gemma-4-12b-it-GGUF` (`Q4_K_M`, 7,121,861,440 bytes); SHA-256 `0a270ec9fe6b34f4a0d33992b6135117b484ebc4766ab76b51d4ae8c457e4c42`.
- Crossover evidence: WP-11, llama.cpp build `a80e7300c`. Local logs: `~/.cache/ggml-xdna/wp11-evidence/gemma12-*`.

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
