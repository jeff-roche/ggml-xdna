---
title: Gemma 4 E4B IT
---

[Methodology and model index](https://github.com/jeff-roche/ggml-xdna/tree/main/docs/benchmarks) · [WP-13 measurements](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp13.md#g13-bench--dense-crossover)

- GGUF: [`google_gemma-4-E4B-it-Q4_K_M.gguf`](https://huggingface.co/bartowski/google_gemma-4-E4B-it-GGUF/blob/029e94146666900b08caf49a3b47b413dfa8ec66/google_gemma-4-E4B-it-Q4_K_M.gguf) (`Q4_K_M`, 5,405,170,144 bytes); SHA-256 `d35a3aa7a6d47de237fd488bb6f7f3efd62908d828f85a63da0ee93acdbefe9f`.
- Crossover evidence: WP-13, llama.cpp build `b6c1ac264`. Local logs: `~/.cache/ggml-xdna/wp13-evidence/gemma4-*`.

## Crossover baseline

| Workload | Stock tok/s | Hybrid tok/s | Stock PPT J/token | Hybrid PPT J/token | Throughput Δ | PPT J/token Δ | Hybrid NPU commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 359.431 | 280.707 | 0.0709 | 0.0895 | -21.90% | +26.23% | 65 |
| `pp2048` | 589.176 | 554.547 | 0.0474 | 0.0488 | -5.88% | +2.95% | 260 |
| `tg128` | 12.748 | 11.788 | 2.1937 | 2.3733 | -7.53% | +8.19% | 0 |

| Mode | Peak PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | PRIME + reserves (GiB) | Configs / reloads / fallbacks / timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 4,235,190 | 34,426,192 | 0 | 0.000 | 0 / 0 / 0 / 0 |
| Hybrid | 5,438,147 | 31,979,812 | 0 | 1.589 | 1 / 0 / 0 / 0 |

Guards passed. Of 231 Q4_K tensors (1,678,786,560 payload bytes), 111 were repacked and 65 ran on the NPU during `pp512`. The 46 missing calls were 2 Q projections, 8 FFN down projections, 18 gate projections, and 18 up projections. WikiText-2 logits were finite; both modes selected `691, 6984, 528`. Matched-input cosine (prefill / two decode steps): `0.999961418`, `0.999983336`, `0.999907136`.
