---
title: Devstral Small 2 24B Instruct (2512)
---

[Methodology and model index](https://github.com/jeff-roche/ggml-xdna/tree/main/docs/benchmarks)

- GGUF: `Devstral-Small-2-24B-Instruct-2512-Q4_K_M.gguf` from `unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF` (`Q4_K_M`, 14,334,446,752 bytes); SHA-256 `d14ba9edee1bb4c4996a726deb81e49ae81800a3216f0774634238c380aee496`.
- Crossover evidence: WP-11, llama.cpp build `a80e7300c`. Local logs: `~/.cache/ggml-xdna/wp11-evidence/devstral-*`.

## Crossover baseline

| Workload | Stock tok/s | Hybrid tok/s | Stock PPT J/token | Hybrid PPT J/token | Throughput Δ | PPT J/token Δ | Hybrid NPU commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 78.735 | 74.106 | 0.4820 | 0.4009 | -5.88% | -16.83% | 138 |
| `pp2048` | 80.353 | 87.168 | 0.5088 | 0.3413 | +8.48% | -32.92% | 552 |
| `tg128` | 2.728 | 2.538 | 11.6679 | 12.4144 | -6.96% | +6.40% | 0 |

| Mode | Peak PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | PRIME + reserves (GiB) | Configs / reloads / fallbacks / timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 14,120,836 | 26,304,220 | 97,744 | 0.000 | 0 / 0 / 0 / 0 |
| Hybrid | 14,524,817 | 21,645,556 | 3,212 | 10.888 | 1 / 0 / 0 / 0 |

Guards passed. Of 241 Q4_K tensors (10,935,336,960 payload bytes), 180 were eligible for placement and 138 ran on the NPU during `pp512`. WikiText-2 logits were finite; both modes selected `1531, 15011, 1486`. Initial stock telemetry and parity attempts failed on truncated multibyte text in diagnostics; the completed attempts used a reader that tolerates invalid UTF-8.

### WP-12 regression run

The separate `pp2048` pair was 78.818 / 83.603 tok/s (+6.07%) and 0.4953 / 0.3447 PPT J/token (-30.41%). It retained 552 NPU commands and a 10.888 GiB PRIME peak including reserves. The site matrix uses the WP-11 three-workload pair above.
