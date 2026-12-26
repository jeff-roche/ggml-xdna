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

## WP-21 retest (`q4v3-4x8-v4-m512` + GPU pack/watchdog + depth 2)

- GGUF: [`google_gemma-4-E4B-it-Q4_K_M.gguf`](https://huggingface.co/bartowski/google_gemma-4-E4B-it-GGUF/blob/029e94146666900b08caf49a3b47b413dfa8ec66/google_gemma-4-E4B-it-Q4_K_M.gguf) (`Q4_K_M`, `5,405,170,144` bytes); SHA-256 `d35a3aa7a6d47de237fd488bb6f7f3efd62908d828f85a63da0ee93acdbefe9f`; `2,815,426,560` eligible dense weight elements (already above the `2.5B` cutoff).
- Build & host: `ggml-xdna` `069a326`, `llama.cpp` `38a69b8d7` (same-build binaries, `Vulkan0` AMD Radeon 860M Graphics `RADV KRACKAN1`, Linux `7.3.10-300.fc45.x86_64`, read-only NPU power mode `TURBO (4)` before and after).
- Catalog: `~/.cache/ggml-xdna/kernels/q4v3-4x8-v4-m512` (`catalog.json` SHA-256 `2650ac6a...`, `q4_xdna2_gemm_runtime.pdi` `f30703d8...`, `insts.bin` `05568bd9...`), `GGML_XDNA_KERNEL_DIR=auto`, `GGML_XDNA_FORCE=1`, `GGML_XDNA_MAX_BO_GB=18`, `GGML_XDNA_CACHE_WEIGHTS=0`, `GGML_XDNA_BENCH_UBATCH=512`, `interop-bench --telemetry ... --large` (`-b 512 -ub 512`, `-t 8`, `-ngl 999`, `mmap`, F16 KV cache, 1 measured repetition, no warmup).
- Local logs: `~/.cache/ggml-xdna/benchmarks/issue4-gemma-e4b-1798123742/` (pair 1 + `auto` + parity), `~/.cache/ggml-xdna/benchmarks/issue4-repeat-and-warm-1798123903/` (pair 2 + warmed `-r 3` + profile).

| Workload | Stock tok/s | Hybrid tok/s | Stock PPT J/token | Hybrid PPT J/token | Throughput Δ | PPT J/token Δ | Hybrid NPU commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 392.721 | 309.059 | 0.0605 | 0.0892 | -21.30% | +47.44% | 65 |
| `pp2048` | 623.295 | 766.402 | 0.0641 | 0.0428 | +22.96% | -33.23% | 260 |
| `tg128` | 12.785 | 12.460 | 2.5168 | 2.8764 | -2.54% | +14.29% | 0 |

| Mode | Peak PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | PRIME + reserves (GiB) | Configs / reloads / fallbacks / timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | N/A | 36,632,844 | 0 | 0.000 | 0 / 0 / 0 / 0 |
| Hybrid | N/A | 34,316,716 | 52 | 1.601 | 1 / 0 / 0 / 0 |

Guards passed (`0` kernel log lines, `0` fallbacks/TDRs; `guard.py` samples `MemAvailable` and swap growth, so Peak PSS is marked `N/A`). Without `GGML_XDNA_FORCE`, `auto` also dispatched `65 / 260 / 0` NPU commands (`pp512` `345.854 tok/s`, `-11.93%`; **`pp2048` `781.100 tok/s`, `+25.32%`, `0.0407 J/tok`, `-36.51%`**; `tg128` `12.457 tok/s`, `-2.57%`). On the repeat cold pair, `pp512` was `392.483 → 336.436 tok/s` (`-14.28%`, `0.0796 → 0.0863 J/tok`, dominated by one-time cold NPU PDI/hwctx setup in `--no-warmup`), **`pp2048` was `626.571 → 779.181 tok/s` (`+24.36%`, `0.0604 → 0.0413 J/tok`, `-31.62%`)**, and `tg128` was `12.787 → 12.480 tok/s` (`-2.41%`). With default warmup (`llama-bench -r 3 -b 512 -ub 512`), hybrid beat stock decisively on both prefill sizes: **`pp512` `639.406 → 802.810 tok/s` (`+25.56%`)**, **`pp2048` `623.029 → 772.744 tok/s` (`+24.03%`)**, and `tg128` `12.845 → 12.471 tok/s` (`-2.91%`). A `GGML_XDNA_PROFILE_PREFILL=1` `pp2048` pass (`328` bursts across warmup + 1 rep) recorded `0.00 ms` CPU packing/flush/watchdog and `6.89 ms` total CPU overhead vs. `1,656.13 ms` native time (`0.42%`).

Guarded WikiText-2 parity (`512`-token prompt + `2` decode steps, `65` NPU dispatches): all `262,144` FP32 logits were finite; both modes selected identical greedy token IDs **`691, 6984, 528`**. Matched-input cosine similarities: `0.999960665` (`prompt`, `max_abs = 0.440562`), `0.999981476` (`decode 1`, `max_abs = 0.587646`), `0.999914113` (`decode 2`, `max_abs = 0.460278`).

## WP-24 & WP-25 retest (unpinned compute arena + `q4v3-dual4x4-v4-m512`)

- Sources: [WP-24 report](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp24.md) and [WP-25 report](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp25.md) (`google_gemma-4-E4B-it-Q4_K_M.gguf`, `-r 2`, `DEFAULT` NPU power mode).
- Unpinning `ggml_gallocr` into cached RADV `DEVICE_LOCAL` memory + deferred GPU watchdog (`WP-24`) and lowering `DEFAULT_MIN_WEIGHT_ELEMS` to `1.0M` lifted hybrid `pp512` from `930.45 → 979.88 tok/s` (**`+31.69%`** vs. stock `744.10 tok/s`), `pp2048` from `915.33 → 975.45 tok/s` (**`+34.33%`** vs. stock `726.14 tok/s`), and `tg128` to `23.38` vs. `23.90 tok/s` (**`-2.18%`**).
- With `q4v3-dual4x4-v4-m512` (`WP-25`), `pp512` reached **`990.64 tok/s`** (`+1.18%` over `q4v3-4x8-v4-m512` `979.12 tok/s`), `pp2048` reached **`979.56 tok/s`** (`+0.30%`), and `tg128` held at `23.41 tok/s` (`-0.04%` vs. `4×8`).
