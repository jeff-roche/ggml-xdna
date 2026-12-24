---
title: Gemma 4 E2B IT
---

[Methodology and model index](https://github.com/jeff-roche/ggml-xdna/tree/main/docs/benchmarks) · [WP-10 measurements](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp10.md#g10c--full-model-verification)

- GGUF: `gemma-4-E2B-it-Q4_K_M.gguf` (`Q4_K_M`, 3,106,738,272 bytes). A digest for the banked input is unavailable.
- Crossover evidence: WP-10/11, llama.cpp build `a80e7300c`. Local logs: `~/.cache/ggml-xdna/wp10-evidence/` (`selected-gemma-stock*`, `final-gemma-hybrid*`).

## Crossover baseline

| Workload | Stock tok/s | Hybrid tok/s | Stock PPT J/token | Hybrid PPT J/token | Throughput Δ | PPT J/token Δ | Hybrid NPU commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 677.457 | 439.698 | 0.0374 | 0.0519 | -35.10% | +38.77% | 38 |
| `pp2048` | 1,808.128 | 1,562.619 | 0.0163 | 0.0171 | -13.58% | +4.91% | 152 |
| `pp8192` | 1,637.496 | 1,441.748 | 0.0182 | 0.0194 | -11.95% | +6.59% | 608 |
| `tg128` | 25.657 | 23.782 | 1.1527 | 1.1772 | -7.31% | +2.13% | 0 |

| Mode | Peak PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | PRIME + reserves (GiB) | Configs / reloads / fallbacks / timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 2,018,740 | 34,915,740 | 0 | 0.000 | 0 / 0 / 0 / 0 |
| Hybrid | 3,504,840 | 33,382,552 | 0 | 1.358 | 1 / 0 / 0 / 0 |

Guards passed. WikiText-2 perplexity over 20 chunks was 186.3932 stock and 185.8600 hybrid; warm NPU-to-Vulkan handoff was 0.195387 ms. Stock was faster at every measured workload. The banked result does not report a three-step greedy-token comparison.

## WP-21 retest (`q4v3-4x8-v4-m512` + GPU pack/watchdog + depth 2)

- GGUF: `gemma-4-E2B-it-Q4_K_M.gguf` (`Q4_K_M`, `3,106,738,272` bytes); SHA-256 `740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8`; `1,302,331,392` eligible dense weight elements.
- Build & host: `ggml-xdna` `069a326`, `llama.cpp` `38a69b8d7` (same-build binaries, `Vulkan0` AMD Radeon 860M Graphics `RADV KRACKAN1`, Linux `7.3.10-300.fc45.x86_64`, read-only NPU power mode `TURBO (4)` before and after).
- Catalog: `~/.cache/ggml-xdna/kernels/q4v3-4x8-v4-m512` (`catalog.json` SHA-256 `2650ac6a...`, `q4_xdna2_gemm_runtime.pdi` `f30703d8...`, `insts.bin` `05568bd9...`), `GGML_XDNA_KERNEL_DIR=auto`, `GGML_XDNA_FORCE=1`, `GGML_XDNA_MAX_BO_GB=18`, `GGML_XDNA_CACHE_WEIGHTS=0`, `GGML_XDNA_BENCH_UBATCH=512`, `interop-bench --telemetry ... --large` (`-b 512 -ub 512`, `-t 8`, `-ngl 999`, `mmap`, F16 KV cache, 1 measured repetition, no warmup).
- Local logs: `~/.cache/ggml-xdna/benchmarks/issue4-gemma-e2b-1798123705/` (pair 1 + parity), `~/.cache/ggml-xdna/benchmarks/issue4-repeat-and-warm-1798123903/` (pair 2 + warmed `-r 3` + profile), `~/.cache/ggml-xdna/benchmarks/issue4-e2b-legacy-1798124181/` (legacy `xdna2-m256-4x8-bfp16` check), `~/.cache/ggml-xdna/benchmarks/issue4-e2b-postchange-auto-1798124318/` (post-change `auto` verification without `GGML_XDNA_FORCE`).

| Workload | Stock tok/s | Hybrid tok/s | Stock PPT J/token | Hybrid PPT J/token | Throughput Δ | PPT J/token Δ | Hybrid NPU commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 680.370 | 477.705 | 0.0301 | 0.0490 | -29.79% | +62.79% | 38 |
| `pp2048` | 1,849.378 | 1,898.515 | 0.0170 | 0.0147 | +2.66% | -13.53% | 152 |
| `tg128` | 25.043 | 25.044 | 1.3792 | 1.4090 | +0.01% | +2.16% | 0 |

| Mode | Peak PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | PRIME + reserves (GiB) | Configs / reloads / fallbacks / timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | N/A | 36,560,468 | 520 | 0.000 | 0 / 0 / 0 / 0 |
| Hybrid | N/A | 35,324,052 | 320 | 1.279 | 1 / 0 / 0 / 0 |

Guards passed (`0` kernel log lines, `0` fallbacks/TDRs; `guard.py` samples `MemAvailable` and swap growth, so Peak PSS is marked `N/A`). On the repeat cold pair, `pp512` was `685.568 → 521.859 tok/s` (`-23.88%`, `0.0220 → 0.0490 J/tok`, dominated by one-time ~0.3 s cold NPU PDI/hwctx setup in `--no-warmup`), **`pp2048` was `1,849.981 → 1,999.098 tok/s` (`+8.06%`, `0.0148 → 0.0145 J/tok`, `-2.03%`)**, and `tg128` was `25.591 → 25.108 tok/s` (`-1.89%`). With default warmup (`llama-bench -r 3 -b 512 -ub 512`), hybrid beat stock on both prefill sizes: **`pp512` `1,974.694 → 2,266.153 tok/s` (`+14.76%`)**, **`pp2048` `1,888.809 → 2,059.987 tok/s` (`+9.06%`)**, and `tg128` `25.808 → 25.205 tok/s` (`-2.33%`). A `GGML_XDNA_PROFILE_PREFILL=1` `pp2048` pass (`184` bursts across warmup + 1 rep) recorded `0.00 ms` CPU packing/flush/watchdog and `3.65 ms` total CPU overhead vs. `421.30 ms` native time (`0.87%`). By contrast, forcing the legacy `xdna2-m256-4x8-bfp16` catalog still regressed (`pp2048` `1,669.493 tok/s`, `-9.7%`; `tg128` `23.924 tok/s`, `-5.5%`), motivating a catalog-aware `DEFAULT_MIN_MODEL_ELEMS` (`1_000_000_000` with WP-20/21 `v4-m512` + GPU pack; `2_500_000_000` legacy fallback). Post-change `auto` without `GGML_XDNA_FORCE` selected `q4v3-4x8-v4-m512` automatically (`pp2048` `2,004.308 tok/s`, `0.0140 J/tok`, `tg128` `25.123 tok/s`, `38 / 152 / 0` NPU commands).

Guarded WikiText-2 parity (`512`-token prompt + `2` decode steps, `38` NPU dispatches): all `262,144` FP32 logits were finite; both modes selected identical greedy token IDs **`691, 6984, 528`**. Matched-input cosine similarities: `0.999992140` (`prompt`, `max_abs = 0.314759`), `0.999992676` (`decode 1`, `max_abs = 0.521555`), `0.999960806` (`decode 2`, `max_abs = 0.412155`).
