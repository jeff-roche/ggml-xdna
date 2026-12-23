---
title: Qwen2.5-32B-Instruct
---

[Methodology and model index](https://github.com/jeff-roche/ggml-xdna/tree/main/docs/benchmarks) · [WP-10 measurements](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp10.md#g10c--full-model-verification)

- GGUF: `Qwen2.5-32B-Instruct-Q4_K_M.gguf` (`Q4_K_M`, 19,851,336,576 bytes). A digest for the banked input is unavailable.
- Crossover evidence: WP-10/11, llama.cpp build `a80e7300c`. Local logs: `~/.cache/ggml-xdna/wp10-evidence/` (`selected-qwen32-stock*`, `final-qwen32-hybrid*`).

## Crossover baseline

| Workload | Stock tok/s | Hybrid tok/s | Stock PPT J/token | Hybrid PPT J/token | Throughput Δ | PPT J/token Δ | Hybrid NPU commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 54.259 | 51.588 | 0.5153 | 0.4931 | -4.92% | -4.31% | 222 |
| `pp2048` | 54.809 | 61.186 | 0.5140 | 0.4290 | +11.63% | -16.54% | 888 |
| `tg128` | 1.974 | 1.820 | 14.1291 | 15.3308 | -7.80% | +8.51% | 0 |

| Mode | Peak PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | PRIME + reserves (GiB) | Configs / reloads / fallbacks / timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 18,212,298 | 22,278,576 | 835,572 | 0.000 | 0 / 0 / 0 / 0 |
| Hybrid | 20,348,959 | 18,307,960 | 489,640 | 15.540 | 1 / 0 / 0 / 0 |

Guards passed. Hybrid accelerated `pp2048` and reduced PPT energy, while `pp512` and decode were slower. The banked result does not report a three-step greedy-token comparison.

## WP-21 retest (`q4v3-4x8-v4-m512` + GPU pack/watchdog + depth 2)

- GGUF: [`Qwen2.5-32B-Instruct-Q4_K_M.gguf`](https://huggingface.co/bartowski/Qwen2.5-32B-Instruct-GGUF/blob/2116cbb385b8ce3a4d28cf3bf1cd2039a55821a6/Qwen2.5-32B-Instruct-Q4_K_M.gguf) (`Q4_K_M`, `19,851,336,576` bytes); SHA-256 `2e5f6daea180dbc59f65a40641e94d3973b5dbaa32b3c0acf54647fa874e519e`.
- Build & host: `ggml-xdna` `1aa8f3e`, `llama.cpp` `38a69b8d7` (clean same-build binaries, `Vulkan0` AMD Radeon 860M Graphics `RADV KRACKAN1`, Linux `7.3.10-300.fc45.x86_64`, read-only NPU power mode `TURBO (4)` before and after).
- Catalog: `~/.cache/ggml-xdna/kernels/q4v3-4x8-v4-m512` (`catalog.json` SHA-256 `2650ac6a...`, `q4_xdna2_gemm_runtime.pdi` `f30703d8...`, `insts.bin` `05568bd9...`), selected via `GGML_XDNA_KERNEL_DIR=auto`, `GGML_XDNA_MAX_BO_GB=18`, `GGML_XDNA_CACHE_WEIGHTS=0`, `GGML_XDNA_BENCH_UBATCH=512`, `interop-bench --telemetry ... --large` (`-b 512 -ub 512`, `-t 8`, `-ngl 999`, `mmap`, F16 KV cache, 1 measured repetition, no warmup).
- Local logs: `~/.cache/ggml-xdna/benchmarks/qwen2.5-32b-wp21-1798044207/`. (An initial stock attempt in `~/.cache/ggml-xdna/benchmarks/qwen2.5-32b-wp21-1798043819/` tripped the `1 GiB` swap-growth guard at `1,128,492 KiB` swap growth with `34.79 GiB` `MemAvailable` due to Linux reclaiming cold desktop anonymous pages against the 35 GiB file cache from downloading/hashing the GGUF; its partial run was excluded and the full guarded pair below succeeded cleanly.)

| Workload | Stock tok/s | Hybrid tok/s | Stock PPT J/token | Hybrid PPT J/token | Throughput Δ | PPT J/token Δ | Hybrid NPU commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 57.977 | 82.032 | 0.5530 | 0.3299 | +41.49% | -40.34% | 286 |
| `pp2048` | 57.177 | 93.242 | 0.5484 | 0.2928 | +63.08% | -46.61% | 1,144 |
| `tg128` | 2.056 | 2.036 | 13.7377 | 13.7499 | -0.93% | +0.09% | 0 |

| Mode | Peak PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | PRIME + reserves (GiB) | Configs / reloads / fallbacks / timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | N/A | 23,258,784 | 8,256 | 0.000 | 0 / 0 / 0 / 0 |
| Hybrid | N/A | 21,120,636 | 19,676 | 14.026 | 1 / 0 / 0 / 0 |

Guards passed (`0` kernel log lines, `0` fallbacks/TDRs; `guard.py` samples `MemAvailable` and swap growth, so Peak PSS is marked `N/A`). Compact `Q4_XDNA2` v3 (`4.500 bpw`) kept the model buffer identical to stock (`18,508.35 MiB` in `Vulkan_XDNA_Shared` vs. `18,508.35 MiB` in `Vulkan0`), cut peak PRIME + reserves from `15.540 GiB` (WP-10/11 v2) to **`14.026 GiB`** (`13.933 GiB` import window + `0.094 GiB` reserves, **`-1.514 GiB` / `-9.74%`**, leaving `3.974 GiB` headroom below the `18 GiB` ceiling), and closed the decode regression from `-7.80%` to **`-0.93%`** (`+0.09%` PPT J/token). Each 512-token prompt block dispatched `286` `Q4_XDNA2_V3` projections (`128` × `5120×5120`, `126` × `5120×27648`, `32` × `27648×5120`) in `223` bursts (`63` depth-2 sibling `ffn_gate`/`ffn_up` pairs with `315` total pack-cache hits across `pp512` + `pp2048`); a guarded `GGML_XDNA_PROFILE_PREFILL=1` `pp512` pass confirmed `0.000 ms` CPU packing, `0.000 ms` CPU flush, `0.000 ms` CPU watchdog, and `24.444 ms` total CPU overhead vs. `2,960.877 ms` native time (`0.82%`).

Guarded WikiText-2 parity (`512`-token prompt + `2` decode steps, `286` NPU dispatches, `0` swap growth, `min MemAvailable` `22.07 GiB` stock / `20.42 GiB` hybrid): all `152,064` FP32 logits were finite; both modes selected identical greedy token IDs **`553, 21315, 75923`**. Matched-input cosine similarities: `0.999876612` (`prompt`, `max_abs = 0.275002`), `0.999958197` (`decode 1`, `max_abs = 0.204624`), `0.999954224` (`decode 2`, `max_abs = 0.183208`).
