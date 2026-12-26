---
title: Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview, WP-24 Subspace MoE Hybrid)
---

[Dense crossover matrix](../../dense-matrix/) · [MoE & MXFP4 benchmarks](../../moe-and-mxfp4/)

- **Model:** `NemoChonk-Nano-95B-A7B-Preview.gguf` (`49.70 GiB`, `95.19 B` total, `6.7 B` active, `MXFP4` 512 routed experts + `Q8_0` 2D dense)
- **Host:** AMD Ryzen AI 7 PRO 350 (Krackan Point, 8-CU Radeon 860M, 4×8 XDNA 2 NPU, 80 GB unified RAM, `DEFAULT` NPU power mode)
- **Auto-Selected Catalog:** `bfp16-4x8-v4-m512` (zero environment flags)
- **Peak PRIME Window:** `3.897 GiB` mapped (`~4.04 GiB` incl. reserves / `18.000 GiB` ceiling, `0` BO evictions)
- **64K Context Memory Hygiene:** `0 MiB` swap growth (`SwapFree` `5,830,168 → 5,830,336 kB`), `~20 GiB` `MemAvailable` during load, `0` warnings/errors
- **Warnings / Fallbacks / Errors:** `0 / 0 / 0`

## Same-Build Stock Vulkan vs. WP-24 Hybrid

### Fresh `-fa 1` Prefill (`GGML_VK_PERF_LOGGER=1`, 2D Dense = 18.0% of Total Prefill Time)

| Workload | Stock tok/s | Hybrid tok/s | Throughput Δ | Vulkan Time (2 runs) |
| :--- | ---: | ---: | ---: | ---: |
| `pp512` (`-fa 1`) | 125.40 | **139.57** | **+11.30%** | `8,364.7 ms → 6,487.2 ms` (`-22.4%` GPU time) |

### Sustained 28 W STAPM Window (`xdna-ctl bench --compare --energy -r 2`)

| Workload | Stock tok/s | Hybrid tok/s | Throughput Δ | Stock PPT J/tok | Hybrid PPT J/tok | Energy Δ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 124.64 | 121.10 | -2.84% | 0.2249 | 0.2314 | +2.92% |
| `pp2048` | 126.20 | 120.75 | -4.32% | 0.2220 | 0.2322 | +4.61% |
| `tg128` | 11.41 | **11.11** | **-2.58%** | 2.4540 | **2.5198** | **+2.68%** |

*(Prior unpinned run without deferred watchdog on cold STAPM recorded `-1.17%` `tg128` and `-15.18%` / `-7.53%` / `-8.84%` PPT `J/tok`.)*

## Numerical Parity (`logit_probe`, 512-Token Prefill + 2 Greedy Decode Steps)

| Step | Stock Greedy Token | Hybrid Greedy Token | Exact Match | Full-Vocab Cosine |
| :--- | ---: | ---: | :---: | ---: |
| Step 0 (prefill) | `1044` | `1044` | Yes | `0.995162` |
| Step 1 (decode) | `19756` | `19756` | Yes | `0.995668` |
| Step 2 (decode) | `76281` | `76281` | Yes | `0.998965` |
