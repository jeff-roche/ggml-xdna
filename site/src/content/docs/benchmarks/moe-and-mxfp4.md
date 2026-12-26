---
title: MoE & MXFP4 benchmarks
description: Native MXFP4_XDNA2, MoE 2D-subspace offload, Dual-4x4 split-broadcast, and low-M speculative verification results.
---

All measurements below were collected on an 80 GB AMD Ryzen AI 7 PRO 350 (Krackan Point, 8-CU Radeon 860M `RADV KRACKAN1`, 4×8 XDNA 2 AIE2P NPU, `DEFAULT` NPU power mode) comparing same-build stock Vulkan against XDNA hybrid at `-b 512 -ub 512`.

## WP-23: Native `MXFP4_XDNA2` (`4.250 bpw`, `0%` overhead)

`MXFP4_XDNA2` repacks `GGML_TYPE_MXFP4` into `8,704 B` (`64×256`) super-blocks with exact `E2M1 → bfp16ebs8` conversion on AIE2P (**11.623 TOPS** on `4×8` and **11.658 TOPS** on `Dual-4×4` at `5120×17408 M=512`, `+25.2%` over `q4v3`) and a Wave32 LDS LUT Vulkan decode shader (`+0.60%` vs. stock `M = 1` on `4096×14336`).

| Model | Catalog | `pp512` Δ | `pp2048` Δ | `pp2048` PPT J/tok Δ | `tg128` Δ | Peak PRIME (GiB) | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| [Devstral Small 2 24B](../models/devstral-small-2-24b-instruct-2512/) `MXFP4` | `mxfp4-4x8-v4-m512` | **+79.52%** | **+84.92%** | **-48.44%** | **-0.74%..-1.4%** *(steady)* | 11.145 | 3/3 exact |
| [Qwen3.8-27B](../models/qwen3.8-27b/) `MXFP4` | `mxfp4-4x8-v4-m512` | **+28.46%** | **+52.16%** | **-34.51%** | -7.94% *(ramp)* | 11.793 | 3/3 exact |
| [Gemma 4 12B IT](../models/gemma-4-12b-it/) `MXFP4` | `mxfp4-4x8-v4-m512` | **+15.32%** | **+14.24%** | **-12.46%** | -3.77% *(ramp)* | 3.846 | 3/3 exact |

See [WP-23 report](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp23.md).

## WP-24 & WP-25: MoE Subspace Hybrid Offload & Looped MoE

WP-24 replaces the blanket MoE bypass with `GGML_XDNA_BYPASS_MOE=auto` (`1.2B` eligible 2D-dense floor), unpins the `ggml_gallocr` compute arena into cached RADV `DEVICE_LOCAL` memory via a `96 MiB` `dst_staging` BO + deferred GPU watchdog (`1.5–2.0×` faster pure-GPU `CONCAT`/`ADD`/`TANH`), and upgrades `BFP16_XDNA2` decode to coalesced 1-Wave32 `subgroupShuffleXor`. Routed `MUL_MAT_ID` experts, routers, indexers, and PLE embeddings always remain unpinned on Vulkan.

WP-25 partitions the 32-core 4×8 array into **two independent `4×4` broadcast domains** (`--split-broadcast 2`, 8 ShimDMA activation channels, `n_align = 256`, 5-binding 32-transfer DMA transaction), unlocking odd-`256` looped MoEs (`Inkling-2-Mini` `hidden = 2304`, `0%` weight padding) and Mode 2 spatial dual-sibling co-dispatch (`P_L(x) ‖ P_R(x)` in a single `EXEC_CMD`).

| Model (GGUF Size) | Auto-Route / PRIME | `pp512` Δ | `pp2048` Δ | PPT J/tok Δ | `tg128` Δ | Parity |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| [Qwen4-35B-A3B](../models/qwen4-35b-a3b/) (`33.74 GiB`) | `bfp16-dual4x4` · **1.428 GiB** (`178→129` `EXEC_CMD`, `-27.5%`) | **+4.46%** *(28W)* / **+6.07%** *(cold)* | **+3.17%** *(28W)* / **+5.79%** *(cold)* | **-7.7%..-22.2%** | **-1.35%..+1.98%** | 3/3 exact (`cos 0.995`) |
| [Inkling-2-Mini](../models/inkling-2-mini/) (`16.41 GiB`, 48 looped layers) | `bfp16-dual4x4` · **0.653 GiB** (`240` proj/pass, `0` re-imports) | **+11.33%** *(balanced)* / -0.80% *(28W)* | **+8.12%** *(balanced)* / -1.06% *(28W)* | **-3.5%..-16.4%** | -5.99% *(tg32 -2.35%)* | 3/3 exact |
| [Mistral 5 Nano 95B-A7B](../models/mistral-5-nano-95b-a7b/) (`49.70 GiB`) | `bfp16-4x8` · **3.897 GiB** (`0 MiB` swap @ 64K ctx) | **+11.30%** *(fresh `-fa 1`)* / -2.84% *(28W)* | -4.32% *(28W)* | +2.9% *(28W)* | **-2.58%** | 3/3 exact (`cos 0.996`) |
| OLMoE-1B-7B (`3.92 GiB`, control) | Auto-bypass · **0.000 GiB** (`0` NPU ops) | -0.60% | -1.09% | parity | -1.01% | **Byte-identical** |

**Amdahl ceiling on hyper-sparse MoEs:** On `Inkling-2-Mini` (`8.5%` 2D dense), `Mistral 5 Nano 95B-A7B` (`NemoChonk-Nano-95B-A7B-Preview`, `18.0%`), and `Qwen4-35B-A3B` (`~19%`), routed `MUL_MAT_ID` experts and linear-attention/loop micro-ops dominate `81–91%` of prefill time. Within that ceiling, `Dual-4×4` spatial co-dispatch and 8-channel activation DMA still deliver consistent PPT energy reductions (`-8%` to `-22%` `J/token`) and `+3%` to `+11%` prefill gains at `<= 3.9 GiB` PRIME.

## Standalone `Dual-4×4` Hardware Throughput (WP-25)

| Catalog | Mode 3 `5120×17408` `M=512` | Mode 3 `M=64` | Mode 1 `2304×2304` `M=512` | Mode 1 `4096×2304` `M=512` | Mode 2 `M=64` vs. 2× Seq |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bfp16-dual4x4-v4-m512` | **16.302 TOPS** (`+33.8%` vs `4×8`) | **5.629 TOPS** (`+75%`) | 10.429 TOPS | 13.140 TOPS | **+38.0%** |
| `mxfp4-dual4x4-v4-m512` | **11.658 TOPS** | — | 8.537 TOPS | 9.757 TOPS | **+36.7%** |
| `q4-dual4x4-v4-m512` | **9.864 TOPS** | — | 7.379 TOPS | PASS | **+27.7%** |
| `q4v3-dual4x4-v4-m512` | **9.703 TOPS** (`+4.6%` vs `4×8`) | — | 7.285 TOPS | 8.133 TOPS | **+28.7%** |

All four `Dual-4×4` catalogs compiled with `0` hot-loop stack spills (`data = 0, bss = 0`) and passed 500 alternating Mode 1/2/3 dispatches with `cos = 1.000000000` and `0` TDRs.

## Low-`M` Speculative Verification Crossover (Gate G25D)

| Model | Batch (`-ub`) | Stock tok/s | Hybrid `Dual-4×4` tok/s | Throughput Δ | PPT J/tok Δ | Default Routing |
| --- | :---: | ---: | ---: | ---: | ---: | --- |
| Qwen4-35B-A3B | `M = 64` | 137.06 | 136.37 | -0.51% | -0.24% | Vulkan (`GGML_XDNA_MIN_TOKENS=64` opts in) |
| Qwen4-35B-A3B | `M = 128` | 181.18 | **200.76** | **+10.81%** | **-9.88%** | **XDNA 2 (auto default `M >= 128`)** |
| Qwen4-35B-A3B | `M = 256` | 261.92 | **265.25** | **+1.27%** | **-1.68%** | **XDNA 2 (auto)** |
| Inkling-2-Mini | `M = 64` / `128` / `256` | 88.22 / 116.61 / 139.80 | 82.50 / 107.11 / 137.22 | -6.48% / -8.15% / -1.85% | +7.16% / +8.91% / +1.88% | `M = 64` on Vulkan |

See [WP-24 report](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp24.md) and [WP-25 report](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp25.md) for full telemetry.
