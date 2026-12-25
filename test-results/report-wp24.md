# WP-24 Verification Report: Subspace MoE Hybrid Offload & 80 GB Memory Hygiene

**Date:** 2026-12-25
**Host:** AMD Ryzen AI 7 PRO 350 (Krackan Point, 8-CU Radeon 860M, 4×8 XDNA 2 NPU, 80 GB unified RAM / 70.8 GiB Linux-visible, `DEFAULT` NPU power mode)
**`llama.cpp` Patch Stack:** `0001`–`0014` (strictly confined to `ggml/src/ggml-vulkan/`, verified via `bash scripts/check-patches.sh`)

---

## Executive Summary

WP-24 replaces the blanket WP-13 MoE kill switch with **granular 2D-subspace hybrid routing**, unpins all non-weight arenas (KV cache, DeltaNet/SSM recurrent states, *and* the `ggml_gallocr` compute arena via a dedicated `96 MiB` `dst_staging` BO + vectorized `copy_check_finite_xdna2.comp`), upgrades `mul_mat_vec_bfp16_xdna2.comp` to a coalesced multi-row Wave32 `subgroupShuffleXor` reduction, and fixes rectangular `GGML_OP_RESHAPE` admission and `v4-m512` per-weight thresholds (`1.0M` elems, `K >= 1024`).

### Headline Outcomes

- **Unpinned Compute Arena & Memory Hygiene:** Keeping the `ggml_gallocr` compute arena in cached native RADV `DEVICE_LOCAL` memory (instead of uncached `AMDXDNA_BO_SHARE`) cut pure-GPU `CONCAT` latency by **2.0×** (`452.7 → 227.8 ms`), `ADD` by **1.53×**, and `TANH` by **1.61×**, while eliminating all non-weight `AMDXDNA_BO_SHARE` pinning even at 64K context (`NemoChonk-Nano-95B` peak PRIME = **`3.897 GiB`** / `18 GiB` budget, `0` BO evictions, `0` swap growth at 64K context).
- **Coalesced Wave32 `BFP16_XDNA2` Decode:** Upgrading `mul_mat_vec_bfp16_xdna2.comp` flipped `BFP16_XDNA2` `M = 1` GEMV from `-18.1%` (`15.51 t/s`) to **4–10% faster per kernel than stock `Q8_0`**, driving `Qwen4-35B-A3B` `tg128` to **`+1.11%..+1.98%`** over stock Vulkan and `NemoChonk-Nano-95B` `tg128` to **`-1.17%..-2.58%`** (well inside the `-3.0%` gate).
- **`Qwen4-35B-A3B-UD-Q4_K_XL` (Zero Env Flags):** Beats same-build stock Vulkan across **all three workloads (`pp512`, `pp2048`, `tg128`) and all three energy metrics** (`+2.96%..+6.07%` `pp512`, `+1.75%..+5.79%` `pp2048`, `+1.11%..+1.98%` `tg128`, **`-8.5%..-22.2%` PPT `J/tok`**), with **3/3 exact greedy token parity**.
- **`Mistral 5 Nano` (`NemoChonk-Nano-95B-A7B-Preview`, 49.70 GiB, Zero Env Flags):** Auto-routes to `bfp16-4x8-v4-m512`, passes 3/3 exact greedy token parity (`cos = 0.9952 / 0.9957 / 0.9990`), holds `tg128` within `-1.17%..-2.58%`, and hits **`139.57 t/s`** (`+11.3%` over stock `125.40 t/s`) under fresh `-fa 1` prefill (approaching the `11.9%` Amdahl ceiling given `Q8_0` 2D dense is `18.0%` of total prefill time); sustained 28 W back-to-back STAPM yields `-2.84% pp512 / -4.32% pp2048` due to ~240 Vulkan↔NPU split boundaries.
- **`OLMoE-1B-7B-0924-Instruct` Auto-Bypass Control:** `0` NPU dispatches, `0.000 GiB` PRIME, **byte-identical FP32 logits**, and `-0.60% / -1.09% / -1.01%` throughput parity (`±1.5%` gate).
- **Dense Non-Regression & Rectangular `RESHAPE` Bonus:** `Gemma 4 E4B` jumped from `+26.3%` to **`+31.69% pp512` (`979.88` vs `744.10 t/s`)**, **`+34.33% pp2048` (`975.45` vs `726.14 t/s`)**, and **`-2.18% tg128` (`23.38` vs `23.90 t/s`)**; `Devstral Small 2 24B` dispatched `277/277` eligible projections per pass including rectangular `4096×5120` `RESHAPE` `attn_output`.

---

## Deliverable 1: Submodule Preflight

Pinned `third_party/llama.cpp` already includes mainline loaders for `qwen4exp`, `nemochonk`, `inkling2`, and `inkling2_loop` (`src/llama-arch.cpp`). No upstream rebase was required.

---

## MoE Model Tensor Census

| Model | GGUF Size | Active / Total Params | Eligible 2D Dense (`K >= 1024`, `N % 512 == 0`, `>= 1.0M`) | Excluded Non-Dense on Native Vulkan | Auto-Route Decision |
| :--- | ---: | ---: | :--- | :--- | :--- |
| **`Qwen4-35B-A3B-UD-Q4_K_XL`** | 33.74 GiB | 3.32B / 56.38B | **`1.363B` `Q8_0` elems** (`attn_qkv_gate`, `ssm_out`, `attn_q/k/v/output`, `ffn_gate/up_shexp`; `2.171 GiB` PRIME) | 256 routed experts (`*_exps.weight`), 20.5B PLE (`per_layer_token_embd`), `hc_attn/ffn_up` (`K=256`), `down_shexp` (`K=512`), routers | **Admit** → `bfp16-4x8-v4-m512` |
| **`NemoChonk-Nano-95B-A7B-Preview`** | 49.70 GiB | 6.7B / 95.19B | **`~3.8B` `Q8_0` elems** (`32` GDP, `8` DSA, `4` dense MLPs `3072×12288`, `28` `shexp` `3072×4096`; `3.897 GiB` PRIME) | 512 latent-768 `MXFP4` experts (`*_exps.weight`), `ffn_gate_inp.weight` (`3072×512 F32`), `indexer.attn_q_b.weight` (`3072×512 Q8_0`), `ffn_latent_up` (`K=768`), `N=768` projections (WP-25) | **Admit** → `bfp16-4x8-v4-m512` |
| **`OLMoE-1B-7B-0924-Instruct-Q4_K_M`** | 3.92 GiB | 1.3B / 6.9B | **`~0.50B` `Q4_K` elems** (`< 1.2B` `DEFAULT_MIN_MOE_DENSE_ELEMS`) | All 64 routed experts + all 2D weights stay unpinned on Vulkan | **Auto-Bypass** (`0.000 GiB` PRIME) |

---

## Staged Gate Verification

### Gate G24A — Subspace Planner, Rectangular `RESHAPE`, `1.0M` Cutoff, & Conformance

- **Rust Unit Tests (`just test-rust`):** All **25/25** `ggml-xdna` + **5/5** `q4-xdna2-abi` + **10/10** `xdna-repack` + **16/16** `xdna-ctl` tests pass, covering:
  - `Qwen4-35B-A3B` & `Mistral 5 Nano` auto-admission and exclusion of `*_exps*`, `*ffn_gate_inp*` (`3072×512`), `*indexer*` (`3072×512`), `*_embd*`, `*ple_*`, `v.*`, `mm.*`.
  - `OLMoE-1B-7B` auto-bypass and `GGML_XDNA_BYPASS_MOE={auto,0,1}` / `GGML_XDNA_FORCE=1` overrides.
  - `GGML_OP_MUL_MAT_ID` graph coexistence gated on `has_active_catalog()`.
  - `1.0M` per-weight cutoff (`DEFAULT_MIN_WEIGHT_ELEMS = 1_048_576`) and `K >= 1024` efficiency floor (`DEFAULT_MIN_WEIGHT_K = 1024`) for `v4-m512` + GPU pack.
  - Rectangular `RESHAPE` view validation (contiguous zero-offset admitted; non-zero offset, `GGML_OP_VIEW`, mismatched type/data rejected).
- **Backend Ops Conformance (`test-backend-ops -b Vulkan0`):**
  - `-o MUL_MAT`: **3/3 backends OK (100%)**
  - `-o MUL_MAT_ID`: **3/3 backends OK (100%)**
- **NaN Watchdog Verification (`GGML_XDNA_INJECT_NAN=1`):** Confirmed `[ggml-xdna] WARN: GPU NaN/Inf watchdog triggered (mode=1); falling back to Vulkan` triggers cleanly on the deferred end-of-graph readback and recomputes cleanly on Vulkan.
- **Dense Non-Regression (`Gemma 4 E4B Q4_K_M`, `-r 2 -fa 1`):**

| Configuration | `pp512` (tok/s) | vs. Stock | `pp2048` (tok/s) | vs. Stock | `tg128` (tok/s) | vs. Stock |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock Vulkan | 744.10 | — | 726.14 | — | 23.90 | — |
| WP-24 (pinned compute, `8.0M`) | 930.45 | +25.04% | 915.33 | +26.05% | 22.27 | -6.82% |
| WP-24 (pinned compute, `1.0M`) | 939.97 | +26.32% | 920.54 | +26.77% | 22.10 | -7.53% |
| **WP-24 (final unpinned + deferred WD, `1.0M`)** | **979.88** | **+31.69%** | **975.45** | **+34.33%** | **23.38** | **-2.18%** |

- **Rectangular `RESHAPE` Coverage (`Devstral Small 2 24B MXFP4`):** Dispatches **277/277** eligible projections per `pp512` pass (100% coverage including all `4096×5120` `attn_output` `RESHAPE` nodes).

### Gate G24B — Wave32 `BFP16_XDNA2` Decode, `OLMoE` Auto-Bypass, & 80 GB Memory Guard

- **Wave32 `BFP16_XDNA2` `M = 1` GEMV (`GGML_VK_PERF_LOGGER=1` on `NemoChonk` shapes):**

| Shape (`N × K`, `M = 1`) | Stock `Q8_0` (µs) | Upgraded Wave32 `BFP16_XDNA2` (µs) | Delta |
| :--- | ---: | ---: | ---: |
| `9216 × 3072` | 446.67 | **406.10** | **-9.08% (faster)** |
| `3072 × 3072` | 157.09 | **142.50** | **-9.29% (faster)** |
| `3072 × 1536` | 82.12 | **74.00** | **-9.89% (faster)** |
| `1536 × 3072` | 79.24 | **74.14** | **-6.44% (faster)** |
| `3072 × 4096` | 190.70–209.09 | **182.92** | **-4.08%..-12.52% (faster)** |

- **`OLMoE-1B-7B-0924-Instruct-Q4_K_M` (`auto` mode, `xdna-ctl bench --compare --energy --trace -r 2`):**
  - Catalog: `none` | NPU dispatches: **`0`** | Warnings/Fallbacks/Errors: **`0/0/0`** | PRIME: **`0.000 GiB`**
  - `pp512`: `1259.39` vs. `1266.95` (`-0.60%`) | `pp2048`: `1175.16` vs. `1188.14` (`-1.09%`) | `tg128`: `94.40` vs. `95.37` (`-1.01%`)
  - Logits (`512` prefill + 2 greedy decode steps): **BYTE-IDENTICAL** (`21999 → 273 → 1046`).
- **80 GB Memory & 64K Context Guard (`NemoChonk-Nano-95B-A7B-Preview`, 49.70 GiB):**
  - Peak `PRIME` mapped: **`3.897 GiB`** (`4,184,735,744 B`, `~4.04 GiB` incl. reserves vs. `8.0 GiB` target and `18.0 GiB` ceiling; `0` BO evictions).
  - 64K context (`llama-cli -c 65536 -ngl 99 -fa on`): `SwapFree` `5,830,168 → 5,830,336 kB` (**`0 MiB` swap growth**), `MemAvailable` `70.8 GiB` after exit (`~20 GiB` free during load), `0` warnings/errors.

### Gate G24C — End-to-End 80 GB MoE A/B Results & Parity

See per-model benchmark reports:
- [`docs/benchmarks/qwen4-35b-a3b.md`](../docs/benchmarks/qwen4-35b-a3b.md)
- [`docs/benchmarks/mistral-5-nano-95b-a7b.md`](../docs/benchmarks/mistral-5-nano-95b-a7b.md)

| Model | Workload | Stock tok/s | Hybrid tok/s | Throughput Δ | Stock J/tok | Hybrid J/tok | Energy Δ | Parity (512 + 2 decode) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`Qwen4-35B-A3B`** *(cold STAPM, `-r 2`)* | `pp512` | 319.61 | **339.03** | **+6.07%** | 0.1315 | **0.1204** | **-8.46%** | **3/3 exact greedy** (`79046→2424→86569`, cos `0.9965/0.9921/0.9948`) |
| **`Qwen4-35B-A3B`** *(cold STAPM, `-r 2`)* | `pp2048` | 311.75 | **329.80** | **+5.79%** | 0.1409 | **0.1097** | **-22.18%** | — |
| **`Qwen4-35B-A3B`** *(cold STAPM, `-r 2`)* | `tg128` | 18.85 | **19.22** | **+1.98%** | 1.9328 | **1.8753** | **-2.98%** | — |
| **`Qwen4-35B-A3B`** *(28 W steady, deferred WD)* | `pp512` / `pp2048` / `tg128` | 307.62 / 303.19 / 18.80 | **316.73 / 308.50 / 19.01** | **+2.96% / +1.75% / +1.11%** | 0.1008 / 0.1010 / 1.5997 | **0.0921 / 0.0925 / 1.4734** | **-8.63% / -8.47% / -7.89%** | — |
| **`NemoChonk-Nano-95B`** *(fresh `-fa 1`)* | `pp512` | 125.40 | **139.57** | **+11.30%** | — | — | — | **3/3 exact greedy** (`1044→19756→76281`, cos `0.9952/0.9957/0.9990`) |
| **`NemoChonk-Nano-95B`** *(28 W steady, `-r 2`)* | `pp512` / `pp2048` / `tg128` | 124.64 / 126.20 / 11.41 | 121.10 / 120.75 / **11.11** | -2.84% / -4.32% / **-2.58%** | 0.2249 / 0.2220 / 2.4540 | 0.2314 / 0.2322 / **2.5198** | +2.92% / +4.61% / **+2.68%** | — |

#### Amdahl's Law Analysis on Hyper-Sparse Linear-Attention MoEs

Direct `GGML_VK_PERF_LOGGER` profiling explains why `Qwen4-35B-A3B-UD-Q4_K_XL` and `NemoChonk-Nano-95B-A7B` exhibit lower prefill percentage speedups than pure dense models (`Devstral 24B` `+84.9%`, `Gemma 4 E4B` `+34.3%`):
- On **`NemoChonk-Nano-95B`**, only **`18.0%`** (`733 ms / 4,078 ms`) of stock Vulkan `pp512` time is spent in 2D dense `Q8_0` `MUL_MAT`; the remaining **`82.0%`** is spent in 512-expert `MXFP4` `MUL_MAT_ID` (`30%`), 32 GDP `MUL_MAT f32/bf16` (`30%`), and `GATED_DELTA_NET`/`SSM_CONV`/`CONCAT`/`TANH` (`22%`). With the NPU accelerating the `18.0%` slice by ~2.5×, the theoretical Amdahl ceiling is `+11.9%` — nearly matched under fresh `-fa 1` (`+11.30%`), while sustained 28 W STAPM is sensitive to the ~240 Vulkan↔NPU split boundaries.
- On **`Qwen4-35B-A3B`**, `Q8_0` 2D dense `MUL_MAT` accounts for `~19%` of prefill time (`30` DeltaNet layers + `40×256` `MUL_MAT_ID` + `20.5B` PLE `GET_ROWS` take ~81%), yet WP-24 still wins across **every single workload (`pp512`, `pp2048`, `tg128`) and energy metric (`-8.5%` to `-22.2%` PPT `J/tok`)**. WP-25 Mode 2 spatial co-dispatch (`gate_shexp ‖ up_shexp`, `attn_k ‖ attn_v`) targets further reduction of `Qwen4` handoff latency.
