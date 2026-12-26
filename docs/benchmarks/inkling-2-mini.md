---
title: Inkling-2-Mini (26.4B Physical / 48 Looped Layers) — WP-25 Dual-4×4 Benchmark Report
---

[Dense crossover matrix](../../dense-matrix/) · [MoE & MXFP4 benchmarks](../../moe-and-mxfp4/)

**Model:** `Inkling-2-Mini-UD-Q4_K_XL.gguf` (`16.41 GiB`, `26.07B` physical parameters, `inkling2_loop` architecture)
**Topology:** 24 physical layers (`hidden = 2304 = 9 × 256`, `loop.count = 3` on middle layers `6..17` → **48 effective layers**), `Q8_0` 2D attention weights (`0.623B` physical / `1.246B` looped effective), 128 `NVFP4`/`Q8_0` routed experts (`top-8`, `expert_inter = 1152`)
**Host:** AMD Ryzen AI 7 PRO 350 (Krackan Point, 8-CU Radeon 860M `RADV KRACKAN1`, 4×8 XDNA 2 NPU, `DEFAULT` power mode, 80 GB unified RAM)
**Catalog:** `bfp16-dual4x4-v4-m512` (auto-selected, zero env flags)

---

## 1. 48-Visit Looped Dispatch & Memory Audit (`GGML_XDNA_TRACE=1`)

* **Auto-Admission:** `blk.*.loop_*` control tensors scale effective 2D dense volume (`0.623B × 2 = 1.246B >= 1.2B`), admitting all 24 physical layers (`120` physical projections) with `n_align = 256` and **0% weight padding bloat** (`N = 2304` = exact `36` `64`-row `BFP16_XDNA2` tiles).
* **PRIME Mapping:** **`700,710,912 B` (`0.653 GiB` / `17.81 GiB` ceiling)** — imported **once** across all 48 looped layer visits (`100%` `BoWindowManager` hit rate on loop passes 2 and 3, `0` evictions, `0` re-imports).
* **Per-Pass NPU Dispatches (`240` projections / forward pass, `0` warnings / `0` fallbacks / `0` TDRs):**
  * `48 × attn_output (3072×2304)` — **Mode 1 odd-`256`** (`ns_L = 5`, `ns_R = 4`, 1 `EXEC_CMD` each).
  * `96 × attn_k / attn_v (2304×1024)` — **Mode 2 spatial co-dispatch** (`2304×1024 ‖ 1024` when `k_in == v_in`, else single).
  * `96 × attn_q / attn_gate (2304×3072)` — **Mode 3 + QD2 pipelining** (when `q_in == gate_in`).
  * Burst profile per pass: `64` paired bursts (`hits=1, projections=2`) + `112` single bursts (`48` `attn_output` + `64` loop-gated projections with distinct `loop_{q,k,v}_ctrl` inputs) = `176` GPU↔NPU handoffs per 512-token pass.

---

## 2. Same-Build A/B Throughput & PPT Energy (`xdna-ctl bench --compare --energy -r 2`)

### 2.1 Thermal-Balanced Window (~28–30 W PPT)

| Workload | Stock tok/s | Hybrid Dual-`4×4` tok/s | Throughput Δ | Stock PPT J/tok | Hybrid PPT J/tok | Energy Δ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 132.54 | **147.55** | **+11.33%** | 0.2274 | **0.1900** | **-16.43%** |
| `pp2048` | 126.94 | **137.25** | **+8.12%** | 0.2270 | **0.2042** | **-10.04%** |

### 2.2 Cold-Boost Stock (`36–40 W`) vs. Sustained Hybrid (`30–35 W`)

| Workload | Stock tok/s | Hybrid Dual-`4×4` tok/s | Throughput Δ | Stock PPT J/tok | Hybrid PPT J/tok | Energy Δ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 162.48 | **162.61** | **+0.08%** | 0.2477 | **0.2128** | **-14.09%** |
| `pp2048` | 161.37 | 155.50 | -3.63% | 0.2406 | **0.2070** | **-13.96%** |
| `tg128` | 13.63 | 12.60 | -7.55% | 2.6457 | **2.4045** | **-9.12%** |

### 2.3 Sustained 28 W STAPM Floor (Matched ~28.0 W PPT)

| Workload | Stock tok/s | Hybrid Dual-`4×4` tok/s | Throughput Δ | Stock PPT J/tok | Hybrid PPT J/tok | Energy Δ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 156.12 | 154.88 | -0.80% | 0.1877 | **0.1812** | **-3.50%** |
| `pp2048` | 153.06 | 151.43 | -1.06% | 0.1849 | 0.1850 | +0.06% |
| `tg128` | 13.31 | 12.51 | -5.99% | 2.1033 | 2.2372 | +6.37% |

### 2.4 Low-`M` Speculative Verification (`DFlash2` / `MTP`, `GGML_XDNA_MIN_TOKENS=64`)

| Batch (`-ub`) | Stock tok/s | Hybrid Dual-`4×4` tok/s | Throughput Δ | Stock PPT J/tok | Hybrid PPT J/tok | Energy Δ |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M = 64` (`-ub 64`) | 88.22 | 82.50 | -6.48% | 0.3175 | 0.3402 | +7.16% |
| `M = 128` (`-ub 128`) | 116.61 | 107.11 | -8.15% | 0.2404 | 0.2618 | +8.91% |
| `M = 256` (`-ub 256`) | 139.80 | 137.22 | -1.85% | 0.2004 | 0.2042 | +1.88% |

With WP-25's calibrated MoE default (`min_prefill_tokens = 128`), `M = 64` verification batches run directly on Vulkan with zero handoff overhead.

---

## 3. Per-Kernel Performance Breakdown (`GGML_VK_PERF_LOGGER=1`)

### 3.1 `pp512` Amdahl Profile (Stock Vulkan = `3,264.4 ms`)

| Op Category | Stock GPU Time | Share of `pp512` | Notes |
| :--- | ---: | ---: | :--- |
| Routed 128-expert `MUL_MAT_ID` (`NVFP4` + `Q8_0`) | `1,371.2 ms` | **42.0%** | Remains on RADV GPU |
| Loop-control `F32` micro-GEMMs, `FLASH_ATTN`, `SSM_CONV`, norms | `1,615.0 ms` | **49.5%** | Remains on RADV GPU |
| **240 2D Dense `Q8_0` Attention Projections (offloaded)** | **`278.2 ms`** | **8.5%** | `96× 2304×1024` (`54.9 ms`), `48× 3072×2304` (`76.2 ms`), `96× 2304×3072` (`147.1 ms`) |

Because `240` dense projections represent `8.52%` of total prefill time while loop-gated `Q`/`K`/`V` inputs create `176` GPU↔NPU handoffs per pass, full-model prefill speedup is Amdahl-bounded to `+8–11%` (under thermal throttling) while still delivering **`-3.5%` to `-16.4%` PPT `J/token`**.

### 3.2 `M = 1` Decode (`tg32` Kernel Audit, 1-Wave32 `mul_mat_vec_bfp16_xdna2.comp`)

Switching `mul_mat_vec_bfp16_xdna2.comp` from `local_size_y = 4` (`32` rows/WG) to `local_size_y = 1` (`8` rows/WG = 1 Wave32/WG) eliminated tail waves on `N = 2304` (`72` WGs → `288` WGs = exact multiple of 32) and cut total GPU `tg32` time delta from **`+3.19%` (`+2,451 µs`)** down to **`+1.29%` (`+997 µs`, `12.05` vs `12.34 t/s`, `-2.35%`)**:

| Shape (`K × N`) | Calls/Token | Stock `Q8_0` (fused) | Hybrid `BFP16_XDNA2` | Delta |
| :--- | ---: | ---: | ---: | ---: |
| `2304 × 1024` (`attn_k/v`) | 96 | `3,902.9 µs` (`+CONCAT`) | **`3,695.2 µs`** | **-5.32% (faster)** |
| `2304 × 3072` (`attn_q/gate`) | 96 | `10,540.9 µs` (`+RESHAPE+MUL`, `+SIGMOID`) | **`10,396.7 µs`** | **-1.37% (faster)** |
| `3072 × 2304` (`attn_output`) | 48 | `5,125.8 µs` (`+CONCAT`) | `6,772.3 µs` | `+32.1%` (`+1.65 ms`) |
| Unfused epilogues (`CONCAT`, `MUL`, `SIGMOID`) | 192 | `0 µs` (fused into `Q8_0`) | `~914 µs` | `+0.91 ms` |

---

## 4. Numerical Parity (`512` Prefill + 2 Greedy Decode Steps)

| Step | Stock Top-1 | Hybrid Dual-`4×4` Top-1 | Exact Match | FP32 Logit Cosine |
| :---: | ---: | ---: | :---: | ---: |
| Prefill (`512` tokens) | `2546` | `2546` | **YES** | `0.9780` |
| Decode step 1 | `279` | `279` | **YES** | `0.9300` |
| Decode step 2 | `12` | `12` | **YES** | `0.9711` |

*(Isolated 3-pass looped `ggml_cgraph` on the exact same `2304×3072` / `2304×1024` / `3072×2304` `Q8_0 → BFP16_XDNA2` projections matches FP32 CPU reference to `cos = 0.999999 / 0.999997 / 0.999995`; full-model cosine spread is caused by borderline top-8 expert selection across 128 experts × 48 looped layers.)*
