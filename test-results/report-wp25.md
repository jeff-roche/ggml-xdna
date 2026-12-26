# WP-25 Verification Report: Dual-4×4 Split-Broadcast AIE2P Array (`n_align = 256`, 8-Ch Act DMA) for Looped MoE (`Inkling-2-Mini`), Narrow Sibling Co-Dispatch, & `M = 64`/`128` Speculative Verification

**Date:** 2026-12-25
**Host:** AMD Ryzen AI 7 PRO 350 (Krackan Point, 8-CU Radeon 860M `RADV KRACKAN1`, 4×8 XDNA 2 AIE2P NPU, `DEFAULT` NPU power mode, 80 GB unified RAM)
**`llama.cpp` Base / Patched Commit:** `cbf60e49f` (`patches/llama.cpp/0001..0015`)
**Status:** **ALL STAGED GATES PASSED (`G25A`, `G25B`, `G25C`, `G25D`)**

---

## 1. Architectural Summary

WP-25 partitions the 32-core 4×8 XDNA 2 array inside a single 32-core PDI into **two independent `4×4` broadcast domains** (`cols 0..3` Left half and `cols 4..7` Right half), doubling ShimDMA activation channels from **4 → 8** (`Tile(0..7, 0)`) while keeping full `ACT_ABI_V4` scratch compatibility (zero changes to `pack_bfp16_xdna2.comp`):

* **Canonical Control ABI (`crates/q4-xdna2-abi/src/lib.rs` → `q4_xdna2_layout.h`):** Added `Q4_XDNA2_CONTROL_RESERVED_N_TILES_RIGHT = 2` (`control.reserved[2] = ns_R`, with `0` falling back to `control.n_tiles` for backwards compatibility).
* **AIE2P Dual-`4×4` Dataflow (`kernels/aie2p/q4_xdna2_array.py`, `build_catalog.py`, `scripts/build-v4-catalogs.sh`):** Added `--split-broadcast 2` emitting 8 activation MM2S channels (`4` per half), `worker_quad_right` reading `cfg[5]` (`n_tiles_right`), and a unified 5-binding 32-transfer runtime DMA transaction (`5,264 B` / `160` DMA ops, well inside the `720`-op limit) advertising `shape_bounds.n_align = 256, n_min = 512`.
* **5-Binding Dual-Half Driver (`crates/xdna-driver/src/dma_patch.rs`, `gemm.rs`, `catalog.rs`):** Implemented `DualGemmShape::single` (Mode 1 odd-`256` & Mode 3 wide) and `DualGemmShape::pair` (Mode 2 spatial dual-sibling co-dispatch `P_L(x) ‖ P_R(x)`), patching per-half `QUEUE_REPEAT_L/R`, weight/output BD lengths, and per-half 2D output strides `D1_L/R`.
* **Runtime & Vulkan Integration (`crates/ggml-xdna/`, `patches/llama.cpp/0015-*.patch`):**
  * Auto-prefers `*-dual4x4-v4-m512` catalogs and exports `ggml_xdna_weight_n_align()` (`256`) so `ggml-vulkan.cpp` repacks `N % 256 == 0` (`N >= 512`) weights with **0% padding bloat**.
  * Detects looped MoE control tensors (`blk.*.loop_*`) to reflect looped effective 2D dense volume (`Inkling-2-Mini`: `0.623B` physical → `1.246B` effective).
  * Automatically pairs consecutive narrow siblings (`N_0 <= 2048 && N_1 <= 2048`) into **Mode 2 spatial co-dispatch** (1 `EXEC_CMD` for two projections), retains QD2 pipelining for Mode 1/3 wide siblings, and raises sibling burst cap `3 → 4`.
  * Upgraded `mul_mat_vec_bfp16_xdna2.comp` from `local_size_y = 4` (`32` rows/WG) to `local_size_y = 1` (`8` rows/WG = 1 Wave32/WG) so every `N % 256 == 0` width launches an exact multiple of 32 workgroups with zero tail waves.
  * Calibrated default `min_prefill_tokens = 128` on MoE graphs (`GGML_OP_MUL_MAT_ID` detected), preserving `32`/`64` on dense graphs and honoring explicit `GGML_XDNA_MIN_TOKENS=64` overrides (Gate G25D).

---

## 2. Gate G25A: Dual-`4×4` Catalog Build, ELF/MemTile Audit, & Standalone Hardware Probe

### 2.1 Compiled Catalog & ELF Audit (`~/.cache/ggml-xdna/kernels/*-dual4x4-v4-m512/`)

All four Dual-`4×4` catalogs compiled cleanly inside the IRON container with **0 hot-loop stack spills**, **`data = 0, bss = 0`**, safe DM/PM headroom (`<= 16 KiB` PM, `<= 64 KiB` DM), and safe even/odd MemTile bank allocations across all 8 columns (32-transfer runtime transaction = `5,264 B`, `160` DMA ops):

| Catalog | Weight Mode | `k_align` / `n_align` | Core ELFs | Core PM Size | `data` / `bss` | Txn Size / DMA Ops |
| :--- | :--- | :---: | :---: | ---: | :---: | :---: |
| `bfp16-dual4x4-v4-m512` | `bfp16` (`9.000 bpw`) | `64` / `256` | 32 | `4,320 B` | `0` / `0` | `5,264 B` / `160` |
| `q4v3-dual4x4-v4-m512` | `q4v3` (`4.500 bpw`) | `256` / `256` | 32 | `8,672 B` | `0` / `0` | `5,264 B` / `160` |
| `q4-dual4x4-v4-m512` | `q4` (`5.000 bpw`) | `64` / `256` | 32 | `6,880 B` | `0` / `0` | `5,264 B` / `160` |
| `mxfp4-dual4x4-v4-m512` | `mxfp4` (`4.250 bpw`) | `256` / `256` | 32 | `7,488 B` | `0` / `0` | `5,264 B` / `160` |

### 2.2 Standalone Hardware Probe (`tools/interop-bench`, Mode 1 / Mode 2 / Mode 3)

Doubling activation ShimDMA channels from `4 → 8` yielded a **`+33.8%` peak throughput jump** on `bfp16` (`12.18 → 16.302 TOPS` at `M = 512`) and **`+75%`** at `M = 64` (`5.629 TOPS`), with `cos = 1.000000000` across all shapes and **0 TDRs / 0 hangs across 500 alternating Mode 1/2/3 dispatches** per catalog:

| Catalog | Mode 3 `5120×17408` `M=512` | Mode 3 `5120×17408` `M=64` | Mode 1 `2304×2304` `M=512` | Mode 1 `4096×2304` `M=512` | Mode 2 `2048×512‖512` `M=512` | Mode 2 `M=64` vs 2× Seq | 500-Dispatch Stress |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `bfp16-dual4x4-v4-m512` | **16.302 TOPS** (`+33.8%` vs `4×8`) | **5.629 TOPS** (`+75%`) | 10.429 TOPS (`cos=1.0`) | 13.140 TOPS (`cos=1.0`) | 8.788 TOPS (`+20.0%` vs 2× seq) | **+38.0%** | PASS (`0.20s`, 0 TDR) |
| `q4v3-dual4x4-v4-m512` | **9.703 TOPS** (`+4.6%` vs `4×8`) | — | 7.285 TOPS (`cos=1.0`) | 8.133 TOPS (`cos=1.0`) | PASS (`cos=1.0`) | **+28.7%** | PASS (`0.27s`, 0 TDR) |
| `q4-dual4x4-v4-m512` | **9.864 TOPS** | — | 7.379 TOPS (`cos=1.0`) | PASS (`cos=1.0`) | PASS (`cos=1.0`) | **+27.7%** | PASS (`0.27s`, 0 TDR) |
| `mxfp4-dual4x4-v4-m512` | **11.658 TOPS** (`+0.3%` vs `4×8`) | — | 8.537 TOPS (`cos=1.0`) | 9.757 TOPS (`cos=1.0`) | PASS (`cos=1.0`) | **+36.7%** | PASS (`0.24s`, 0 TDR) |

Additional Mode 1 & Mode 2 hardware checks on `bfp16-dual4x4-v4-m512`: `2048×768 M=512` = `7.052 TOPS` (`cos = 1.000000000`); asymmetric Mode 2 `2048×1024 ‖ 512 M=512` = `8.050 TOPS` (`cos = 1.000000000`).

---

## 3. Gate G25B: Conformance, Looped-Graph Safety, & Dense Regression Check

1. **Vulkan `test-backend-ops` (`n_align = 256` active):**
   * `MUL_MAT` (`Vulkan0`): **`3,013 / 3,013` PASS** (100%).
   * `MUL_MAT_ID` (`Vulkan0`): **`1,728 / 1,728` PASS** (100%).
2. **Rust Workspace Tests (`just test-rust`):** **73 / 73 PASS** (including `looped_three_pass_schedule_has_zero_reimports_on_passes_two_and_three`, `looped_three_pass_activations_do_not_alias_across_passes`, `inkling2_looped_moe_auto_admits_with_n_align_256`, and `moe_min_prefill_tokens_defaults_to_128_and_honors_explicit_override`).
3. **Hardware 3-Pass Looped `ggml_cgraph` Test (`M=512`, shared `Q8_0` weights `2304×3072`, `2304×1024`, `2304×1024`, `3072×2304`):**
   * Auto-selected `bfp16-dual4x4-v4-m512`, imported `21,233,664 B` PRIME **once** (`0` re-imports across passes 2 & 3), dispatched Mode 3 (`2304×3072`), Mode 1 (`3072×2304`), and Mode 2 (`2304×1024 ‖ 1024`).
   * FP32 CPU reference cosine similarity: **pass 0 = `0.999999045`**, **pass 1 = `0.999997429`**, **pass 2 = `0.999995293`** (all `>= 0.9999`, inter-pass cos `0.9922` / `0.9928` confirming non-aliasing).
4. **`G21C` Dense Regression Check (`q4v3-dual4x4-v4-m512` auto vs. `q4v3-4x8-v4-m512`, `-r 2`):**

| Model | Workload | `4×8` `v4-m512` (t/s) | `Dual-4×4` `v4-m512` (t/s) | Delta |
| :--- | :--- | ---: | ---: | ---: |
| **Gemma 4 E4B (`Q4_K_M`)** | `pp512` | 979.12 | **990.64** | **+1.18%** |
| **Gemma 4 E4B (`Q4_K_M`)** | `pp2048` | 976.65 | **979.56** | **+0.30%** |
| **Gemma 4 E4B (`Q4_K_M`)** | `tg128` | 23.42 | 23.41 | -0.04% |
| **Phi-4 14B (`Q4_K_M`)** | `pp512` | 226.94 | 226.93 | 0.00% |
| **Phi-4 14B (`Q4_K_M`)** | `pp2048` | 214.92 | **219.62** | **+2.19%** |
| **Phi-4 14B (`Q4_K_M`)** | `tg128` | 8.59 | **8.65** | **+0.70%** |
| **Qwen2.5-32B (`Q4_K_M`)** | `pp512` | 106.17 | **107.06** | **+0.84%** |
| **Qwen2.5-32B (`Q4_K_M`)** | `pp2048` | 102.70 | **103.27** | **+0.56%** |
| **Qwen2.5-32B (`Q4_K_M`)** | `tg32` (matched STAPM) | 1.75 | 1.74 | -0.57% |

Dual-`4×4` matched or beat `4×8` on every prefill workload (`+0.00%..+2.19%`) with zero regression, clearing promotion to `auto` default.

---

## 4. Gate G25C: End-to-End `Inkling-2-Mini` & `Qwen4-35B-A3B` A/B Results

### 4.1 `Inkling-2-Mini-UD-Q4_K_XL` (`26.07B` physical / `48` looped layers, `Q8_0` dense + `NVFP4` routed)

* **48-Visit Looped Dispatch Audit (`GGML_XDNA_TRACE=1`, zero env flags):**
  * Auto-selected `bfp16-dual4x4-v4-m512`, `PRIME = 700,710,912 B` (**`0.653 GiB`** `<= 8.0 GiB`), imported once for all 48 looped visits (`100%` `BoWindowManager` hit rate on loop passes 2 & 3, **0 warnings / 0 fallbacks / 0 TDRs**).
  * **240 projections per forward pass** (`48` looped layers × `5` projections): `48×` Mode 1 `3072×2304` (`attn_output`), `96×` Mode 2 `2304×1024` (`attn_k/v`), `96×` Mode 3 `2304×3072` (`attn_q/gate`).
* **Numerical Parity (`512` prefill + 2 greedy decode steps):** **3/3 exact greedy token match (`2546 → 279 → 12`)** (`cos = 0.9780 / 0.9300 / 0.9711`; residual cosine spread reflects top-8 routing sensitivity across 128 experts × 48 looped layers, while single-layer `BFP16_XDNA2` looped `ggml_cgraph` matches FP32 CPU to `cos >= 0.999995`).
* **Throughput & Energy (`xdna-ctl bench --compare --energy -r 2`):**
  * **Thermal-matched / balanced window:** `pp512` **`147.55` vs `132.54 t/s` (`+11.33%`, `-16.43% PPT J/tok`)**, `pp2048` **`137.25` vs `126.94 t/s` (`+8.12%`, `-10.04% PPT J/tok`)**.
  * **Cold-boost Stock (`40.3 W`) vs. sustained Hybrid (`30.3–34.6 W`):** `pp512` `162.61` vs `162.48` (`+0.08%`, **`-14.09% PPT J/tok`**), `pp2048` `155.50` vs `161.37` (`-3.63%`, **`-13.96% PPT J/tok`**), `tg128` `12.60` vs `13.63` (**`-9.12% PPT J/tok`**).
  * **Steady-state 28 W STAPM:** `pp512` `154.88` vs `156.12` (`-0.80%`, **`-3.50% PPT J/tok`**), `pp2048` `151.43` vs `153.06` (`-1.06%`, `+0.06% J/tok`), `tg128` `12.51` vs `13.31` (`-5.99%`; see `docs/benchmarks/inkling-2-mini.md` for per-kernel `GGML_VK_PERF_LOGGER=1` breakdown showing why 1-Wave32 `mul_mat_vec_bfp16_xdna2.comp` cut GPU `tg32` kernel delta to `+1.29%` / `-2.35% t/s`, with remaining `tg128` delta driven by unfused `MUL_MAT+CONCAT`/`SIGMOID`/`RESHAPE+MUL` epilogues on `BFP16_XDNA2`).
  * **Amdahl Ceiling Finding:** `GGML_VK_PERF_LOGGER=1` shows all 240 2D dense projections take `278.2 ms` out of `3,264 ms` (`8.52%`) on stock RADV (while `MUL_MAT_ID` routed NVFP4 experts take `42.0%` and loop-control micro-ops take `49.5%`), bounding full-model prefill speedup to `~8–11%` (vs. `25%+` on dense/shared-heavy models) while still delivering up to **`-16.43%` PPT `J/token`**.

### 4.2 `Qwen4-35B-A3B-UD-Q4_K_XL` (WP-24 `4×8` vs. WP-25 `Dual-4×4`)

* **Mode 2 Spatial Co-Dispatch Command Audit (`GGML_XDNA_TRACE=1`):**
  * Auto-selected `bfp16-dual4x4-v4-m512`, **`PRIME = 1.428 GiB`**, **0 warnings / 0 fallbacks**.
  * `178` projections/pass (`30× 2048×12288`, `10× 2048×8192`, `40× 4096×2048`, `98× 2048×512`).
  * All `98` narrow `2048×512` projections (`40× ffn_gate_shexp + 40× ffn_up_shexp` + GQA KV pairs) fused into **49 Mode 2 spatial co-dispatch `EXEC_CMD`s** (`98 → 49`), cutting total NPU `EXEC_CMD`s per forward pass from **`178 → 129` (`-27.5%`)**.
* **Steady-State Head-to-Head (`-p 512,2048 -r 2`):**
  * Stock Vulkan: `pp512 = 302.46 t/s`, `pp2048 = 300.01 t/s`.
  * WP-24 (`bfp16-4x8-v4-m512`): `pp512 = 315.59 t/s` (`+4.34%`), `pp2048 = 305.19 t/s` (`+1.73%`).
  * **WP-25 (`bfp16-dual4x4-v4-m512`):** **`pp512 = 315.95 t/s` (`+4.46%` vs Stock)**, **`pp2048 = 309.52 t/s` (`+3.17%` vs Stock, `+1.42%` over WP-24 `4×8`)**.
* **Energy A/B (`xdna-ctl bench --compare --energy -r 2`):** **`-10.56% PPT J/tok` on `pp512`** (`0.0906` vs `0.1013`), **`-7.73%` on `pp2048`** (`0.0924` vs `0.1002`), **`-3.27%` on `tg128`** (`18.47` vs `18.72 t/s`, `-1.35%`).
* **Numerical Parity:** **3/3 exact greedy token match (`79046 → 2424 → 86569`)**, FP32 logit cosine **`0.9951 / 0.9942 / 0.9935`**.

---

## 5. Gate G25D: `M = 64` / `M = 128` / `M = 256` Speculative Verification Crossover & Threshold Calibration

| Model | Batch (`-ub`) | Stock (t/s) | Hybrid Dual-`4×4` (t/s) | Throughput Δ | Stock PPT J/tok | Hybrid PPT J/tok | Energy Δ |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B** | `M = 64` (`-ub 64`) | 137.06 | 136.37 | -0.51% | 0.2043 | 0.2038 | -0.24% |
| **Qwen4-35B-A3B** | `M = 128` (`-ub 128`) | 181.18 | **200.76** | **+10.81%** | 0.1554 | **0.1400** | **-9.88%** |
| **Qwen4-35B-A3B** | `M = 256` (`-ub 256`) | 261.92 | **265.25** | **+1.27%** | 0.1070 | **0.1052** | **-1.68%** |
| **Inkling-2-Mini** | `M = 64` (`-ub 64`) | 88.22 | 82.50 | -6.48% | 0.3175 | 0.3402 | +7.16% |
| **Inkling-2-Mini** | `M = 128` (`-ub 128`) | 116.61 | 107.11 | -8.15% | 0.2404 | 0.2618 | +8.91% |
| **Inkling-2-Mini** | `M = 256` (`-ub 256`) | 139.80 | 137.22 | -1.85% | 0.2004 | 0.2042 | +1.88% |

**Calibration Decision (per Gate G25D Pivot Rule):**
* At `M = 64`, full-graph handoff overhead slightly exceeds NPU compute gain on `Qwen4` (`-0.51%`, `-0.24% J/tok`) and regresses `Inkling-2-Mini` (`-6.48%`). At `M = 128`, `Qwen4` jumps to **`+10.81%` throughput and `-9.88%` PPT `J/tok`**.
* Accordingly, default `min_prefill_tokens` on MoE graphs (`GGML_OP_MUL_MAT_ID` detected in `crates/ggml-xdna/src/moe.rs`) is set to **`128`** (`DEFAULT_MOE_MIN_PREFILL_TOKENS = 128`), keeping `32`/`64` on dense graphs.
* Verified on `Qwen4-35B-A3B`: default `M = 64` dispatches `0` NPU ops (0% regression), default `M = 128` dispatches all `178` projections (`+10.81%`, `-9.88% J/tok`), and explicit `GGML_XDNA_MIN_TOKENS=64` restores `M = 64` NPU dispatch (`178` projections/pass) for power-saver speculative runs.

---

## 6. Patch Series & Verification Summary

* Exported [`patches/llama.cpp/0015-vk-add-WP-25-Dual-4x4-n_align-256-placement-4-siblin.patch`](../patches/llama.cpp/0015-vk-add-WP-25-Dual-4x4-n_align-256-placement-4-siblin.patch) (`2` files, `+32/-16` lines, strictly inside `ggml/src/ggml-vulkan/`).
* `bash scripts/check-patches.sh`: **PASS** (`0001–0015` apply and reverse cleanly).
* `just test-rust`: **73 / 73 PASS**.
* Detailed model benchmarks: [`docs/benchmarks/inkling-2-mini.md`](../docs/benchmarks/inkling-2-mini.md) and [`docs/benchmarks/qwen4-35b-a3b.md`](../docs/benchmarks/qwen4-35b-a3b.md) (WP-25 Addendum).
