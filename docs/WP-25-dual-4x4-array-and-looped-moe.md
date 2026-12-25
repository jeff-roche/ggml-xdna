# WP-25: Dual-4×4 Split-Broadcast AIE2P Array (`n_align = 256`, 8-Ch Act DMA) for Looped MoE (`Inkling-2`), Narrow Sibling Co-Dispatch, & `M = 64` Speculative Verification

## Context & Motivation

While [WP-24](WP-24-moe-subspace-hybrid-offload.md) unlocks 2D dense and shared-expert (`shexp`) hybrid offload on `512`-aligned MoEs (`Qwen4-35B-A3B`, `Mistral 5 Nano 95B-A7B`), today's 8-column `v4-m512` AIE2P topology ([`q4_xdna2_array.py`](../kernels/aie2p/q4_xdna2_array.py), [`dma_patch.rs`](../crates/xdna-driver/src/dma_patch.rs)) has a hard architectural constraint:
* All 8 columns share **one 8-wide stream-switch activation broadcast** per row slice (`4` MM2S channels on `Tile(0, 2, 4, 6; 0)`), driven by a single shared ShimDMA replay count `QUEUE_REPEAT = (N / 64 / 8) - 1`.
* Because every column attached to an AIE2P stream-switch broadcast must consume the exact same number of packets to avoid backpressure deadlock, **every offloaded matrix must satisfy `N % 512 == 0` (`n_align = 512`)**, while **4 of XDNA 2's 8 secondary ShimDMA MM2S channels (`Tile(1, 3, 5, 7; 0)`) sit completely idle**.

On our 80 GB unified-memory Krackan Point host (`AMD Ryzen AI 7 PRO 350`, 8-CU `Radeon 860M`, 4×8 XDNA 2 NPU), this leaves three major MoE throughput and power wins unrealized:

1. **Looped MoEs with Odd-`256` Hidden Widths (`Inkling-2-Mini`, `26.4B` physical / `3.4B` active / `5.4B` looped):**
   * `Inkling-2-Mini` (`~16.5 GiB` in `Q4`, `~28 GiB` in lossless `Q8_0`—100% resident in 80 GB RAM with 128K context) stores 24 physical layers and **loops middle layers `6..17` three times per token** (48 effective layer applications from 24 stored weight sets), yielding **3× NPU prefill compute per byte of `PRIME`** and a 100% [`BoWindowManager`](../crates/xdna-driver/src/bo_window.rs) hit rate.
   * However, `Inkling-2-Mini` uses **`hidden_size = 2304 = 9 × 256` (`36` tiles of `64`, `2304 % 512 == 256 != 0`)** (`expert_inter = 1152`), so every projection returning to `hidden_size` (`attn_output`, shared/dense `down`) is **100% rejected** by `n_align = 512`.
2. **Narrow `N = 512` Shared-Expert & GQA KV Sibling Pairs (`Qwen4-35B-A3B`):**
   * `Qwen4-35B-A3B` uses `moe_intermediate_size = 512`, so `ffn_gate_shexp` (`2048×512`) and `ffn_up_shexp` (`2048×512`) (as well as GQA `attn_k` / `attn_v` at `N = 512..1024`) execute only `ns = 1` stripe per column across 8 columns—requiring 2 separate commands (even at QD2) and streaming the packed activations twice across all 8 columns.
3. **`M = 64` Built-In `MTP` & `Tree-DFlash2` Speculative Verification Batches:**
   * `Qwen4`, `Mistral 5 Nano` (3-token `MTP` + `Tree-DFlash2`), and `Inkling-2-Mini` (`DFlash2`) generate long reasoning traces (10K–200K tokens) and verify candidate trees of `M = 32..64` tokens per target step. At `M = 64` (`token_tiles = 1`), 4-channel activation DMA limits standalone NPU throughput to `1.3–3.2 TOPS` ([WP-19](../test-results/report-wp19.md)); doubling activation ShimDMA bandwidth to **8 channels** plus spatial sibling co-dispatch raises small-`M` efficiency for speculative verification bursts.

## Key Hardware Insight: Deadlock-Free Dual-`4×4` Split-Broadcast Topology

Across XDNA 2's 8 shim tiles `Tile(0..7, 0)`, there are **16 MM2S channels** (2 per shim tile) and **16 S2MM channels**:
* Partition the 32-core 4×8 array into **two independent `4×4` broadcast domains** inside **one single 32-core PDI**:
  * **Left `4×4` (`cols 0..3`, 16 cores):** 4 weight MM2S channels (`Tile(0..3, 0)`) + 4 row-sliced activation MM2S channels (`Tile(0..3, 0)`, broadcast across `cols 0..3` only, with `QUEUE_REPEAT_L = ns_L - 1`) + 4 output S2MM channels (`Tile(0..3, 0)`).
  * **Right `4×4` (`cols 4..7`, 16 cores):** 4 weight MM2S channels (`Tile(4..7, 0)`) + 4 row-sliced activation MM2S channels (`Tile(4..7, 0)`, broadcast across `cols 4..7` only, with `QUEUE_REPEAT_R = ns_R - 1`) + 4 output S2MM channels (`Tile(4..7, 0)`).
* Using a **single unified 5-binding command template (`[scratch, w_L, out_L, w_R, out_R]`, matching the 5-binding `GemmKernel::submit` envelope already proven in [`gemm.rs`](../crates/xdna-driver/src/gemm.rs))** and **one reserved word in `Q4Xdna2GemmControl` (`n_tiles_right`)** so workers on `col < 4` loop `ns_L` times and workers on `col >= 4` loop `ns_R` times while reading the **exact same `ACT_ABI_V4` packed scratch planes** (zero extra GPU packing!), one PDI natively executes **three modes with zero reloads**:
  1. **Mode 1 — Odd-`256` Single Matrix (`N % 256 == 0`, e.g., `Inkling-2-Mini` `N = 2304`):** For `N = 2304` (`36` tiles), `ns_L = 5` (`1,280` rows on `cols 0..3`) and `ns_R = 4` (`1,024` rows on `cols 4..7`), with `w_R` offset by `left_weight_bytes`, `out_R` offset by `1280 * 4` bytes, and both halves using 2D output stride `D1 = N - 1` (`2303`). **Zero weight padding, zero stream-switch stalls, 100% 32-core utilization in 1 `EXEC_CMD`.**
  2. **Mode 2 — Spatial Dual-Sibling Co-Dispatch (`P_L(x) ‖ P_R(x)` in 1 `EXEC_CMD`):** Two `N % 256 == 0` siblings sharing packed input `x` (e.g., `Qwen4` `ffn_gate_shexp` `2048×512` on Left `4×4` w/ `ns_L = 2`, `D1_L = 511` ‖ `ffn_up_shexp` `2048×512` on Right `4×4` w/ `ns_R = 2`, `D1_R = 511`; or `attn_k` ‖ `attn_v`) bind `(w_gate, out_gate)` to `(1, 2)` and `(w_up, out_up)` to `(3, 4)` and complete in **a single `EXEC_CMD`**. *(Future extension: pointing `Right` activation BDs at a second scratch group also enables Dual-Expert `(e_L, e_R)` hot-expert co-dispatch for `N = 768` fine-grained routed experts.)*
  3. **Mode 3 — Wide `N % 512 == 0` Single Matrix:** `ns_L == ns_R = N / 512`, matching existing `4×8` striping while **doubling activation ShimDMA channels from `4 → 8`**.

## Goal

Build and ship the **Dual-`4×4` Split-Broadcast `v4-m512` catalogs** (`{q4v3,bfp16,q4}-dual4x4-v4-m512`, plus `mxfp4` after [WP-23](WP-23-mxfp4-native-support.md)) and spatial sibling planner so:
1. **`Inkling-2-Mini (26.4B, 3× looped)`** auto-routes its `N = 2304` 2D projections to XDNA 2 and achieves strong `pp512`/`pp2048` throughput and `J/token` wins over stock Vulkan;
2. **`Qwen4-35B-A3B`** spatially fuses narrow `2048×512` `shexp` and `attn_k`/`attn_v` siblings into single `EXEC_CMD`s, cutting NPU command count and improving `pp512` and `M = 64` speculative verification efficiency;
3. **`tg128` decode stays within `-3.0%`** of stock Vulkan with zero regressions on the 15-model dense benchmark matrix.

## Non-Negotiable Constraints

* **Single-copy weights & 0% padding bloat:** `N = 2304` (`36 × 64`) repacks into exact `36` `64`-row super-blocks/tiles (`4.500 bpw` `q4v3`, `4.250 bpw` `mxfp4`, `9.000 bpw` `bfp16`) with **zero dummy row padding** so Vulkan `M = 1` decode reads zero wasted bytes.
* **Single source of truth for ABI:** Define Dual-`4×4` control fields in [`crates/q4-xdna2-abi/src/lib.rs`](../crates/q4-xdna2-abi/src/lib.rs) (`#[repr(C)]`) and regenerate `q4_xdna2_layout.h` via `cbindgen`. Preserve `ACT_ABI_V4` scratch compatibility so `pack_bfp16_xdna2.comp` requires zero changes.
* **18 GiB `amdxdna` BO ceiling & NaN Watchdog preserved:** Both `out_L` and `out_R` in Mode 2 spatial co-dispatch must pass `check_finite_xdna2.comp` (including per-16-row sentinel lanes across all 8 columns) with clean in-place Vulkan fallback.
* **Minimal `llama.cpp` diff:** Confine all upstream edits strictly to `ggml/src/ggml-vulkan/` and export as a clean numbered patch under `patches/llama.cpp/`.

## Deliverables

### 1. Canonical Dual-`4×4` Control ABI (`crates/q4-xdna2-abi/src/lib.rs`)
* Assign `Q4Xdna2GemmControl::reserved[2]` (or documented control word) as `n_tiles_right: u32` (`0` defaults to `n_tiles` for backwards compatibility with single-replay callers; explicit `ns_R` drives `cols 4..7` in Dual-`4×4` PDIs).
* Export updated `q4_xdna2_layout.h` via `cbindgen` with compile-time layout tests.

### 2. AIE2P Dual-`4×4` Array Dataflow & Catalogs (`kernels/aie2p/`)
* Extend [`q4_xdna2_array.py`](../kernels/aie2p/q4_xdna2_array.py) and [`build_catalog.py`](../kernels/aie2p/build_catalog.py) with `--split-broadcast 2` (`2 × 4` columns, `activation_slices = 4` per half = `8` `ObjectFifo` activation streams on `Tile(0..3, 0)` and `Tile(4..7, 0)`):
  * Pass static `is_right_half` (`col >= 4`) to `worker_quad` so `cols 0..3` iterate `ns = cfg[1]` and `cols 4..7` iterate `ns = cfg_right`.
  * Emit 32-transfer runtime transaction template (`8` ctrl + `8` act + `8` weight + `8` output = `160` DMA ops, well inside the `720`-op limit) with `shape_bounds.n_align = 256` (`n_min = 512`, i.e., `ns_L >= 1 && ns_R >= 1`).
* Audit compiled ELFs, MemTile bank allocations (verify even/odd MemTile banks fit `act + wt + out` cleanly across all 8 columns), core DM/PM limits (`<= 64 KiB` DM, `<= 16 KiB` PM), and static stack frames (`0` hot-loop spills).

### 3. Dual-Half ShimDMA Patcher & 5-Binding Driver (`crates/xdna-driver/`)
* Extend [`dma_patch.rs`](../crates/xdna-driver/src/dma_patch.rs) and [`gemm.rs`](../crates/xdna-driver/src/gemm.rs) (`RuntimeDma` & `DualGemmDispatch`):
  * Patch `QUEUE_REPEAT_L = ns_L - 1` on `act` transfers `0..4` (`cols 0..3`) and `QUEUE_REPEAT_R = ns_R - 1` on `act` transfers `4..8` (`cols 4..7`).
  * Patch per-column weight BD lengths (`ns_L * k_tiles * tile_bytes` for `cols 0..3`, `ns_R * k_tiles * tile_bytes` for `cols 4..7`), output BD lengths, and per-half output `D1` strides (`D1_L = stride_L - 1`, `D1_R = stride_R - 1`).
  * Support both **single-tensor dispatch** (`N % 256 == 0`, binding `[scratch, w_L, out_L, w_R_view, out_R_view]` into one `[N, M]` output) and **dual-sibling dispatch** (`P_L ‖ P_R`, binding `[scratch, w_0, out_0, w_1, out_1]` into two disjoint `[N_0, M]` and `[N_1, M]` outputs, combinable with QD2 across two sibling pairs!).

### 4. Looped-Graph Verification, `N % 256 == 0` Placement, & Spatial Sibling Planner (`crates/ggml-xdna/`, `ggml/src/ggml-vulkan/`)
* Relax `ggml_vk_should_repack_q4v3_xdna2` (and `bfp16` / `mxfp4` shape policies) from `ne[1] % 512 == 0` to `ne[1] % 256 == 0` (`ne[1] >= 512`) whenever the active catalog declares `n_align == 256`.
* In `Runtime::run` (`crates/ggml-xdna/src/native_prefill.rs`), automatically pair co-dispatched narrow siblings sharing packed input `x` (`N_0 % 256 == 0`, `N_1 % 256 == 0`, e.g., `2048×512` `gate_shexp` + `up_shexp` or `attn_k` + `attn_v`) into a single Dual-`4×4` Mode 2 spatial command when `N_0 <= 2048 && N_1 <= 2048` (cutting command count in half!).
* Add a dedicated looped-weight graph test modeling `Inkling-2-Mini`'s 3-pass `layers 6..17` loop (same weight `ggml_tensor *` and `SlabKey` dispatched 3 times per `ggml_cgraph` against 3 distinct depth-mixed activation tensors) to guarantee zero activation-cache or graph-optimizer aliasing across loop passes.

### 5. `M = 64` Speculative Verification (`MTP` / `Tree-DFlash2`) Crossover Evaluation
* Benchmark Dual-`4×4` (8-channel activation DMA + spatial sibling co-dispatch) vs. stock Vulkan at `M = 64` and `M = 128` on `Qwen4-35B-A3B` (`--spec-type draft` / MTP) and `Inkling-2-Mini` / `Mistral 5 Nano` (`DFlash2` / MTP verification shapes).
* Tune `GGML_XDNA_MIN_TOKENS` (`32` vs. `64` vs. `128`) so `M = 64` speculative verification batches only route to XDNA 2 when they improve throughput or `J/token` over stock RADV.

---

## Staged Verification Gates

| Gate | Scope | Pass Criteria | Stop / Pivot Rule |
| :--- | :--- | :--- | :--- |
| **G25A** | Dual-`4×4` AIE2P kernel build, ELF/MemTile audit, & `interop-bench` standalone probe | • `{q4v3,bfp16,q4}-dual4x4-v4-m512` compile cleanly with `0` stack/accumulator spills and safe DM/PM/MemTile headroom<br>• Mode 1 odd-`256` shapes (`2304×2304`, `1152×2304`, `2048×768`, `4096×2304` at `M = 64, 192, 512`) pass with cosine `>= 0.99999`, `0` TDRs, `0` stream-switch hangs across 500 alternating dispatches<br>• Mode 2 spatial dual-sibling (`2 × 2048×512` in 1 `EXEC_CMD`) beats 2 sequential `4×8` `2048×512` dispatches by **≥ 25%** with bit-exact finite outputs<br>• Mode 3 wide `5120×17408 M=512` retains **≥ 99%** of `4×8` `v4-m512` TOPS (**≥ 9.2 TOPS** `q4v3`, **≥ 11.9 TOPS** `bfp16`) and improves `M = 64` TOPS by **≥ 15%**. | If 8 simultaneous activation `ObjectFifo`s exceed even-column MemTile bank limits at `out_depth = 4`, reduce `out_depth` from `4 → 2` on odd/even MemTiles only if `M = 512` throughput stays `>= 98%` of `v4-m512`; document exact bank map in `report-wp25.md`. |
| **G25B** | Vulkan `N % 256 == 0` conformance & looped-graph safety (`test-backend-ops` + Rust tests) | • `test-backend-ops -b Vulkan0 -o MUL_MAT` (`3,013/3,013`) and `MUL_MAT_ID` (`1,728/1,728`) pass 100% with `n_align = 256` repacking active<br>• `M = 1` Vulkan decode on `N = 2304` (`2304×2304`, `4608×2304`) matches stock Vulkan within `+3.0%`<br>• 3-pass looped-weight `ggml_cgraph` test matches FP32 CPU reference (`cosine >= 0.9999`) with 100% `BoWindowManager` hit rate (`0` re-imports). | Do not promote `dual4x4-v4-m512` to `auto` default unless dense `G21C` regression models (`Phi-4 14B`, `Qwen2.5-32B`, `Gemma 4 E4B`) remain within `±2%` of `4×8` `v4-m512`. |
| **G25C** | End-to-end **Inkling-2-Mini (26.4B looped)** & **Qwen4-35B-A3B** A/B on 80 GB Krackan Point | • **Inkling-2-Mini** (`Q4_K_M` & `Q8_0`) auto-routes `N = 2304` 2D projections across all 48 looped visits (`0` warnings/fallbacks/TDRs), beating same-build stock Vulkan on **`pp512` and `pp2048`** (target **≥ +25% `pp2048`** and **≥ -20% PPT `J/token`**) while holding `tg128` within **`-3.0%`**<br>• **Qwen4-35B-A3B** Mode 2 spatial co-dispatch cuts `shexp` / `KV` `EXEC_CMD` count vs. WP-24 and improves `pp512` throughput & `J/token`<br>• Exact greedy token parity / logit cosine `>= 0.999`, `PRIME + reserves <= 8.0 GiB`. | Export clean patch under `patches/llama.cpp/` and verify forward/reverse apply via `scripts/check-patches.sh`. |
| **G25D** | `M = 64` `MTP` / `Tree-DFlash2` speculative verification evaluation | • Measure `M = 64` and `M = 128` batch latency & PPT `J/token` on `Qwen4-35B-A3B` (with MTP) and `Inkling-2-Mini` (48 looped visits at `M = 64`)<br>• Set `DEFAULT_MIN_PREFILL_TOKENS` (`64` vs. `128`) so speculative verification never regresses `tok/s` while capturing any verified `J/token` savings. | If `M = 64` full-graph handoff overhead exceeds NPU compute gain on `Qwen4`, raise default `min_prefill_tokens` on MoE graphs to `128` while documenting `GGML_XDNA_MIN_TOKENS=64` for power-saver speculative runs. |

## Reporting

Record results in `test-results/report-wp25.md` and `docs/benchmarks/inkling-2-mini.md` (plus `WP-25` addendum in `docs/benchmarks/qwen4-35b-a3b.md`):
* Dual-`4×4` 32-core ELF, MemTile bank allocation, and standalone Mode 1 / Mode 2 / Mode 3 TOPS tables (`M = 64, 192, 512`).
* `Inkling-2-Mini` (`Q4_K_M` & `Q8_0`) 48-visit looped dispatch audit, `pp512` / `pp2048` / `tg128` throughput & PPT `J/token`, memory/PRIME telemetry, and greedy/cosine parity.
* `Qwen4-35B-A3B` WP-24 (`4×8`) vs. WP-25 (`Dual-4×4` spatial sibling co-dispatch) command-count, latency, and `M = 64` MTP verification comparison.
