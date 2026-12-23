# WP-19: Multi-Channel Row-Sliced Activation DMA & AIE2P Throughput (Path A.1)

## Context & Motivation

The banked `v0.8.0` 4×8 arrays (`wp08-m256-runtime` Q4 and `bfp16-4x8` native BFP16) deliver **5.23 TOPS** (Q4) and **6.74 TOPS** (BFP16) on `M=512` standalone probes ([WP-16](../test-results/report-wp16.md#g16a--standalone-m512-and-q4_1)), far below the WP-05 `10 TOPS` gate and AIE2P's theoretical 32-core `bfp16ebs8` throughput (~40 TFLOPS at the 1,221 MHz median Turbo clock measured in WP-07).

Direct bandwidth accounting on [`q4_xdna2_array.py`](../kernels/aie2p/q4_xdna2_array.py) and [`dma_patch.rs`](../crates/xdna-driver/src/dma_patch.rs) exposes the primary bottleneck:
1. **Single-channel activation funnel:** All 32 compute cores share one `array_activation` ObjectFIFO sourced from a single ShimDMA MM2S channel on `Tile(0, 0)` through one MemTile `Tile(0, 1)`.
2. **4× redundant activation broadcast:** Each `a_type` tile carries all **64 rows (4,608 B)**, yet each row of 8 workers (`r = 0..3`) indexes only **16 rows (1,152 B)** inside `bfp16_xdna2_gemm_stream_16x64` / `q4_xdna2_gemm_stream_16x64` and discards 75% of every tile.
3. **Repeated DDR replays:** Because the outer loop iterates over `stripe_tiles = N / 512`, `Tile(0, 0)` re-reads the entire `256 × K` activation buffer up to 34–54 times per command. At `5120×5120` (`29.49 MB / 3.998 ms = 7.38 GB/s`) and `5120×17408` (`100.27 MB / 13.637 ms = 7.35 GB/s`), the single channel saturates at **~7.35 GB/s**, mathematically capping the 32-core array at `910.22 FLOPs/byte × 7.38 GB/s = 6.72 TOPS`.

Meanwhile, columns `1..7` each have an **unused second MM2S ShimDMA channel** (only 1 MM2S channel is used for weights and 1 S2MM channel for outputs), and each core currently holds `2 × 4,608 = 9,216 B` of ping-pong activation buffers in L1.

## Goal

Quadruple activation ingress bandwidth by splitting activations into **four 16-row ShimDMA channels** (one per compute-tile row), free ~6.9 KiB of L1 per core, and determine on standalone probes whether the 4×8 XDNA 2 array reaches **≥ 12 TOPS (BFP16)** and **≥ 9 TOPS (Q4)** before touching `llama.cpp`.

## Non-Negotiable Constraints

* **Zero weight ABI changes:** Keep `Q4_XDNA2` (v2) and `BFP16_XDNA2` weight layouts untouched in this WP so `ggml-vulkan` decode and existing repacking paths remain unchanged.
* **Single source of truth:** Define the row-sliced activation ABI in `crates/q4-xdna2-abi/src/lib.rs` and regenerate `crates/q4-xdna2-abi/include/q4_xdna2_layout.h` via `cbindgen`.
* **Shim stability:** Keep shim task-group retirement at `depth = 1` and NPU queue depth at `1` to avoid the WP-06 silent TDR hang.
* **Zero `llama.cpp` edits:** All changes remain inside `crates/q4-xdna2-abi/`, `crates/xdna-driver/`, `crates/ggml-xdna/`, and `kernels/aie2p/`.

## Deliverables

1. **Row-Sliced Activation ABI v4 (`crates/q4-xdna2-abi/src/lib.rs`)**
   * Define `Q4_XDNA2_ACTIVATION_FP_ROW_SLICE_VERSION = 4` and `Q4_XDNA2_ACTIVATION_ROW16_BFP16_BYTES = 1152` (16 token rows × 64 K elements in BFP16 `bfp16ebs8`, i.e., 128 `Q4Xdna2Bfp16Block` records).
   * Organize each `token_tiles`-group in the activation scratch BO into **4 contiguous row-slice planes** (`plane r ∈ 0..3` holds all `k_tiles × token_tiles` 1,152 B tiles for worker row `r`), preceded by a 1,152 B control-header slot (or a small shared control slot on plane 0 replicated to planes `1..3` so all 4 rows start synchronously without extra DMA channels).
   * Keep ABI v3 supported so banked `wp08-m256-runtime` and `bfp16-4x8` catalogs remain runnable as A/B controls.

2. **4-Channel Row-Sliced IRON Array (`kernels/aie2p/q4_xdna2_array.py`, `q4_xdna2_gemm_kernel.cc`)**
   * Replace the single `array_activation` ObjectFIFO with **4 row-sliced ObjectFIFOs** (`array_activation_r0..r3`) of element type `1,152 B`:
     * Feed `r0..r3` from 4 ShimDMA columns using their idle 2nd MM2S channels (e.g., `Tile(0, 0)`, `Tile(2, 0)`, `Tile(4, 0)`, `Tile(6, 0)`), forwarding through their respective MemTiles (`Tile(0, 1)`, `Tile(2, 1)`, `Tile(4, 1)`, `Tile(6, 1)`) to the 8 cores in row `r` (`Tile(0..7, r + 2)`).
     * Each compute core retains exactly **2 input DMA channels** (1 row-sliced activation FIFO + 1 column weight FIFO) and **1 output DMA channel**.
     * Each worker reads `a` starting at offset `0` (all 16 rows in the FIFO belong to that worker; remove the unused `row * row_bytes` offset).
   * **L1 & K-Loop Follow-Up (staged after baseline 4-channel measurement):**
     * With ~6.9 KiB of L1 freed per core (`9,216 B → 2,304 B` activation FIFO payload), evaluate:
       1. **`token_tiles = 6` or `8`** (`M_group = 384` or `512` in a single weight pass, cutting DDR weight streaming in half for `-ub 512` and retiring 1 shim group instead of 2) if L1 staging fits within `<= 60 KiB` total data+text extent and 0 accumulator spills.
       2. **Phase-profiled Q4 core tuning:** Measure `prepare_bfp16` vs. `fp_update_strip` cycles on the un-starved 4-channel array; if Q4 `prepare_bfp16` dominates, optimize nibble/scale decode or evaluate keeping `c` accumulators live across two `K=64` updates where register budget permits without spills.

3. **Runtime DMA Patcher & Host Packer (`crates/xdna-driver/src/dma_patch.rs`, `crates/ggml-xdna/`)**
   * Extend `RuntimeDma` to validate and patch the 4-channel template (`transfers = 4 + 4 + 2 * columns = 24`, or `1 + 4 + 2 * columns = 21` if control rides on `r0` and broadcasts; verify exact BD/wait layout in Rust unit tests).
   * Update `pack_activations_fp` in `crates/ggml-xdna/src/compute.rs` to emit the 4 contiguous row-slice planes directly in one Rayon pass with no extra copy.
   * Build both `q4-4x8-v4` and `bfp16-4x8-v4` catalogs via `just build-kernels --activation-slices 4` (opt-in until G19C passes).

## Staged Verification Gates (Stop/Go Discipline)

Do **not** integrate into full-model runs until **G19A** and **G19B** pass on standalone probes.

| Gate | Scope | Pass Criteria | Stop / Pivot Rule |
| :--- | :--- | :--- | :--- |
| **G19A** | Standalone 4×8 `bfp16` probe (`M ∈ {64, 192, 256, 512}`, shapes `1536×1024`, `2560×10240`, `5120×5120`, `5120×17408`) | Warm median wait throughput **≥ 12.0 TOPS** on `5120×5120` & `5120×17408` at `M=512` (up from 6.74 TOPS; stretch ≥ 16 TOPS); packed-BFP16 CPU cosine `1.000000000`; core data+`.text` `<= 60 KiB`; 0 accumulator spills; 0 TDRs/reloads across 20 warm + alternating + tail dispatches. | **Hard stop if `< 10.0 TOPS`.** Run single-core cycle counters (`--profile-phases`) and MemTile/NoC trace to identify the next ceiling before investing in host changes. |
| **G19B** | Standalone 4×8 `q4` probe (same shape grid & tails) | Warm median wait throughput **≥ 9.0 TOPS** at `M=512` on `5120×5120` & `5120×17408` (up from 5.23 TOPS; stretch ≥ 11 TOPS); packed-BFP16 CPU cosine `1.000000000`; 0 spills, 0 TDRs, 1 context config. | If `bfp16` passes G19A (`>= 12 TOPS`) but `q4` stays `< 8.5 TOPS`, profile `q4_xdna2_gemm_prepare_bfp16` cycles and decide whether `token_tiles = 8` (halving prepare work per token) closes the gap. |
| **G19C** | Full-model crossover on Krackan 860M (`-b 512 -ub 512`, guarded memory limits) | Same-build stock vs. WP-19 hybrid on **Gemma 4 E2B**, **Qwen3-14B (`Q4_K_M` & `Q8_0`)**, **Mistral Small 3.2 24B**, and **Qwen2.5-32B-Instruct**:<br>• Qwen 32B `pp2048` **≥ +25%** vs. stock (v0.8.0: +11.6%)<br>• Qwen3-14B `Q4_K_M` `pp2048` **≥ +15%** (v0.8.0: +5.8%)<br>• Qwen3-14B `Q8_0` `pp2048` **≥ +30%** (v0.8.0: +15.9%)<br>• `pp512` beats stock on ≥ 2 of the 14B–32B models<br>• Gemma 20-chunk PPL `<= +1.0%` vs. stock; exact greedy parity; 0 fallbacks/reloads/TDRs; PRIME `<= 18 GiB`. | Keep `wp08-m256-runtime` and `bfp16-4x8` untouched as default if any model regresses accuracy or stability. Promote v4 catalogs only after all G19C checks pass. |

## Reporting

Record results in `test-results/report-wp19.md` with:
* Linked ELF L1/MemTile extents, lock counts, and Peano spill audit.
* Standalone shape-grid ms / TOPS / effective activation GB/s tables comparing WP-16/17 controls vs. WP-19.
* Full-model throughput, PPT J/token, wall-time split (`NPU wait` vs. `pack` vs. `flush` vs. `outside native`), memory extrema, and logit parity.
