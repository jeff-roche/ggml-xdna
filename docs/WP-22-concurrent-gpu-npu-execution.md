# WP-22: Concurrent GPU + NPU Prefill Co-Execution (Path B)

## Context & Motivation

All versions through WP-21 run the iGPU and NPU **strictly sequentially**: during NPU `MUL_MAT` dispatches the RDNA 3.5 iGPU sits idle, and during Vulkan attention/norms/non-offloaded projections the XDNA 2 NPU sits idle.

This sequential split hits a hard hardware scaling limit across AMD's Ryzen AI lineup:
* **Krackan Point (Radeon 860M, 8 CUs + 8-col XDNA 2):** Even an 8-CU iGPU delivers ~4–5 effective `Q4_K` TOPS. Running both accelerators simultaneously can combine their compute instead of choosing the faster one.
* **Strix Point (Radeon 890M, 16 CUs + 8-col XDNA 2):** The iGPU has ~2× the compute of the 860M while the NPU stays at 8 columns. Sequential NPU offload struggles to beat stock Vulkan unless the NPU runs concurrently with the GPU.
* **Strix Halo (Radeon 8060S, 40 CUs, 256-bit LPDDR5X + 8-col XDNA 2):** The iGPU has ~5× the compute of the 860M. **Sequential NPU offload will always be slower than stock Vulkan** on Strix Halo; the *only* path to a throughput win is true concurrent GPU + NPU execution where the NPU contributes additive compute alongside the iGPU.

## Goal

Execute independent prefill projections **concurrently** on RADV Vulkan and XDNA 2 over shared `dma-buf` memory so combined prefill throughput exceeds `max(GPU-only, NPU-only)`—starting with zero-overhead **sibling co-execution** (`ffn_gate` on NPU ‖ `ffn_up` on Vulkan) before optionally adding singleton `N`-column splitting (`ffn_down`).

## Key Architectural Insight: Zero-Overhead Sibling Split

Every dense transformer layer computes independent sibling projections from the exact same normalized input tensor:
* **FFN pair (~45% of all prefill FLOPs):** `ffn_gate(x)` and `ffn_up(x)` have identical `(M, K, N)` shapes and disjoint output tensors, consumed together by `SiLU(gate) * up`.
* **Attention QKV:** `attn_q(x)`, `attn_k(x)`, `attn_v(x)` consume the same normalized input and write disjoint outputs.

By statically assigning **`ffn_gate` (and optionally `attn_q`) to NPU (`Q4_XDNA2` / `BFP16_XDNA2`)** and leaving **`ffn_up` (and `attn_k`, `attn_v`) in ordinary native Vulkan memory (`Q4_K` / `Q8_0`)**:
1. **Zero tensor splitting or concatenation:** Each accelerator writes its own full output tensor directly into the graph's existing allocation; no extra buffers or merge shaders are needed.
2. **100% stock Vulkan speed on GPU-assigned siblings:** `ffn_up` runs on upstream `ggml-vulkan`'s fastest cooperative-matrix `mul_mmq` kernel during prefill *and* stock `mul_mat_vec_q4_k` during decode.
3. **~35–45% lower `PRIME` residency:** Half the FFN up/gate weights never enter `AMDXDNA_BO_SHARE` or the 18 GiB `amdxdna` BO window, giving huge headroom for 32B–70B models and reducing any residual decode regression proportionally.
4. **Minimal `llama.cpp` diff:** Fits cleanly inside `ggml_backend_vk_graph_compute` where patch `0006` already groups sibling projections.

## Critical Hardware Risk: Shared APU Power & Memory Contention

On unified-memory AMD APUs, the iGPU and NPU share both the **package PPT power budget** (e.g., 28–54 W on laptops, 70–120 W on Strix Halo) and **LPDDR5X memory bandwidth**. Running both simultaneously could throttle GPU/NPU clocks enough to erase concurrency gains on low-TDP laptops. **G22A must measure real hardware contention first** before writing any graph scheduler code.

## Non-Negotiable Constraints

* **Single-copy weights:** No tensor is ever stored in both GGUF and `Q4_XDNA2` formats simultaneously.
* **No core `llama.cpp` scheduler changes:** Keep all `llama.cpp` modifications strictly confined to `ggml/src/ggml-vulkan/` and exported under `patches/llama.cpp/`.
* **Safe fallback:** If an NPU concurrent projection triggers the NaN watchdog or returns an error, wait for the in-flight Vulkan sibling to complete and recompute the failed projection on Vulkan in place.

## Deliverables

1. **Simultaneous Contention & Clock-Scaling Harness (`tools/interop-bench/`)**
   * Add `interop-bench --concurrent-bench`: runs a Vulkan `mul_mmq` (`Q4_K` and `Q8_0`, `M=512`, `5120×17408` and `5120×5120`) simultaneously with an XDNA 2 NPU dispatch (`M=512`, same shapes) in a synchronized loop.
   * Samples isolated GPU ms, isolated NPU ms, concurrent wall ms, AMDGPU PPT watts, RADV shader clock, and `DRM_AMDXDNA_QUERY_CLOCK_METADATA` (MP-NPU / H-Clock) to measure exact concurrency efficiency (`(T_gpu + T_npu) / T_concurrent` and `min(T_gpu, T_npu) / T_concurrent` speedup).

2. **Concurrent Sibling Planner & Executor (`ggml/src/ggml-vulkan/` + `crates/ggml-xdna/`)**
   * **Asymmetric Sibling Weight Placement (`GGML_XDNA_CONCURRENT=1`):**
     * During Vulkan model buffer planning, pair sibling projections (`*.ffn_gate.weight` with `*.ffn_up.weight`; optionally `*.attn_q.weight` with `*.attn_k/v.weight`).
     * Place the NPU-assigned sibling(s) in `Vulkan_XDNA_Shared` (`Q4_XDNA2` / `BFP16_XDNA2`) and keep the GPU-assigned sibling(s) in standard native Vulkan storage.
   * **Non-Blocking Async NPU Submission API (`ggml_xdna_prefill_submit_async` / `ggml_xdna_prefill_wait`):**
     * Split the synchronous `ggml_xdna_prefill_mul_mat` entry point in `crates/ggml-xdna/src/lib.rs` into `submit` (returns an opaque handle once `EXEC_CMD` is queued on `/dev/accel/accel0`) and `wait` (waits on timeline syncobj, runs watchdog, and returns status).
     * Inside `ggml_backend_vk_graph_compute`:
       1. Complete preceding Vulkan ops producing shared input `x` (and GPU-pack `x` from WP-21 if enabled).
       2. Call `ggml_xdna_prefill_submit_async` for `ffn_gate(x)` on the NPU.
       3. Immediately record and submit `ffn_up(x)` on the Vulkan compute queue **without waiting for the NPU**.
       4. Wait on both completions (via `wait` + Vulkan fence / `drm_syncobj`) right before the first node that consumes `ffn_gate`'s output (`SiLU` / `MUL`), falling back to Vulkan `ffn_gate` in place if NPU verification fails.

3. **Optional Phase 2 (G22C): Adaptive `N`-Column Split for Singleton Projections (`ffn_down`, `attn_output`)**
   * Triggered only if G22B succeeds and `ffn_down` (which has no sibling and accounts for ~22% of prefill FLOPs) remains a dominant bottleneck—especially on Strix Point / Strix Halo where GPU compute significantly exceeds NPU compute.
   * Run a 1-shot startup calibration probe (`M=512, 4096×4096`) to measure `r = T_gpu / (T_gpu + T_npu)` and split `N` into `N_npu = round_down_512(r * N)` (stored as `Q4_XDNA2`) and `N_gpu = N - N_npu` (stored as native Vulkan `Q4_K`) in two disjoint slices of the tensor, or keep full `Q4_XDNA2` if WP-20 makes Vulkan GEMM on `Q4_XDNA2` fast enough.
   * Dispatch both slices concurrently into `[0..N_npu)` and `[N_npu..N)` of the output tensor (`dst` row offset, zero copy/concat).

## Staged Verification Gates (Stop/Go Discipline)

| Gate | Scope | Pass Criteria | Stop / Pivot Rule |
| :--- | :--- | :--- | :--- |
| **G22A** | `interop-bench --concurrent-bench` contention & power microbench (`M=512`, `5120×5120` & `5120×17408`) | Combined concurrent throughput (2× `5120×17408` ops) reaches **≥ 1.25×** of `max(GPU-only, NPU-only)` with 0 AMDGPU ring resets, 0 NPU TDRs, and cosine `1.000000000` on both outputs. Record exact PPT watts and clock throttling. | **Hard stop if `< 1.15×` on target hardware** due to PPT/memory throttling (document the PPT/bandwidth ceiling and keep Path A sequential mode as the optimal policy for low-TDP APUs, revisiting G22A on higher-TDP Strix Point / Strix Halo). |
| **G22B** | Concurrent sibling co-execution (`ffn_gate` ‖ `ffn_up`) on **Qwen3-14B (`Q4_K_M` & `Q8_0`)**, **Mistral Small 3.2 24B**, and **Qwen2.5-32B** | • `pp2048` throughput beats **both** same-build stock Vulkan **and** sequential WP-19/21 hybrid by **≥ +10%** on 14B–32B models<br>• `pp512` beats stock Vulkan<br>• Peak `PRIME + reserves` drops **≥ 25%** vs. sequential hybrid<br>• `tg128` within **`-2.0%`** of stock Vulkan<br>• Gemma 20-chunk PPL `<= +1.0%`, exact greedy parity, 0 TDRs/device-lost/fallbacks, `3,013/3,013` `MUL_MAT` + `1,728/1,728` `MUL_MAT_ID`. | If concurrent mode wins on throughput (`tok/s`) while sequential mode wins on energy (`J/token`), expose a clean policy toggle (`GGML_XDNA_MODE=throughput|efficiency|auto`) rather than forcing a single tradeoff. |
| **G22C** | Optional singleton `N`-column split (`ffn_down`) + multi-SKU calibration | Auto-calibrated split beats G22B `pp2048` by **≥ +5%** with 0 numerical regression and no manual per-GPU tuning. | Skip if G22B already saturates PPT/memory bandwidth on the test host, or defer specifically to Strix Point / Strix Halo validation. |

## Reporting

Record results in `test-results/report-wp22.md` with:
* G22A isolated vs. concurrent throughput, MP-NPU clock, RADV shader clock, and PPT power draw.
* G22B three-way comparison table (**Stock Vulkan** vs. **Sequential Hybrid (WP-19–21)** vs. **Concurrent Sibling Hybrid (WP-22)**) covering `pp512`, `pp2048`, `tg128`, PPT J/token, peak PSS, and peak PRIME.
* Clear recommendation on default mode (`throughput` vs. `efficiency`) per hardware class (8-CU Krackan vs. 16-CU Strix Point vs. 40-CU Strix Halo).
