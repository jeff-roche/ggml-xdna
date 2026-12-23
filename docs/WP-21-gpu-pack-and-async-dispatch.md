# WP-21: Zero-CPU-Middleman Prefill, Async Dispatch, & Smart Routing (Path A.3)

## Context & Motivation

Even after WP-19 accelerates the AIE2P array, the current prefill execution loop in [`native_prefill.rs`](../crates/ggml-xdna/src/native_prefill.rs) and [`0006-vk-co-dispatch-xdna-siblings.patch`](../patches/llama.cpp/0006-vk-co-dispatch-xdna-siblings.patch) forces every NPU projection group through a synchronous CPU bottleneck:

```text
Vulkan GPU -> waitForFences (CPU) -> CLFLUSHOPT input (CPU) -> Rayon pack BFP16 (CPU)
           -> SYNC_BO scratch -> EXEC_CMD (queue depth 1) -> SYNCOBJ_TIMELINE_WAIT (CPU)
           -> CLFLUSHOPT output (CPU) -> NaN watchdog (CPU) -> Vulkan submit
```

Measured wall-time splits in [WP-09](../test-results/report-wp09.md#prefill-wall-time-split) show how expensive this middleman is:
* **Qwen2.5-32B `pp2048`:** `3,745 ms` (`10.8%` of total wall time) spent in CPU packing (`1,322 ms`), `CLFLUSHOPT` (`1,054 ms`), and BO binding/sync/watchdog (`1,369 ms`), plus **636 GPU↔CPU↔NPU fence barriers** fragmenting Vulkan command submission.
* **Gemma 4 E2B `pp2048`:** "Outside native" alone took `1,453 ms`—**337 ms slower than stock Vulkan running the entire model** (`1,116 ms`)—because 152 synchronous handoffs destroyed Vulkan command pipelining.
* **`pp512` regressions & UX friction:** Almost every dense model regresses at `pp512`, `llama-cli` requires `--ctx-checkpoints 0` to keep microbatches NPU-eligible, and [WP-18](../test-results/report-wp18.md#local-checks) observed an AMDGPU compute-ring timeout (`ErrorDeviceLost`) on Qwen3-14B `Q8_0` in `llama-cli`.

## Goal

Remove the CPU from the hot activation/sync path via GPU-side BFP16 packing and `drm_syncobj` external-semaphore handoffs, evaluate NPU queue depth `>= 2` for sibling bursts, and add crossover-aware routing so small models and short prompts never regress below stock Vulkan.

## Non-Negotiable Constraints

* **NaN Watchdog preserved:** Every NPU prefill output tensor must still be verified for NaN/Inf before downstream consumers rely on it (moving the check to a lightweight GPU compute pass or deferred check is valid as long as Vulkan fallback on NaN still triggers cleanly and passes synthetic NaN injection tests).
* **Minimal `llama.cpp` diff:** Confine all upstream edits strictly to `ggml/src/ggml-vulkan/` and export clean patches to `patches/llama.cpp/`.
* **Hardware stability first:** Queue depth `>= 2` is strictly gated on a dedicated stress test; if `amdxdna` firmware exhibits TDRs at depth `>= 2`, keep depth `1` and ship the other WP-21 wins independently.

## Deliverables

1. **Vulkan Compute Shader for Activation Packing (`pack_bfp16_xdna2.comp`)**
   * Pack contiguous `F32` or `F16` activations directly on the iGPU into the row-sliced `ACT_ABI_V4` (or v3) format in the shared `AMDXDNA_BO_SHARE` scratch buffer, appended directly to the preceding Vulkan compute command buffer before handoff.
   * Write a 32-bit atomic/flag word indicating whether any nonfinite input was encountered, eliminating CPU-side input reads, `CLFLUSHOPT` on activation slabs, and Rayon packing latency.
   * Keep the Rust CPU packer as a fallback when Vulkan external packing is disabled (`GGML_XDNA_GPU_PACK=0`) or in standalone Rust tests.

2. **GPU-Side NaN Sentinel Watchdog (`check_finite_xdna2.comp`) + Hardware `drm_syncobj` Handoff**
   * Use `VK_KHR_external_semaphore_fd` (`VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT` / `OPAQUE_FD_BIT` backed by `drm_syncobj`) so:
     * Vulkan's pre-handoff submission signals an exported sync object that `amdxdna` `EXEC_CMD` waits on directly (or waits via lightweight kernel poll without stalling Vulkan command recording).
     * NPU `EXEC_CMD` signals its `drm_syncobj` timeline point, imported into the next Vulkan submission so the GPU resumes immediately without a CPU `CLFLUSHOPT` pass over the output tensor.
   * Replace the CPU `CLFLUSHOPT` + sampled watchdog loop on the happy path with a tiny Vulkan shader (`check_finite_xdna2.comp`) that samples the same rows/64-column tiles (including the first-lane NaN sentinel per 16-row worker) into a host-visible status word checked asynchronously, falling back cleanly to Vulkan recomputation on any nonfinite flag (and retaining `GGML_XDNA_WATCHDOG=full|sampled|off`).

3. **NPU Queue Depth ≥ 2 for Co-Dispatched Sibling Bursts (`crates/xdna-driver/`, `crates/ggml-xdna/`)**
   * For co-dispatched sibling groups (`Q/K/V`, `gate/up`) that share one packed activation buffer and write disjoint output buffers, submit sibling commands back-to-back into the `amdxdna` hwctx ring (using distinct `cmd_bo` / instruction slots and timeline sequence points) and wait once on the final sibling's timeline point.
   * Gate behind `GGML_XDNA_QUEUE_DEPTH` (default `1` until G21B passes, then default `2` for sibling bursts).

4. **Crossover-Aware Auto-Routing & Stability Fixes**
   * **Dynamic prompt/model crossover policy:** Avoid offloading models/batches where empirical crossover is negative (e.g., models whose total eligible weight elements fall below a model-level threshold such as `< 2.5B` eligible dense weights, or short cold bursts when Vulkan wins), while keeping an explicit override (`GGML_XDNA_FORCE=1` / `GGML_XDNA_MIN_MODEL_ELEMS=0`) for testing and Gemma PPL checks.
   * **Fix WP-18 RADV `ErrorDeviceLost` on `llama-cli` (`Qwen3-14B Q8_0`):** Capture the exact failing command sequence from `wp18-evidence`, isolate whether the ring timeout stems from an overly large single Vulkan submit, missing memory barrier on `AMDXDNA_BO_SHARE`, or context-checkpoint graph fragmentation, and fix it in `ggml-vulkan`.

## Staged Verification Gates

| Gate | Scope | Pass Criteria | Stop / Pivot Rule |
| :--- | :--- | :--- | :--- |
| **G21A** | Vulkan pack shader + GPU watchdog + syncobj microbench | `pack_bfp16_xdna2.comp` matches Rust `Q4Xdna2Bfp16Block::pack` (`cosine >= 0.999999`, bit-exact on finite normal inputs); pack latency `< 0.15 ms` for `M=512, K=5120`; synthetic NaN injection in weight scale or output triggers Vulkan fallback in both `sampled` and `full` modes; `Vulkan → NPU → Vulkan` empty handoff `< 0.10 ms`. | If `VK_KHR_external_semaphore_fd` ↔ `amdxdna` `drm_syncobj` kernel import returns `EINVAL`/`EOPNOTSUPP` on the target kernel, keep the existing CPU timeline wait for handoff while still banking GPU packing and GPU watchdog (which already eliminate `CLFLUSHOPT` + Rayon). |
| **G21B** | Sibling queue-depth-2 stress probe | 500 consecutive alternating sibling bursts (`Q/K/V` + `gate/up` at `M=512`) complete with 0 TDRs, 0 firmware resets, exact cosine `1.000000000`, and measurable wait-time reduction vs. depth 1. | **Hard rollback of depth 2 on any TDR/hang.** Leave `GGML_XDNA_QUEUE_DEPTH=1` and continue with G21C. |
| **G21C** | Full-model verification (`pp512`, `pp2048`, `tg128`, `llama-cli` smoke) | On **Qwen3-14B (`Q4_K_M` & `Q8_0`)**, **Mistral 24B**, and **Qwen2.5-32B**:<br>• CPU native overhead (`pack + flush + binding`) drops **≥ 80%** vs. WP-19<br>• **`pp512` beats stock Vulkan** on Qwen3-14B (`Q4_K_M` & `Q8_0`), Mistral 24B, and Qwen2.5-32B<br>• Small models (`<= 4B`) either beat stock or auto-bypass cleanly with `<= 1%` overhead<br>• `llama-cli` multi-chunk (`> 512` tokens) smoke on Qwen3-14B `Q8_0` completes 5/5 runs with zero `ErrorDeviceLost`<br>• `3,013/3,013` `MUL_MAT`, `1,728/1,728` `MUL_MAT_ID`, Gemma PPL `<= +1.0%`. | Do not enable any feature by default if it introduces device resets or weakens NaN fallback coverage. |

## Reporting

Record results in `test-results/report-wp21.md` with before/after wall-time splits (`NPU wait`, `GPU pack`, `CPU flush`, `other native`, `outside native`), `pp512` & `pp2048` crossover tables, queue-depth stress logs, and the root-cause/fix record for the WP-18 RADV `ErrorDeviceLost`.
