# Agent Handoff: `v0.1-plumbing` Tag, Audits & WP-05 (Multi-Column AIE2P Throughput)

## Context & Current Baseline (`c13af583`)

Phases 0–4 and the core Phase 5/6 plumbing are complete and hardware-verified on Linux (`Radeon 860M / RADV KRACKAN1` + `/dev/accel/accel0` XDNA 2):
- **Working:** Zero-copy `AMDXDNA_BO_SHARE` -> RADV PRIME import, 18 GiB LRU BO window with cached SVA mappings (`0.351 ms` NPU-to-Vulkan submit gap), single-copy `Q4_XDNA2` ABI v2 (`0.0000` repack error, `18.59 GiB` peak RSS on 32B), `3,013/3,013` Vulkan `MUL_MAT` conformance, `0.0452` hybrid WikiText-2 PPL delta, selective weight placement (`-2.450%` decode vs. tiled Vulkan), zero-reload runtime DMA patching, and native AIE2P RMSNorm + MemTile SwiGLU on TinyLlama.
- **Primary Bottleneck:** The current IRON GEMM kernel uses 1 compute worker and a host-synchronous 64-token dispatch loop, yielding `~10.9 tok/s` on Gemma `pp2048` (`~135 ms` per `64×2048×64` GEMM, `~0.12 GOPS`) vs. `1,856 tok/s` on stock Vulkan.

Execute **Part 1 (Tagging)**, **Part 2 (Audits & Spec Revisions)**, and **Part 3 (WP-05)** in strict order.

---

## Part 1: Milestone Tagging (`v0.1-plumbing`)

Before making any new code changes, freeze the verified baseline across both repositories:

1. **Verify clean state & patch export:**
   ```bash
   git status
   git -C third_party/llama.cpp status
   git -C third_party/llama.cpp diff --quiet upstream/master...HEAD -- . ':(exclude)ggml/src/ggml-vulkan/**'
   just export-patches
   git -C third_party/llama.cpp apply --reverse --check "$PWD/patches/llama.cpp/0004-vk-fix-Q4_XDNA2-fidelity-and-routing.patch"
   ```
   *(If `export-patches` produces any diff in `patches/llama.cpp/`, commit it first.)*

2. **Tag the `llama.cpp` submodule branch and the parent `ggml-xdna` repo:**
   ```bash
   git -C third_party/llama.cpp tag -a v0.1-plumbing -m "v0.1-plumbing: Q4_XDNA2 ABI v2, selective Vulkan placement, 3013/3013 MUL_MAT"
   git tag -a v0.1-plumbing -m "v0.1-plumbing: verified zero-copy dma-buf, 0.351ms handoff, 0.0452 PPL delta, zero-reload DMA"
   ```
   *(Do not push tags unless explicitly instructed; report the tagged SHAs.)*

---

## Part 2: Pre-WP-05 Audits & Spec Revisions

Complete these three quick tasks and commit them as a single prep commit before touching `kernels/aie2p/`.

### Audit A: Replace Serializing `CLFLUSH` with `CLFLUSHOPT`
- **Why:** `DRM_IOCTL_AMDXDNA_SYNC_BO` returns `EOPNOTSUPP` on imported BOs, so the runtime currently flushes shared ranges with `CLFLUSH` + `MFENCE`. Once NPU dispatches drop from `135 ms` to `< 1 ms`, serializing `CLFLUSH` across multi-megabyte shared slabs will bottleneck the host.
- **Task:**
  1. Audit the cache-flush helper in `crates/xdna-driver/` and `crates/ggml-xdna/`.
  2. Use CPUID detection (`is_x86_feature_detected!("clflushopt")` / runtime check) to dispatch pipelined `CLFLUSHOPT` with a single trailing `MFENCE`, falling back to `CLFLUSH` + `MFENCE` only if unsupported.
  3. Verify the flush loop strictly bounds `[tensor_offset, tensor_offset + touched_bytes)` (cache-line aligned to 64 B) and never flushes the entire 1–2 GiB slab.
  4. Add a unit test + microbenchmark verifying flush bandwidth on a 16 MiB buffer (`< 2 ms`).

### Audit B: Update `docs/SPEC.md` and `docs/TEST_PLAN.md`
Revise the three outdated spec targets identified in the December 19 report:
1. **`.q4x` Cold-Load Cache (P6.2):** Retire the 50% cold-load reduction target (stack-tile repacking already takes only `~270 ms` out of a `4.5 s` GGUF load, and `.q4x` adds duplicate SSD reads after `MAP_POPULATE`). Document `GGML_XDNA_CACHE_WEIGHTS=0` as the default and mark `.q4x` caching as experimental/opt-in only.
2. **Handoff Latency Gate (P5.4):** Clarify that `< 5 ms` measures the **backend handoff interval** (final NPU timeline-wait return -> first dependent Vulkan submission, currently passing at `0.351 ms`), not end-to-end execution of remaining non-offloaded Vulkan layers.
3. **Decode Parity Baseline (P3.3 / P5.4):** Record `-2.450%` selective-placement decode delta vs. tiled Vulkan as the accepted v0.1 baseline. Do **not** spend WP-05 cycles tuning `mul_mat_vec_q4_xdna2.comp`.

### Audit C: Confirm Zero Regressions After Prep Commit
- Run `just test-rust`, `just build-rust`, `just install-plugin`, and the `P5.3` / `P5.4` smoke check to confirm `CLFLUSHOPT` preserves bit-identical logits.

---

## Part 3: WP-05 — High-Throughput Multi-Column AIE2P Kernel & Batched Dispatch

### Objective
Bring NPU prefill from a single-core prototype (`~0.12 GOPS`, `10.9 tok/s`) to hardware-competitive throughput on XDNA 2 (`aie2p`, 4×8 = 32 compute tiles, 64 KiB L1 per core, 512 KiB per MemTile) while keeping **Q4_XDNA2 ABI v2 unchanged** so `ggml-vulkan` decode stays untouched.

### Engineering Requirements

1. **Vectorized `aie::mmul` Microkernel (`kernels/aie2p/`):**
   - Replace the scalar/1D-vector dot loop with blocked **`aie::mmul` INT8×INT8** intrinsics inside the AIE2P compute tile.
   - **Critical AIE2P constraint:** `aie2p` has only **5 accumulator registers**—structure the inner `K`-loop tiling (`M_tile × K_tile × N_tile`) so accumulators never spill to L1 stack.
   - Keep the grouped `Q8_1` (group size 32) activation + `Q4_XDNA2` affine `(scale, min)` epilogue so PPL fidelity (`<= 0.15` delta) is preserved.
   - Use **ping-pong (depth-2) ObjectFIFOs** so DMA transfers overlap compute on every iteration.

2. **Multi-Column Array Scaling (4×4 -> 4×8):**
   - Scale the IRON placement from 1 worker to **4 rows × 8 columns (32 compute tiles)** (bring up 4×4 first if routing/placement needs staging, then expand to 4×8).
   - Broadcast activation tiles (`A`) via MemTiles across rows/columns; stripe weight columns (`B`) across columns so ShimDMA bandwidth scales with column count.
   - Preserve the single-PDI runtime DMA patching model (control packet for `K/N` tile counts; zero `.xclbin`/PDI reloads across shapes).

3. **Multi-Block `M` Batching (Eliminate Host Sync Per 64 Tokens):**
   - Remove the host-side `for each 64-token block { EXEC_CMD; wait(); }` loop in `crates/ggml-xdna/`.
   - Submit the full prefill batch `M` (padded to multiple of 64, e.g., `M = 512`, `2048`) in a single NPU dispatch (or large chunked dispatches capped only by scratch/BD limits) with runtime-patched outer-loop DMA descriptors.

4. **Expand Runtime Shape Allowlist:**
   - Extend the runtime-shaped GEMM allowlist to cover standard Q/K/V/O and FFN dimensions across Gemma (`K=1536, 6144`), Qwen 27B/32B (`K=5120, 12288, 17408, 27648`), and TinyLlama (`K=2048, 5632`).
   - Verify selective weight placement automatically places all newly eligible projections in `AMDXDNA_BO_SHARE` while keeping total mapped `amdxdna` BOs `<= 18 GiB`.

---

## WP-05 Staged Verification Gates (Iterate Fast on Standalone Kernels First)

Do **not** run full 20-minute `llama-perplexity` or `llama-bench` sweeps until Gates **5A** and **5B** pass in the standalone HRX / native harness.

| Gate | Scope | Target | Pass Criteria |
| :--- | :--- | :--- | :--- |
| **G5A** | Single-tile `aie::mmul` microbench (`M=64, K=2048, N=64`) | `>= 400 GOPS` effective on 1 tile (down from `135 ms` to `< 0.05 ms` compute / `< 1 ms` dispatch) | Cosine `>= 0.9999` vs. FP32 ref; zero NaN/Inf; Peano assembly confirms zero accumulator spills. |
| **G5B** | Multi-column 4×8 array (`M=512, K=2048, N=2048`) via standalone native probe | `>= 10 TOPS` effective (`<= 0.45 ms` kernel time for `4.29 GOPS`) | Cosine `>= 0.9999` vs. FP32 ref; zero reloads across alternating `(2048,2048)` and `(5120,1024)` shapes; multi-block `M=512` runs in **1** `EXEC_CMD`. |
| **G5C** | `llama.cpp` Hybrid Integration (`gemma-4-E2B` & `Qwen3.8-27B`) | `pp2048` and `pp8192` via `interop-bench` telemetry harness | **Either** hybrid `pp2048`/`pp8192` tok/s exceeds stock Vulkan (`> 1,856 tok/s` on Gemma) **or** achieves `>= 2×` lower `PPT J/token` than stock Vulkan; WikiText-2 PPL delta `<= 0.15`; zero fallbacks; `0` context reloads; `3,013/3,013` Vulkan ops pass. |

## Reporting
Append WP-05 results to `test-results/report-wp05.md` with exact commands, GOPS/TOPS numbers for G5A/G5B, `EXEC_CMD` counts per prefill batch, and before/after `pp512`/`pp2048`/`pp8192`/`tg128` + `PPT J/token` tables.

## Build the array catalog

```bash
out="$HOME/.cache/ggml-xdna/kernels/wp05-runtime-8col"
just --set kernel_out_dir "$out" build-kernels --runtime-array 8
```

Set `GGML_XDNA_KERNEL_DIR` to the resulting catalog directory. Use `--runtime-array 4` in a separate directory for models with 256-output projections: the eight-column program requires `N` to be divisible by 512, and the four-column program requires divisibility by 256. The arrays use one PDI per catalog and patch the same DMA template for every supported shape. The single-worker catalog still supplies the native RMSNorm and SwiGLU paths. The array path is opt-in while the throughput gates are open.

`--single-tile` and `--array-columns 4|8` generate `benchmark.json` for the standalone G5A and G5B probes. Pass that file to `kernels/aie2p/verify_catalog.py`; the G5A result includes the cycle count for the compute tile, independently of HRX dispatch time. Profiled and fixed-size probe artifacts use different bindings from the plug-in catalog.
