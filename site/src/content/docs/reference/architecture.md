---
title: Architecture & Engineering Log
description: Single-copy dma-buf memory architecture, 18 GiB PRIME sliding window, deferred GPU NaN watchdog, Dual-4×4 split-broadcast, and WP-01–WP-25 progression.
---

This page documents how `ggml-xdna` pairs the **AMD XDNA 2 (AIE2P)** NPU with the **Radeon RDNA 3.5 (Mesa RADV)** iGPU over unified LPDDR5X memory without duplicating weights or requiring AMD XRT.

![Single-copy unified LPDDR5X dma-buf architecture](/ggml-xdna/images/architecture-dmabuf.svg)

## Core systems architecture

### 1. Single-copy `AMDXDNA_BO_SHARE` + Linux PRIME `dma-buf`
- `ggml-vulkan` owns the slab lifecycle via the `Vulkan_XDNA_Shared` buffer type.
- During model loading, GGUF weights are stream-repacked straight into XDNA shmem-backed `dma-buf` slabs (`Q4_XDNA2` v3 at `4.500 bpw` for `Q4_K`, `Q4_XDNA2` v2 at `5.000 bpw` for `Q4_0`, `MXFP4_XDNA2` at `4.250 bpw` for `MXFP4`, and `BFP16_XDNA2` for `Q8_0`), and source mmap pages are released immediately via `madvise(..., MADV_DONTNEED)`.
- Both accelerators read the exact same physical LPDDR5X pages (`0%` weight duplication in unified RAM).

### 2. 18 GiB LRU PRIME sliding window
- Simultaneously mapped `amdxdna` BOs are bounded to `max_bo_bytes` (default `18 GiB`, configurable via `GGML_XDNA_MAX_BO_GB`) to stay safely below the known ~26 GiB silent NaN buffer corruption ceiling.
- Models larger than 18 GiB use an LRU sliding window of `DRM_IOCTL_PRIME_FD_TO_HANDLE` / `DRM_IOCTL_GEM_CLOSE` over the Vulkan-owned `dma-buf` slabs — zero bytes of RAM are copied on eviction or re-import.

### 3. `drm_syncobj` handoff, GPU activation packing & deferred NaN watchdog
- Vulkan compute shaders (`pack_bfp16_xdna2.comp`) pack `F32`/`F16` activations directly into the shared `AMDXDNA_BO_SHARE` scratch buffer, eliminating **>98.9%** of CPU native overhead.
- Unpinned compute arenas (`ggml_gallocr`) keep pure-GPU ops (`CONCAT`, `ADD`, `TANH`, KV cache, DeltaNet/SSM states) in cached RADV `DEVICE_LOCAL` memory via a `96 MiB` `dst_staging` BO.
- Every NPU prefill output passes through the GPU/CPU NaN/Inf watchdog (`copy_check_finite_xdna2.comp` / `check_finite_xdna2.comp`); invalid outputs log a warning and recompute cleanly on `ggml-vulkan`.

### 4. `Dual-4×4` split-broadcast (`n_align = 256`, 8-channel activation DMA)
- Partitions the 32-core `4×8` XDNA 2 array into two independent `4×4` broadcast domains (`--split-broadcast 2`), unlocking `n_align = 256` widths (such as `Inkling-2-Mini` `N = 2304` with `0%` padding) and **Mode 2 spatial dual-sibling co-dispatch** (`P_L(x) ‖ P_R(x)` in a single `EXEC_CMD`), lifting peak standalone `bfp16` throughput to **16.302 TOPS** (`+33.8%` vs. `4×8`).

## Engineering log (`WP-01` – `WP-25`)

| Work Packages | Milestone | Primary Reports |
| --- | --- | --- |
| **WP-01 – WP-04** | Vulkan `dma-buf` ↔ `amdxdna` interop harness, canonical `Q4_XDNA2` ABI & streaming repacker, `libggml-xdna.so` plugin, kernel fusion & `.q4x` cache experiments | [WP-01](https://github.com/jeff-roche/ggml-xdna/blob/main/docs/WP-01-interop-harness.md) · [WP-02](https://github.com/jeff-roche/ggml-xdna/blob/main/docs/WP-02-repack-and-vulkan.md) · [WP-03](https://github.com/jeff-roche/ggml-xdna/blob/main/docs/WP-03-xdna-plugin-and-kernels.md) · [WP-04](https://github.com/jeff-roche/ggml-xdna/blob/main/docs/WP-04-fusion-and-cache.md) |
| **WP-05 – WP-09** | Multi-column `4×8` AIE2P GEMM throughput scaling, M256 BFP16 runtime, and parametric shape policy | [WP-05](https://github.com/jeff-roche/ggml-xdna/blob/main/docs/WP-05-aie2p-throughput.md) · [report-wp05](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp05.md) · [report-wp08](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp08.md) · [report-wp09](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp09.md) |
| **WP-10 – WP-13** | 15-model `v0.8.0` dense crossover matrix, square-reshape admission fix (`Phi-4`), and guarded telemetry | [report-wp10](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp10.md) · [report-wp13](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp13.md) |
| **WP-14 – WP-18** | Multi-quant (`Q4_0`, `Q8_0`, `Q2_K`, unified BFP16) auto-selection and multi-chunk `Q8_0` RADV ring-timeout root cause analysis | [report-wp15](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp15.md) · [report-wp17](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp17.md) · [report-wp18](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp18.md) |
| **WP-19** | Four-channel row-sliced activation DMA (`ACT_ABI_V4`, `token_tiles = 8`, `M_group = 512`), nearly doubling NPU peak throughput (`5.21 → 9.28 TOPS` `q4v3`, `6.72 → 12.18 TOPS` `bfp16`) | [WP-19](https://github.com/jeff-roche/ggml-xdna/blob/main/docs/WP-19-aie2p-row-sliced-dma.md) · [report-wp19](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp19.md) |
| **WP-20** | Compact `Q4_XDNA2` v3 (`9,216 B` `64×256` super-blocks, exact `4.500 bpw`, `0%` overhead vs. GGUF `Q4_K`), closing `tg128` decode regression to `-0.79%..-2.66%` | [WP-20](https://github.com/jeff-roche/ggml-xdna/blob/main/docs/WP-20-vulkan-decode-and-layout-parity.md) · [report-wp20](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp20.md) |
| **WP-21** | Vulkan compute activation packing, GPU NaN watchdog (`-98.9%`–`-99.3%` CPU overhead), queue-depth-2 sibling pipelining, and `1.0B` auto-routing floor (`+105.24%` `Qwen3-14B Q8_0`, `+63.08%` `Qwen2.5-32B`) | [WP-21](https://github.com/jeff-roche/ggml-xdna/blob/main/docs/WP-21-gpu-pack-and-async-dispatch.md) · [report-wp21](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp21.md) |
| **WP-22** | Concurrent GPU + NPU execution study on 8-CU Krackan Point (confirmed shared ~34 W PPT budget favors sequential Path A execution as default) | [WP-22](https://github.com/jeff-roche/ggml-xdna/blob/main/docs/WP-22-concurrent-gpu-npu-execution.md) · [report-wp22](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp22.md) |
| **WP-23** | Native `MXFP4_XDNA2` (`4.250 bpw`, `0%` overhead, exact `E2M1 → bfp16ebs8` LUT kernel at `11.623 TOPS`), delivering `+84.92%` `pp2048` and `-48.44%` J/tok on `Devstral Small 2 24B MXFP4` | [WP-23](https://github.com/jeff-roche/ggml-xdna/blob/main/docs/WP-23-mxfp4-native-support.md) · [report-wp23](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp23.md) |
| **WP-24** | Granular MoE 2D-dense subspace offload (`GGML_XDNA_BYPASS_MOE=auto`, `1.2B` floor), unpinned `ggml_gallocr` compute arena, `96 MiB` `dst_staging` BO + deferred GPU watchdog | [WP-24](https://github.com/jeff-roche/ggml-xdna/blob/main/docs/WP-24-moe-subspace-hybrid-offload.md) · [report-wp24](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp24.md) |
| **WP-25** | `Dual-4×4` split-broadcast (`n_align = 256`, 8-ch DMA, Mode 2 spatial co-dispatch, `16.302 TOPS` `bfp16`), looped MoE (`Inkling-2-Mini`), and calibrated `M >= 128` MoE threshold | [WP-25](https://github.com/jeff-roche/ggml-xdna/blob/main/docs/WP-25-dual-4x4-array-and-looped-moe.md) · [report-wp25](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp25.md) |
