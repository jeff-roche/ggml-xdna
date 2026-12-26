---
title: Configuration
description: Environment variables for placement, dispatch, diagnostics, and safety.
---

| Variable | Meaning |
| --- | --- |
| `GGML_XDNA_KERNEL_DIR` | Unset or `auto` prefers `Dual-4×4` (`{q4v3,q4,bfp16,mxfp4}-dual4x4-v4-m512`, `n_align = 256`) when present, then bundled `4×8` (`q4v3-4x8-v4-m512` for `Q4_K`, `q4-4x8-v4-m512` for `Q4_0`, `bfp16-4x8-v4-m512` for dominant `Q8_0`, `mxfp4-4x8-v4-m512` for `MXFP4`), then legacy M256 catalogs. Searches `../share/ggml-xdna/kernels`, `$XDG_DATA_HOME/ggml-xdna/kernels` (default `~/.local/share`), `/usr/local/share/ggml-xdna/kernels`, `/usr/share/ggml-xdna/kernels`, then `~/.cache/ggml-xdna/kernels`. A path overrides auto selection; an empty value disables native dispatch. |
| `GGML_XDNA_BFP16_QUANTS` | Dominant `Q8_0` is auto-enabled when unset. Set `none` to disable BFP16 placement, or use a comma-separated list such as `q8_0,q6_k,q5_k,q4_1` with an explicit `unified-4x8` catalog. |
| `GGML_XDNA_Q2` | Defaults to `0`. Set `1` to allow `auto` to select an available `q2-4x8` catalog for dominant `Q2_K`. |
| `GGML_XDNA_MIN_WEIGHT_ELEMS` | Native weight placement cutoff per tensor: default `1048576` (`1.0M`) when a `v4-m512` catalog and GPU pack are active, or `8388608` (`8.0M`) for legacy catalogs / CPU pack. `0` disables this cutoff. |
| `GGML_XDNA_MIN_WEIGHT_K` | Minimum input dimension `K` per offloaded weight tensor: default `1024` for `v4-m512` + GPU pack (excluding low-TOPS `K = 256`/`512` projections), or `64` for legacy catalogs. |
| `GGML_XDNA_MIN_MODEL_ELEMS` | Minimum total eligible dense elements for `auto` offload: default `1000000000` (1.0B) when a `v4-m512` catalog and GPU pack are active, or `2500000000` (2.5B) on legacy M256 catalogs / CPU pack. |
| `GGML_XDNA_FORCE` | Set `1` to bypass the `GGML_XDNA_MIN_MODEL_ELEMS` and MoE subspace floors in `auto` mode. |
| `GGML_XDNA_MIN_TOKENS` | Minimum token count for native dispatch: defaults to `32` (effective `64` via `TILE_M`) on dense graphs and `128` on MoE graphs (`GGML_OP_MUL_MAT_ID` detected, per WP-25 Gate G25D). Set `64` to opt in to `M = 64` MoE speculative verification dispatch. |
| `GGML_XDNA_BYPASS_MOE` | Defaults to `auto` (WP-24): offloads 2D dense/shared projections on MoE models with `>= 1.2B` eligible elements while keeping routed experts on Vulkan, and auto-bypasses smaller pure-routed MoEs (`OLMoE-1B-7B`). Set `1` to force full Vulkan bypass or `0` to force MoE subspace admission. |
| `GGML_XDNA_MIN_MOE_DENSE_ELEMS` | Minimum eligible 2D dense weight elements for `GGML_XDNA_BYPASS_MOE=auto`, default `1200000000` (`1.2B`; looped MoE models with `blk.*.loop_*` control tensors scale effective volume by `2×`). |
| `GGML_XDNA_GPU_PACK` | Defaults to `1` (Vulkan compute shader `pack_bfp16_xdna2.comp` packs activations directly into shared scratch; unpinned compute arena uses `96 MiB` `dst_staging` + `copy_check_finite_xdna2.comp`). Set `0` to fall back to CPU packing. |
| `GGML_XDNA_GPU_WATCHDOG` | Defaults to `1` (deferred GPU NaN/Inf watchdog via `copy_check_finite_xdna2.comp` / `check_finite_xdna2.comp`). Set `0` to fall back to the CPU watchdog. |
| `GGML_XDNA_QUEUE_DEPTH` | Pipeline depth for matching sibling projections (`ffn_gate`/`ffn_up`, `attn_k`/`attn_v`), default `2` (set `1` to disable pipelining). `Dual-4×4` catalogs also spatially co-dispatch narrow sibling pairs (`N <= 2048`) in a single `EXEC_CMD`. |
| `GGML_XDNA_STRICT_ALLOWLIST` | Set `1` to use only catalog entries instead of parametric shape discovery. |
| `GGML_XDNA_MAX_BO_GB` | Mapping budget, default `18` GiB. This includes a reserve for the native runtime; retain the established limit. |
| `GGML_XDNA_WATCHDOG` | `sampled` (default), `full` or `off`. Controls the NaN/Inf output check. |
| `GGML_XDNA_TRACE` | Set `1` for native dispatch and PRIME high-water logging. |
| `GGML_XDNA_PROFILE_PREFILL` | Set `1` to trace activation packing, buffer binding, sync, and watchdog time. |
| `GGML_XDNA_DISABLE_SHARED` | Set `1` for ordinary Vulkan with shared placement disabled. |
| `GGML_XDNA_MODELS_DIR` | Root of the `xdna-ctl model` and `xdna-ctl bench` inventory. Defaults to `~/.cache/ggml-xdna/models`. |

If an explicit catalog supplies its own shape policy, that policy takes precedence. The weight-size threshold, model-size floor, and token threshold control different decisions.

Contributor builds: `bash scripts/build-v4-catalogs.sh <out_dir> [catalog...]` reproduces all seven bundled release catalogs (`q4v3-dual4x4-v4-m512`, `q4-dual4x4-v4-m512`, `bfp16-dual4x4-v4-m512`, `mxfp4-dual4x4-v4-m512`, `q4v3-4x8-v4-m512`, `q4-4x8-v4-m512`, `bfp16-4x8-v4-m512`) as well as `mxfp4-4x8-v4-m512`. Experimental catalogs: `just build-kernels --weight-mode q2` writes `q2-4x8/`; `just build-kernels --unified-weights` writes `unified-4x8/`.
