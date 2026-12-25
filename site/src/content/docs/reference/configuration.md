---
title: Configuration
description: Environment variables for placement, dispatch, diagnostics, and safety.
---

| Variable | Meaning |
| --- | --- |
| `GGML_XDNA_KERNEL_DIR` | Unset or `auto` selects `q4v3-4x8-v4-m512` for `Q4_K`, `q4-4x8-v4-m512` for `Q4_0`, or `bfp16-4x8-v4-m512` for dominant `Q8_0` (falling back to legacy M256 catalogs if only those are installed). The loader searches the executable's `../share/ggml-xdna/kernels`, `$XDG_DATA_HOME/ggml-xdna/kernels` (default `~/.local/share`), `/usr/local/share/ggml-xdna/kernels`, `/usr/share/ggml-xdna/kernels`, then the developer cache `~/.cache/ggml-xdna/kernels`. A path overrides auto selection. An empty value disables native dispatch. |
| `GGML_XDNA_BFP16_QUANTS` | Dominant `Q8_0` is auto-enabled when unset. Set `none` to disable BFP16 placement, or use a comma-separated list such as `q8_0,q6_k,q5_k,q4_1` with an explicit `unified-4x8` catalog. |
| `GGML_XDNA_Q2` | Defaults to `0`. Set `1` to allow `auto` to select an available `q2-4x8` catalog for dominant `Q2_K`. |
| `GGML_XDNA_MIN_WEIGHT_ELEMS` | Native weight placement cutoff per tensor, default `8388608`. `0` disables this cutoff. |
| `GGML_XDNA_MIN_MODEL_ELEMS` | Minimum total eligible dense elements for `auto` offload: default `1000000000` (1.0B) when a `v4-m512` catalog and GPU pack are active, or `2500000000` (2.5B) on legacy M256 catalogs / CPU pack. |
| `GGML_XDNA_FORCE` | Set `1` to bypass the `GGML_XDNA_MIN_MODEL_ELEMS` small-model floor in `auto` mode. |
| `GGML_XDNA_MIN_TOKENS` | Minimum token count for native dispatch, default `32`. Kernel-specific tile requirements also apply. |
| `GGML_XDNA_BYPASS_MOE` | Defaults to `1`. Set `0` to allow dense projections on MoE models. |
| `GGML_XDNA_GPU_PACK` | Defaults to `1` (Vulkan compute shader `pack_bfp16_xdna2.comp` packs activations directly into shared scratch). Set `0` to fall back to CPU packing. |
| `GGML_XDNA_GPU_WATCHDOG` | Defaults to `1` (Vulkan compute shader `check_finite_xdna2.comp`). Set `0` to fall back to the CPU watchdog. |
| `GGML_XDNA_QUEUE_DEPTH` | Pipeline depth for matching sibling projections (`ffn_gate`/`ffn_up`, `attn_k`/`attn_v`), default `2` (set `1` to disable pipelining). |
| `GGML_XDNA_STRICT_ALLOWLIST` | Set `1` to use only catalog entries instead of parametric shape discovery. |
| `GGML_XDNA_MAX_BO_GB` | Mapping budget, default `18` GiB. This includes a reserve for the native runtime; retain the established limit. |
| `GGML_XDNA_WATCHDOG` | `sampled` (default), `full` or `off`. Controls the NaN/Inf output check. |
| `GGML_XDNA_TRACE` | Set `1` for native dispatch and PRIME high-water logging. |
| `GGML_XDNA_PROFILE_PREFILL` | Set `1` to trace activation packing, buffer binding, sync, and watchdog time. |
| `GGML_XDNA_DISABLE_SHARED` | Set `1` for ordinary Vulkan with shared placement disabled. |
| `GGML_XDNA_MODELS_DIR` | Root of the `xdna-ctl model` and `xdna-ctl bench` inventory. Defaults to `~/.cache/ggml-xdna/models`. |

If an explicit catalog supplies its own shape policy, that policy takes precedence. The weight-size threshold, model-size floor, and token threshold control different decisions.

Contributor builds: `bash scripts/build-v4-catalogs.sh <out_dir>` reproduces all three release `v4-m512` catalogs (`q4v3-4x8-v4-m512/`, `q4-4x8-v4-m512/`, `bfp16-4x8-v4-m512/`). Optional catalogs outside the release bundle: `just build-kernels --weight-mode q2` writes `q2-4x8/`; `just build-kernels --unified-weights` writes `unified-4x8/`.
