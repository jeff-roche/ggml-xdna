---
title: Configuration
description: Environment variables for placement, dispatch, diagnostics, and safety.
---

| Variable | Meaning |
| --- | --- |
| `GGML_XDNA_KERNEL_DIR` | Unset or `auto` selects `wp08-m256-runtime` for Q4 or `bfp16-4x8` for dominant `Q8_0`. The loader searches the executable's `../share/ggml-xdna/kernels`, `$XDG_DATA_HOME/ggml-xdna/kernels` (default `~/.local/share`), `/usr/local/share/ggml-xdna/kernels`, `/usr/share/ggml-xdna/kernels`, then the developer cache `~/.cache/ggml-xdna/kernels`. A path overrides auto selection. An empty value disables native dispatch. |
| `GGML_XDNA_BFP16_QUANTS` | Dominant `Q8_0` is auto-enabled when unset. Set `none` to disable BFP16 placement, or use a comma-separated list such as `q8_0,q6_k,q5_k,q4_1` with an explicit `unified-4x8` catalog. |
| `GGML_XDNA_Q2` | Defaults to `0`. Set `1` to allow `auto` to select an available `q2-4x8` catalog for dominant `Q2_K`. |
| `GGML_XDNA_MIN_WEIGHT_ELEMS` | Native weight placement cutoff, default `8388608`. `0` disables this cutoff. |
| `GGML_XDNA_MIN_TOKENS` | Minimum token count for native dispatch, default `32`. Kernel-specific tile requirements also apply. |
| `GGML_XDNA_BYPASS_MOE` | Defaults to `1`. Set `0` to allow dense projections on MoE models. |
| `GGML_XDNA_STRICT_ALLOWLIST` | Set `1` to use only catalog entries instead of parametric shape discovery. |
| `GGML_XDNA_MAX_BO_GB` | Mapping budget, default `18` GiB. This includes a reserve for the native runtime; retain the established limit. |
| `GGML_XDNA_WATCHDOG` | `sampled` (default), `full` or `off`. Controls the NaN/Inf output check. |
| `GGML_XDNA_TRACE` | Set `1` for native dispatch and PRIME high-water logging. |
| `GGML_XDNA_PROFILE_PREFILL` | Set `1` to trace activation packing, buffer binding, sync, and watchdog time. |
| `GGML_XDNA_DISABLE_SHARED` | Set `1` for ordinary Vulkan with shared placement disabled. |
| `GGML_XDNA_MODELS_DIR` | Root of the `xdna-ctl model` inventory. Defaults to `~/.cache/ggml-xdna/models`. |

If an explicit catalog supplies its own shape policy, that policy takes precedence. The weight-size threshold and the token threshold control different decisions.

Contributor builds: `just build-kernels --weight-mode bfp16` writes `bfp16-4x8/`; `just build-kernels --weight-mode q2` writes `q2-4x8/`; `just build-kernels --unified-weights` writes `unified-4x8/`. The last two are outside the release bundle.
