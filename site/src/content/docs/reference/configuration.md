---
title: Configuration
description: Environment variables for placement, dispatch, diagnostics, and safety.
---

| Variable | Meaning |
| --- | --- |
| `GGML_XDNA_KERNEL_DIR` | Release tools default to `auto`. They search the executable's `../share/ggml-xdna/kernels`, `$XDG_DATA_HOME/ggml-xdna/kernels` (default `~/.local/share`), `/usr/local/share/ggml-xdna/kernels`, `/usr/share/ggml-xdna/kernels`, then the developer cache `~/.cache/ggml-xdna/kernels`. A path selects an explicit catalog. An empty value disables native dispatch. |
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
