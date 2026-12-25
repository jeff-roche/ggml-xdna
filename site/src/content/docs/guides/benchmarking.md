---
title: Benchmarking with xdna-ctl
description: Measure prompt processing, decode speed, PPT energy, and NPU dispatch with xdna-ctl bench.
---

`xdna-ctl bench` (and its equivalent subcommand `xdna-ctl model bench`) wraps the bundled `llama-bench` with XDNA-ready defaults, same-build A/B comparison against stock Vulkan, AMDGPU hwmon PPT power sampling, NPU dispatch and memory diagnostics, and Markdown or JSON report formatting.

## Basic usage

Pass a model from your `xdna-ctl model list` inventory (`GGML_XDNA_MODELS_DIR`, default `~/.cache/ggml-xdna/models`), an absolute path, or a `./` / `../` path:

```sh
xdna-ctl bench Qwen_Qwen3-14B-Q4_K_M.gguf
xdna-ctl model bench Qwen_Qwen3-14B-Q4_K_M.gguf --compare --trace
```

Without `--compare`, `--energy`, `--trace`, `--markdown`, or `--json`, `xdna-ctl bench` execs the bundled `llama-bench` directly with XDNA defaults:

```text
-dev Vulkan0 -ngl 99 -b 512 -ub 512 -p 512,2048 -n 128
```

If neither `GGML_XDNA_KERNEL_DIR` nor `GGML_XDNA_DISABLE_SHARED` is already set in your environment, plain mode sets `GGML_XDNA_KERNEL_DIR=auto`.

## Options

| Flag | Purpose |
| --- | --- |
| `--compare` | Run two sequential same-build arms — stock Vulkan (`GGML_XDNA_DISABLE_SHARED=1`, `GGML_XDNA_REPACK=0`, `GGML_XDNA_KERNEL_DIR=""`) and XDNA hybrid (`GGML_XDNA_REPACK=1`, `GGML_XDNA_KERNEL_DIR=auto` or your non-empty custom catalog) — and print per-workload throughput and PPT `J/token` deltas. |
| `--energy` | Sample the AMDGPU hwmon power sensor (`power1_average` or `power1_input`) every 50 ms during each measured workload window and report average watts, total joules, and `J/token`. In `--compare` mode, energy sampling runs automatically whenever the sensor is available; adding `--energy` forces energy columns to appear even if hwmon is unavailable. |
| `--trace` | Set `GGML_XDNA_TRACE=1` and sample process PSS from `/proc/<pid>/smaps_rollup`. Reports the selected kernel catalog, per-workload and total NPU dispatches, warnings/fallbacks/errors, peak PRIME mapping (mapped and including reserves against `GGML_XDNA_MAX_BO_GB`), and peak PSS. |
| `--markdown`, `--md` | Format the output as a GitHub-flavored Markdown table (with bulleted diagnostics when `--trace` or warnings are present). Cannot be combined with `--json`. |
| `--json` | Emit machine-readable JSON containing model metadata, sensor status, per-workload metrics, comparison deltas (in `--compare` mode), and diagnostics. Cannot be combined with `--markdown`. |
| `-h`, `--help` | Show command usage and options. |

## Passing extra `llama-bench` flags

Pass extra flags after `<model>` or after `--`. Any flag you specify overrides the corresponding default (`-dev`, `-ngl`, `-b`, `-ub`, `-p`, `-n`):

```sh
# Fast single-repetition cold A/B comparison matching the published crossover methodology
xdna-ctl bench Qwen2.5-32B-Instruct-Q4_K_M.gguf --compare --trace -- -r 1 --no-warmup -t 8

# Measure warmed prompt and decode speed across custom prompt lengths in Markdown
xdna-ctl bench Phi-4-Q4_K_M.gguf --compare --energy --trace --markdown -- -p 512,2048,4096 -n 128 -r 3

# Measure prefill at non-zero KV cache depth and export JSON for scripting
xdna-ctl bench Qwen_Qwen3-14B-Q8_0.gguf --compare --trace --json -- -p 512 -n 128 -d 0,2048 -r 1 > bench.json
```

When you pass a custom `GGML_XDNA_KERNEL_DIR` alongside `--compare`, the stock arm still disables native offload while the hybrid arm preserves your explicit catalog path.

## Interpreting `--compare --trace` output

- **Throughput Δ** is `(hybrid / stock - 1) × 100%`: positive values mean hybrid is faster.
- **Energy Δ** compares PPT `J/token`: negative values mean hybrid uses less package energy per token.
- **Hybrid NPU dispatches** counts native NPU prefill dispatches observed during each measured workload (`pp512`, `pp2048`, `pg...`). Decode workloads (`tg128`) run on Vulkan and normally report `0` NPU dispatches.
- **Peak PRIME** reports both mapped bytes and total mapped bytes plus runtime reserves against the `GGML_XDNA_MAX_BO_GB` budget (default `18 GiB`).
- **Warnings / fallbacks / errors** should all be `0` on healthy runs. Non-zero fallback counts indicate watchdog triggers or runtime errors that fell back to Vulkan.

For repeatable host power settings before benchmarking, see [Power modes](../power-modes/). For Bash completion of `xdna-ctl bench` flags and local GGUF paths, add `source <(xdna-ctl completions bash)` to `~/.bashrc`.
