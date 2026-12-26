---
title: Quickstart
description: Run a model, serve it over HTTP, and measure prompt processing.
---

## Manage local GGUFs with `xdna-ctl`

Put your GGUFs in `~/.cache/ggml-xdna/models`, or point `GGML_XDNA_MODELS_DIR` at your existing model directory. `xdna-ctl` lists the files in that directory and its subdirectories without importing or copying them.

```sh
xdna-ctl model list
xdna-ctl model show Qwen_Qwen3-14B-Q4_K_M.gguf
xdna-ctl model run Qwen_Qwen3-14B-Q4_K_M.gguf -- -p "Summarize this document."
xdna-ctl model serve Qwen_Qwen3-14B-Q4_K_M.gguf -- --alias local-model
xdna-ctl model bench Qwen_Qwen3-14B-Q4_K_M.gguf
xdna-ctl bench Qwen_Qwen3-14B-Q4_K_M.gguf --compare --trace -- -r 1 --no-warmup
```

Use a path shown by `model list`, an absolute path, or a path beginning with `./` or `../`. For split GGUFs, pass the first shard. `run`, `serve`, and `bench` use the bundled llama.cpp tools with Vulkan and the recommended prefill batch settings (`-dev Vulkan0 -ngl 99 -b 512 -ub 512`). The server binds to `127.0.0.1` unless you override it. Additional flags are passed through to the underlying executable.

`xdna-ctl model bench` (or the top-level `xdna-ctl bench` alias) defaults to `-p 512,2048 -n 128`. Add `--compare` to run matched same-build stock Vulkan vs. XDNA hybrid benchmarks with throughput and AMDGPU hwmon PPT `J/token` deltas, `--energy` to sample PPT power on a single run, `--trace` to report catalog selection, NPU dispatches/warnings, and peak PRIME / PSS memory, or `--markdown` / `--json` for report-ready output. See the [benchmarking guide](../../guides/benchmarking/) for full flag details and examples.

For Bash autocomplete, add this line to `~/.bashrc`:

```bash
source <(xdna-ctl completions bash)
```

Completion suggests subcommands, power modes, `bench` flags, and GGUF paths from your inventory.

## Run llama.cpp directly

After [installing the v0.9.0 bundle](../installation/), run `xdna-ctl doctor` and check all seven catalog lines. Use the bundled executables on `PATH`, or prefix each with `/usr/local/bin/` or `~/.local/bin/`. Substitute your local GGUF paths.

```sh
llama-cli -dev Vulkan0 -ngl 99 -b 512 -ub 512 --ctx-checkpoints 0 \
  -m model-Q4_K_M.gguf
llama-cli -dev Vulkan0 -ngl 99 -b 512 -ub 512 --ctx-checkpoints 0 \
  -m Qwen_Qwen3-14B-Q8_0.gguf
llama-server -dev Vulkan0 -ngl 99 -b 512 -ub 512 --jinja \
  --alias local-model --host 127.0.0.1 --port 8080 -m model-Q4_K_M.gguf
llama-bench -dev Vulkan0 -ngl 99 -b 512 -ub 512 \
  -m model-Q4_K_M.gguf -p 512,2048 -n 128
```

The first model selects `q4v3-dual4x4-v4-m512`; `Q4_0` selects `q4-dual4x4-v4-m512`; dominant `Q8_0` selects `bfp16-dual4x4-v4-m512`; and `MXFP4` selects `mxfp4-dual4x4-v4-m512`. All four use Vulkan for decode.

`-b` sets the logical batch; `-ub` sets the physical microbatch presented to the backend. The `v4-m512` runtime reuses each weight pass over eight 64-token strips (`M_group = 512`). `-ub 512` fills a full pass in one burst and matches the [published methodology](../../benchmarks/dense-matrix/).

For a single prompt, `--ctx-checkpoints 0` prevents the interactive tools from splitting prefill around saved context boundaries. An unaligned microbatch stays on Vulkan.

To see native work, set `GGML_XDNA_TRACE=1` and run the benchmark or give `llama-cli` a sufficiently long prompt. Look for `[ggml-xdna] kernel catalog:` and `[ggml-xdna] NPU prefill M=...`. A catalog message alone indicates discovery; the prefill message confirms dispatch. Short prompts, small batches and decode can use Vulkan.

For a same-build stock comparison, use `xdna-ctl bench <model> --compare --trace`, or run `llama-bench` directly with `GGML_XDNA_DISABLE_SHARED=1`. See [configuration](../../reference/configuration/) for additional knobs.
