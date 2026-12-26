---
title: Quickstart
description: Run a model, serve it over HTTP, and measure prompt processing with xdna-ctl.
---

Use `xdna-ctl` to run, serve, and benchmark models with XDNA-ready defaults (`-dev VulkanN -ngl 99 -b 512 -ub 512 --ctx-checkpoints 0`, plus `--jinja` on `serve`). `xdna-ctl` automatically detects your integrated Mesa RADV `VulkanN` device index on multi-GPU hosts.

## Run, serve, and benchmark with `xdna-ctl`

Run local GGUFs from `~/.cache/ggml-xdna/models` (or set `GGML_XDNA_MODELS_DIR`), pass an absolute/`./` path, or fetch directly from Hugging Face with `-hf <repo>[:quant]`:

```sh
# Local GGUF inventory
xdna-ctl model list
xdna-ctl model show Qwen_Qwen3-14B-Q4_K_M.gguf

# Top-level shortcuts (run, serve, bench)
xdna-ctl run Qwen_Qwen3-14B-Q4_K_M.gguf -- -p "Summarize this document."
xdna-ctl serve Qwen_Qwen3-14B-Q4_K_M.gguf -- --alias local-model
xdna-ctl bench Qwen_Qwen3-14B-Q4_K_M.gguf --compare --energy --trace

# Or pull & run straight from Hugging Face (no pre-downloaded .gguf needed)
xdna-ctl run -hf bartowski/Qwen_Qwen3-14B-GGUF:Q8_0
xdna-ctl serve -hf bartowski/Qwen_Qwen3-14B-GGUF:Q8_0 -- --alias local-model
xdna-ctl bench -hf bartowski/Qwen_Qwen3-14B-GGUF:Q8_0 --compare --energy --trace
```

The server binds to `127.0.0.1:8080` with `--jinja` enabled by default so chat templates and tool calling work out of the box (pass `--no-jinja` to disable). Additional flags are passed straight through to `llama-cli`, `llama-server`, or `llama-bench`.

`xdna-ctl bench` defaults to `-p 512,2048 -n 128`. Add `--compare` to run matched same-build stock Vulkan vs. XDNA hybrid benchmarks with throughput and AMDGPU hwmon PPT `J/token` deltas, `--energy` to sample PPT power on a single run, `--trace` to report catalog selection, NPU dispatches/warnings, and peak PRIME / PSS memory, or `--markdown` / `--json` for report-ready output. See the [benchmarking guide](../../guides/benchmarking/) for full flag details and examples.

### Shell completions (Bash, Zsh, Fish)

Enable autocomplete for subcommands, power modes, `-hf`, `bench` flags, and local GGUF inventory paths:

```sh
# Bash (~/.bashrc)
source <(xdna-ctl completions bash)

# Zsh (~/.zshrc)
xdna-ctl completions zsh > "${fpath[1]}/_xdna-ctl"

# Fish
xdna-ctl completions fish > ~/.config/fish/completions/xdna-ctl.fish
```

## Advanced: run `llama.cpp` directly

After [installing the v0.9.0 bundle](../installation/), run `xdna-ctl doctor` to verify all seven catalog lines and note your integrated Mesa RADV `VulkanN` index. Use the bundled executables on `PATH` (or prefix with `/usr/local/bin/` or `~/.local/bin/`):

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

To see native work, set `GGML_XDNA_TRACE=1` and run the benchmark or give `llama-cli` a sufficiently long prompt. Look for `[ggml-xdna] kernel catalog:`, `[ggml-xdna] prefill threshold:`, and `[ggml-xdna] NPU prefill M=...`. Short prompts, small batches, and decode stay on Vulkan.

For a same-build stock comparison, use `xdna-ctl bench <model> --compare --trace`, or run `llama-bench` directly with `GGML_XDNA_DISABLE_SHARED=1`. See [configuration](../../reference/configuration/) for additional knobs.
