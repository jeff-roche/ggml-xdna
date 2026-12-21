---
title: Quickstart
description: Run a model, serve it over HTTP, and measure prompt processing.
---

Run these commands with the bundled executables on `PATH`, or prefix each executable with `/usr/local/bin/` for a system-wide install or `~/.local/bin/` for a user-only install. Replace `model-Q4_K_M.gguf` with your local GGUF.

```sh
llama-cli -dev Vulkan0 -ngl 99 -b 512 -ub 512 --ctx-checkpoints 0 -m model-Q4_K_M.gguf
llama-server -dev Vulkan0 -ngl 99 -b 512 -ub 512 --jinja --alias local-model --host 127.0.0.1 --port 8080 -m model-Q4_K_M.gguf
llama-bench -dev Vulkan0 -ngl 99 -b 512 -ub 512 -m model-Q4_K_M.gguf -p 512,2048 -n 128
```

`-b` sets the logical batch; `-ub` sets the physical microbatch presented to the backend. The `M=256` runtime reuses each weight tile over four 64-token strips. `-ub 512` keeps the microbatch large enough to use that reuse and matches the [published methodology](../../benchmarks/dense-matrix/).

For a single prompt, `--ctx-checkpoints 0` prevents the interactive tools from splitting prefill around saved context boundaries. An unaligned microbatch stays on Vulkan.

To see native work, set `GGML_XDNA_TRACE=1` and run the benchmark or give `llama-cli` a sufficiently long prompt. Look for `[ggml-xdna] kernel catalog:` and `[ggml-xdna] NPU prefill M=...`. A catalog message alone indicates discovery; the prefill message confirms dispatch. Short prompts, small batches and decode can use Vulkan.

For a same-build stock comparison, run the same command with `GGML_XDNA_DISABLE_SHARED=1`. See [configuration](../../reference/configuration/) for additional knobs.
