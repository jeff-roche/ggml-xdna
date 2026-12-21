# ggml-xdna

**Single-copy XDNA 2 prompt processing and RADV Vulkan decode for `llama.cpp` on Linux.** Eligible GGUF weights are repacked into shared `dma-buf` storage that both accelerators read. The bundled runtime uses the in-tree `amdxdna` driver and requires no AMD XRT.

[Documentation](https://jeff-roche.github.io/ggml-xdna/) · [Releases](https://github.com/jeff-roche/ggml-xdna/releases) · [Model benchmark reports](docs/benchmarks/)

**v0.8.0** selects the NPU catalog at model load: eligible dense `Q4_K` and `Q4_0` weights use WP-08; dominant `Q8_0` models use standalone BFP16. MoE models default to Vulkan. No environment variables are required.

## Long-prompt benchmark highlights

Same-build stock Vulkan versus hybrid on AMD Ryzen AI 7 PRO 350 with Radeon 860M (RADV), at `-b 512 -ub 512`. Several dense models gain long-prompt speed and save package energy; the full matrix also shows regressions and decode tradeoffs.

**Qwen3-14B `Q8_0`:** [WP-17](test-results/report-wp17.md) recorded **+15.92%** `pp2048` throughput and **14.65% less** PPT J/token, with **92.11%** of stock decode throughput.

| Model | Evidence | `pp2048` throughput Δ | `pp2048` PPT J/token Δ | `tg128` throughput Δ | Peak PRIME + reserves (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Phi-4 14B | WP-12 | +3.60% | -35.19% | -6.66% | 6.246 |
| Devstral Small 2 24B | WP-11 | +8.48% | -32.92% | -6.96% | 10.888 |
| Mistral Small 3.2 24B | WP-13 | +14.29% | -21.00% | -9.28% | 10.888 |
| Muse-Glimmer 30B | WP-10/11 | +14.95% | -20.30% | -5.82% | 12.573 |
| Qwen2.5-32B-Instruct | WP-10/11 | +11.63% | -16.54% | -7.80% | 15.540 |

See the [15-model dense crossover](https://jeff-roche.github.io/ggml-xdna/benchmarks/dense-matrix/) for the full comparison. MoE models default to Vulkan; the WP-13 OLMoE fixture used **0.000 GiB** PRIME plus reserves and matched stock Vulkan logits.

## Install and run

Download the Linux x86-64 archive and `SHA256SUMS` from the same [release](https://github.com/jeff-roche/ggml-xdna/releases). Use your downloaded tag in place of the example:

```sh
sha256sum -c SHA256SUMS
tar -xf ggml-xdna-v0.8.0-linux-x86_64.tar.gz && sudo env PREFIX=/usr/local ./ggml-xdna-v0.8.0-linux-x86_64/install.sh
/usr/local/bin/xdna-ctl doctor
/usr/local/bin/llama-cli -dev Vulkan0 -ngl 99 -b 512 -ub 512 --ctx-checkpoints 0 -m model-Q4_K_M.gguf
```

`xdna-ctl doctor` verifies both bundled catalogs, `wp08-m256-runtime` and `bfp16-4x8`. Start with standard `Q4_K_M` or `Q8_0`. See the [quickstart](https://jeff-roche.github.io/ggml-xdna/getting-started/quickstart/) for `llama-bench` and native dispatch logs.

Run the bundled `llama-server` on `127.0.0.1:8080` to connect Jan, Open WebUI, or IDE agents through an OpenAI-compatible API. The [integration guide](https://jeff-roche.github.io/ggml-xdna/guides/integrations/) covers configuration and model aliases.

## Build from source

Clone recursively and build from the verified Vulkan patch series:

```sh
bash scripts/build-release.sh
install -m 755 target/release/libggml_xdna.so build/release-llama/bin/libggml-xdna.so
```

For native prefill, put the verified catalogs from the release under `build/release-llama/share/ggml-xdna/kernels/`, or build kernels using the [host setup](SETUP.md). The [v0.8.0 release notes](docs/RELEASE-NOTES-v0.8.0.md) cover the optional catalogs.

Licensed under MIT or Apache-2.0, at your option.
