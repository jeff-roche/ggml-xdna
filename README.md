# ggml-xdna

**Single-copy XDNA 2 prompt processing and RADV Vulkan decode for `llama.cpp` on Linux.** Eligible GGUF weights are repacked into shared `dma-buf` storage that both accelerators read. The bundled runtime uses the in-tree `amdxdna` driver and requires no AMD XRT.

[Documentation](https://jeff-roche.github.io/ggml-xdna/) · [Releases](https://github.com/jeff-roche/ggml-xdna/releases) · [Model benchmark reports](docs/benchmarks/)

**v0.9.0** ships three four-channel row-sliced `v4-m512` catalogs selected automatically at model load: `q4v3-4x8-v4-m512` (`4.500 bpw` compact `Q4_XDNA2` v3) for `Q4_K`, `q4-4x8-v4-m512` for `Q4_0`, and `bfp16-4x8-v4-m512` for dominant `Q8_0`. Vulkan compute shaders handle BFP16 activation packing and the NaN watchdog, and queue-depth-2 bursts pipeline matching sibling projections. Dense models down to **1.0B** eligible elements auto-route to the NPU; MoE models default to Vulkan. No environment variables are required.

## v0.9.0 (WP-19–21) benchmark highlights

Same-build stock Vulkan versus hybrid on AMD Ryzen AI 7 PRO 350 with Radeon 860M (RADV), at `-b 512 -ub 512`. Compact `Q4_XDNA2` v3 brings `tg128` decode within `-0.79%` to `-2.66%` of stock while GPU packing and row-sliced `M=512` kernels drive large `pp512` and `pp2048` gains:

| Model | Catalog | `pp512` Δ | `pp2048` Δ | `pp2048` PPT J/tok Δ | `tg128` Δ | Peak PRIME (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-14B `Q8_0` | `bfp16-4x8-v4-m512` | **+105.24%** | **+100.52%** | **-52.3%** | — | 13.797 |
| Qwen2.5-32B-Instruct `Q4_K_M` | `q4v3-4x8-v4-m512` | **+41.49%** | **+63.08%** | **-46.61%** | **-0.93%** | 14.026 |
| Phi-4 14B `Q4_K_M` | `q4v3-4x8-v4-m512` | **+50.49%** | **+49.41%** | — | **-1.09%** | 5.557 |
| Ornith-1.5-9B `Q4_K_M` | `q4v3-4x8-v4-m512` | **+51.59%** | **+52.13%** | — | **-2.66%** | 3.442 |
| Gemma 4 E4B `Q4_K_M` | `q4v3-4x8-v4-m512` | **+25.56%** *(warm)* | **+22.96%** *(cold)* | **-33.23%** | **-2.54%** | 1.601 |
| Gemma 4 E2B `Q4_K_M` | `q4v3-4x8-v4-m512` | **+14.76%** *(warm)* | **+2.66%** *(cold)* | **-13.53%** | **+0.01%** | 1.279 |

See [WP-20](test-results/report-wp20.md), [WP-21](test-results/report-wp21.md), and the [v0.9.0 release notes](docs/RELEASE-NOTES-v0.9.0.md) for full details.

### Earlier 15-model v0.8.0 (`WP-10`–`13`) baseline highlights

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
tar -xf ggml-xdna-v0.9.0-linux-x86_64.tar.gz && sudo env PREFIX=/usr/local ./ggml-xdna-v0.9.0-linux-x86_64/install.sh
/usr/local/bin/xdna-ctl doctor
/usr/local/bin/llama-cli -dev Vulkan0 -ngl 99 -b 512 -ub 512 --ctx-checkpoints 0 -m model-Q4_K_M.gguf
```

`xdna-ctl doctor` verifies all three bundled catalogs: `q4v3-4x8-v4-m512`, `q4-4x8-v4-m512`, and `bfp16-4x8-v4-m512`. Start with standard `Q4_K_M`, `Q4_0`, or `Q8_0`.

Benchmark any local model or run a same-build stock Vulkan vs. hybrid A/B comparison with `xdna-ctl bench` (see the [benchmarking guide](https://jeff-roche.github.io/ggml-xdna/guides/benchmarking/)):

```sh
xdna-ctl bench model-Q4_K_M.gguf --compare --energy --trace
```

Run the bundled `llama-server` on `127.0.0.1:8080` to connect Jan, Open WebUI, or IDE agents through an OpenAI-compatible API. The [integration guide](https://jeff-roche.github.io/ggml-xdna/guides/integrations/) covers configuration and model aliases.

## Build from source

Clone recursively and build from the verified Vulkan patch series:

```sh
bash scripts/build-release.sh
install -m 755 target/release/libggml_xdna.so build/release-llama/bin/libggml-xdna.so
```

For native prefill, reproduce the verified v4-m512 catalogs with `bash scripts/build-v4-catalogs.sh build/release-llama/share/ggml-xdna/kernels`, or build kernels using the [host setup](SETUP.md). The [v0.9.0 release notes](docs/RELEASE-NOTES-v0.9.0.md) cover the bundled and optional catalogs.

Licensed under MIT or Apache-2.0, at your option.
