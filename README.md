# ggml-xdna

**Single-copy XDNA 2 prompt processing and RADV Vulkan decode for `llama.cpp` on Linux.** Eligible GGUF weights are repacked into shared `dma-buf` storage that both accelerators read. The bundled runtime uses the in-tree `amdxdna` driver and requires no AMD XRT.

[Documentation](https://jeff-roche.github.io/ggml-xdna/) · [Supported Hardware](https://jeff-roche.github.io/ggml-xdna/getting-started/hardware-and-requirements/) · [Releases](https://github.com/jeff-roche/ggml-xdna/releases) · [Model benchmark reports](docs/benchmarks/)

**v0.9.0** bundles seven audited `v4-m512` catalogs selected automatically at model load — four **WP-25 Dual-`4×4` split-broadcast (`n_align = 256`, 8-channel activation DMA, up to `16.3 TOPS` `bfp16`)** catalogs (`q4v3-dual4x4-v4-m512`, `q4-dual4x4-v4-m512`, `bfp16-dual4x4-v4-m512`, and **WP-23 native `mxfp4-dual4x4-v4-m512`**) alongside the three `4×8` `v4-m512` catalogs (`q4v3-4x8-v4-m512`, `q4-4x8-v4-m512`, `bfp16-4x8-v4-m512`). Vulkan compute activation packing + deferred GPU NaN watchdog over an unpinned `ggml_gallocr` compute arena, coalesced 1-Wave32 `BFP16_XDNA2` decode, and **WP-24 granular MoE subspace offload** (`1.2B` 2D-dense floor auto-routing `Qwen4-35B-A3B`, `Mistral 5 Nano 95B-A7B`, and looped `Inkling-2-Mini` while auto-bypassing small pure-routed MoEs such as `OLMoE-1B-7B`) work out of the box with zero environment variables.

## v0.9.0 (WP-19–25) benchmark highlights

Same-build stock Vulkan versus hybrid on AMD Ryzen AI 7 PRO 350 with Radeon 860M (RADV), at `-b 512 -ub 512`.

### Dense models (`Q4_K`, `Q8_0`, & `MXFP4`)

| Model | Catalog | `pp512` Δ | `pp2048` Δ | `pp2048` PPT J/tok Δ | `tg128` Δ | Peak PRIME (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-14B `Q8_0` | `bfp16-4x8-v4-m512` | **+105.24%** | **+100.52%** | **-52.3%** | — | 13.797 |
| Devstral Small 2 24B `MXFP4` | `mxfp4-4x8-v4-m512` | **+79.52%** | **+84.92%** | **-48.44%** | **-0.74%..-1.4%** *(steady)* | 11.145 |
| Qwen2.5-32B-Instruct `Q4_K_M` | `q4v3-4x8-v4-m512` | **+41.49%** | **+63.08%** | **-46.61%** | **-0.93%** | 14.026 |
| Qwen3.8-27B `MXFP4` | `mxfp4-4x8-v4-m512` | **+28.46%** | **+52.16%** | **-34.51%** | -7.94% *(ramp)* | 11.793 |
| Phi-4 14B `Q4_K_M` | `q4v3-4x8-v4-m512` | **+50.49%** | **+49.41%** | — | **-1.09%** | 5.557 |
| Ornith-1.5-9B `Q4_K_M` | `q4v3-4x8-v4-m512` | **+51.59%** | **+52.13%** | — | **-2.66%** | 3.442 |
| Gemma 4 E4B `Q4_K_M` *(WP-24/25)* | `q4v3-dual4x4-v4-m512` | **+31.69%+** | **+34.33%+** | **-33.23%** *(WP-21)* | **-2.18%** | 1.601 |
| Gemma 4 12B IT `MXFP4` | `mxfp4-4x8-v4-m512` | **+15.32%** | **+14.24%** | **-12.46%** | -3.77% *(ramp)* | 3.846 |
| Gemma 4 E2B `Q4_K_M` | `q4v3-4x8-v4-m512` | **+14.76%** *(warm)* | **+2.66%** *(cold)* | **-13.53%** | **+0.01%** | 1.279 |

### Sparse, hybrid-linear, & looped MoE models (WP-24 & WP-25, zero env flags)

| Model (GGUF Size) | Auto-Route / Catalog | `pp512` Δ | `pp2048` Δ | PPT J/tok Δ | `tg128` Δ | Peak PRIME (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen4-35B-A3B](docs/benchmarks/qwen4-35b-a3b.md) (`33.74 GiB`) | `bfp16-dual4x4-v4-m512` (`178→129` `EXEC_CMD`) | **+4.46%** *(28W)* / **+6.07%** *(cold)* | **+3.17%** *(28W)* / **+5.79%** *(cold)* | **-7.7%..-22.2%** | **-1.35%..+1.98%** | 1.428 |
| [Inkling-2-Mini](docs/benchmarks/inkling-2-mini.md) (`16.41 GiB`, 48 looped layers) | `bfp16-dual4x4-v4-m512` (`240` proj/pass) | **+11.33%** *(balanced)* / -0.80% *(28W)* | **+8.12%** *(balanced)* / -1.06% *(28W)* | **-3.5%..-16.4%** | -5.99% *(tg32 -2.35%)* | 0.653 |
| [Mistral 5 Nano 95B-A7B](docs/benchmarks/mistral-5-nano-95b-a7b.md) (`49.70 GiB`) | `bfp16-4x8-v4-m512` (`0 MiB` swap @ 64K) | **+11.30%** *(fresh `-fa 1`)* / -2.84% *(28W)* | -4.32% *(28W)* | +2.9% *(28W)* | **-2.58%** | 3.897 |
| OLMoE-1B-7B (`3.92 GiB`, control) | Auto-bypass (`0` NPU ops) | -0.60% | -1.09% | parity | -1.01% | **0.000** |

### Earlier 15-model v0.8.0 (`WP-10`–`13`) baseline highlights

| Model | Evidence | `pp2048` throughput Δ | `pp2048` PPT J/token Δ | `tg128` throughput Δ | Peak PRIME + reserves (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Phi-4 14B | WP-12 | +3.60% | -35.19% | -6.66% | 6.246 |
| Devstral Small 2 24B | WP-11 | +8.48% | -32.92% | -6.96% | 10.888 |
| Mistral Small 3.2 24B | WP-13 | +14.29% | -21.00% | -9.28% | 10.888 |
| Muse-Glimmer 30B | WP-10/11 | +14.95% | -20.30% | -5.82% | 12.573 |
| Qwen2.5-32B-Instruct | WP-10/11 | +11.63% | -16.54% | -7.80% | 15.540 |

See [WP-20](test-results/report-wp20.md), [WP-21](test-results/report-wp21.md), [WP-23](test-results/report-wp23.md), [WP-24](test-results/report-wp24.md), [WP-25](test-results/report-wp25.md), and the [v0.9.0 release notes](docs/RELEASE-NOTES-v0.9.0.md) for full details, or browse the [dense crossover](https://jeff-roche.github.io/ggml-xdna/benchmarks/dense-matrix/) and [MoE & MXFP4 benchmarks](https://jeff-roche.github.io/ggml-xdna/benchmarks/moe-and-mxfp4/).

## Install and run

Download the Linux x86-64 archive and `SHA256SUMS` from the same [release](https://github.com/jeff-roche/ggml-xdna/releases). Use your downloaded tag in place of the example:

```sh
sha256sum -c SHA256SUMS
tar -xf ggml-xdna-v0.9.0-linux-x86_64.tar.gz && sudo env PREFIX=/usr/local ./ggml-xdna-v0.9.0-linux-x86_64/install.sh
/usr/local/bin/xdna-ctl doctor
/usr/local/bin/llama-cli -dev Vulkan0 -ngl 99 -b 512 -ub 512 --ctx-checkpoints 0 -m model-Q4_K_M.gguf
```

`xdna-ctl doctor` verifies all seven bundled catalogs (`{q4v3,q4,bfp16,mxfp4}-dual4x4-v4-m512` and `{q4v3,q4,bfp16}-4x8-v4-m512`). Start with standard `Q4_K_M`, `Q4_0`, `Q8_0`, or `MXFP4` with no extra setup.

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

Reproduce the verified `v4-m512` catalogs (including optional `mxfp4-4x8-v4-m512` and Dual-`4×4` `{q4v3,q4,bfp16,mxfp4}-dual4x4-v4-m512` catalogs) with `bash scripts/build-v4-catalogs.sh build/release-llama/share/ggml-xdna/kernels [catalog...]`, or build kernels using the [host setup](SETUP.md). The [v0.9.0 release notes](docs/RELEASE-NOTES-v0.9.0.md) cover the bundled and optional catalogs.

Licensed under MIT or Apache-2.0, at your option.
