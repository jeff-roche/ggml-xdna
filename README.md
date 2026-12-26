# ggml-xdna

**Up to 2× faster prompt processing and ~50% lower energy per token on AMD Ryzen AI Linux systems** — pairing the **XDNA 2 NPU** for prefill with **Mesa RADV Vulkan** for decode over a single shared `dma-buf` weight allocation. No AMD XRT required (uses the mainline Linux `amdxdna` driver).

[Documentation](https://jeff-roche.github.io/ggml-xdna/) · [Supported Hardware](https://jeff-roche.github.io/ggml-xdna/getting-started/hardware-and-requirements/) · [Benchmarks](https://jeff-roche.github.io/ggml-xdna/benchmarks/dense-matrix/) · [Architecture & Log](https://jeff-roche.github.io/ggml-xdna/reference/architecture/) · [Releases](https://github.com/jeff-roche/ggml-xdna/releases) · [Discussions](https://github.com/jeff-roche/ggml-xdna/discussions)

**Turnkey bundle:** `ggml-xdna` ships a patched `llama.cpp` bundle (`xdna-ctl`, `llama-cli`, `llama-server`, `llama-bench`) with an OpenAI-compatible server for local apps and coding agents (Open WebUI, Jan, Cline, Roo Code, Continue, Zed) rather than a drop-in `.so` for unpatched Ollama or LM Studio.

**How workloads split:** XDNA 2 accelerates prefill batches (`M >= 64` dense / `M >= 128` eligible MoE) for RAG, coding agents, and long contexts. Single-token decode (`M = 1`) and small batches run on Mesa RADV Vulkan reading the exact same resident weights (`0%` duplication in unified RAM).

<p align="center">
  <img src="docs/images/benchmark-chart.svg" alt="Stock Vulkan vs. XDNA 2 Hybrid pp2048 throughput speedup and PPT energy reduction" width="100%" />
</p>

## Benchmarks (`v0.9.0`)

Same-build stock Mesa RADV Vulkan versus XDNA 2 hybrid on **AMD Ryzen AI 7 PRO 350** (Krackan Point, 8-CU Radeon 860M, `-b 512 -ub 512`). Community reports from **Strix Point (16 CU)** and **Strix Halo (40 CU)** owners are welcome in [GitHub Discussions](https://github.com/jeff-roche/ggml-xdna/discussions/23).

### Dense models (`Q4_K`, `Q8_0`, & `MXFP4`)

| Model | Catalog | `pp512` Δ | `pp2048` Δ | `pp2048` PPT J/tok Δ | `tg128` Δ | Peak PRIME (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-14B `Q8_0` | `bfp16-4x8-v4-m512` | **+105.24%** | **+100.52%** | **-52.3%** | — | 13.797 |
| Devstral Small 2 24B `MXFP4` | `mxfp4-4x8-v4-m512` | **+79.52%** | **+84.92%** | **-48.44%** | **-0.74%..-1.4%** *(steady)* | 11.145 |
| Qwen2.5-32B-Instruct `Q4_K_M` | `q4v3-4x8-v4-m512` | **+41.49%** | **+63.08%** | **-46.61%** | **-0.93%** | 14.026 |
| Qwen3.8-27B `MXFP4` | `mxfp4-4x8-v4-m512` | **+28.46%** | **+52.16%** | **-34.51%** | -7.94% *(ramp)* | 11.793 |
| Phi-4 14B `Q4_K_M` | `q4v3-4x8-v4-m512` | **+50.49%** | **+49.41%** | — | **-1.09%** *(WP-20)* | 5.557 |
| Ornith-1.5-9B `Q4_K_M` | `q4v3-4x8-v4-m512` | **+51.59%** | **+52.13%** | — | **-2.66%** *(WP-20)* | 3.442 |
| Gemma 4 E4B `Q4_K_M` *(WP-24/25)* | `q4v3-dual4x4-v4-m512` | **+31.69%+** | **+34.33%+** | **-33.23%** *(WP-21)* | **-2.18%** | 1.601 |
| Gemma 4 12B IT `MXFP4` | `mxfp4-4x8-v4-m512` | **+15.32%** | **+14.24%** | **-12.46%** | -3.77% *(ramp)* | 3.846 |
| Gemma 4 E2B `Q4_K_M` | `q4v3-4x8-v4-m512` | **+14.76%** *(warm)* | **+2.66%** *(cold)* | **-13.53%** | **+0.01%** | 1.279 |

### Sparse, hybrid-linear, & looped MoE models (zero env flags)

| Model (GGUF Size) | Auto-Route / Catalog | `pp512` Δ | `pp2048` Δ | PPT J/tok Δ | `tg128` Δ | Peak PRIME (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen4-35B-A3B](docs/benchmarks/qwen4-35b-a3b.md) (`33.74 GiB`) | `bfp16-dual4x4-v4-m512` (`178→129` `EXEC_CMD`) | **+4.46%** *(28W)* / **+6.07%** *(cold)* | **+3.17%** *(28W)* / **+5.79%** *(cold)* | **-7.7%..-22.2%** | **-1.35%..+1.98%** | 1.428 |
| [Inkling-2-Mini](docs/benchmarks/inkling-2-mini.md) (`16.41 GiB`, 48 looped layers) | `bfp16-dual4x4-v4-m512` (`240` proj/pass) | **+11.33%** *(balanced)* / -0.80% *(28W)* | **+8.12%** *(balanced)* / -1.06% *(28W)* | **-3.5%..-16.4%** | -5.99% *(tg32 -2.35%)* | 0.653 |
| [Mistral 5 Nano 95B-A7B](docs/benchmarks/mistral-5-nano-95b-a7b.md) (`49.70 GiB`) | `bfp16-4x8-v4-m512` (`0 MiB` swap @ 64K) | **+11.30%** *(fresh `-fa 1`)* / -2.84% *(28W)* | -4.32% *(28W)* | +2.9% *(28W)* | **-2.58%** | 3.897 |
| OLMoE-1B-7B (`3.92 GiB`, control) | Auto-bypass (`0` NPU ops) | -0.60% | -1.09% | parity | -1.01% | **0.000** |

See the [v0.9.1](docs/RELEASE-NOTES-v0.9.1.md) and [v0.9.0](docs/RELEASE-NOTES-v0.9.0.md) release notes, [dense crossover matrix](https://jeff-roche.github.io/ggml-xdna/benchmarks/dense-matrix/), [MoE & MXFP4 benchmarks](https://jeff-roche.github.io/ggml-xdna/benchmarks/moe-and-mxfp4/), and [Architecture & Engineering Log](https://jeff-roche.github.io/ggml-xdna/reference/architecture/) for full methodology and telemetry.

## How it works

<p align="center">
  <img src="docs/images/architecture-dmabuf.svg" alt="Single-copy unified LPDDR5X dma-buf architecture" width="100%" />
</p>

## Install and run

Requires a Linux `6.14+` (`6.17+` recommended) Ryzen AI system with a `4×8` XDNA 2 NPU, Mesa RADV, and `glibc >= 2.39`. See [Supported Hardware & Linux Requirements](https://jeff-roche.github.io/ggml-xdna/getting-started/hardware-and-requirements/) for `render` group, `tdr_timeout_ms`, and `memlock` tuning, or [`packaging/README.md`](packaging/README.md) for Arch/CachyOS (`PKGBUILD`) and NixOS (`flake.nix`).

Download the archive and `SHA256SUMS` from the same [release](https://github.com/jeff-roche/ggml-xdna/releases):

```sh
sha256sum -c SHA256SUMS
tar -xf ggml-xdna-v0.9.1-linux-x86_64.tar.gz
sudo env PREFIX=/usr/local ./ggml-xdna-v0.9.1-linux-x86_64/install.sh
xdna-ctl doctor
```

Run, serve (with `--jinja` enabled by default), or benchmark local `.gguf` files or Hugging Face repos directly — `xdna-ctl` supplies the optimal `-dev VulkanN -ngl 99 -b 512 -ub 512 --ctx-checkpoints 0` flags automatically:

```sh
xdna-ctl run model-Q4_K_M.gguf
xdna-ctl serve -hf bartowski/Qwen_Qwen3-14B-GGUF:Q8_0 -- --alias local-model
xdna-ctl bench model-Q4_K_M.gguf --compare --energy --trace --markdown
```

Enable shell completions for Bash, Zsh, or Fish with `xdna-ctl completions <bash|zsh|fish>`. Upgrade an existing installation atomically with `sudo -- /usr/local/bin/xdna-ctl update` (or `./install.sh --upgrade`).

## Build from source

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SETUP.md](SETUP.md) for prerequisites, architecture invariants, and kernel reproduction:

```sh
git clone --recursive https://github.com/jeff-roche/ggml-xdna.git
cd ggml-xdna
bash scripts/build-release.sh
install -m 755 target/release/libggml_xdna.so build/release-llama/bin/libggml-xdna.so
bash scripts/build-v4-catalogs.sh build/release-llama/share/ggml-xdna/kernels
```

Licensed under **MIT OR Apache-2.0** ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)), at your option.
