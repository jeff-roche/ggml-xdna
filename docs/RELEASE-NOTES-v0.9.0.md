# ggml-xdna v0.9.0

The Linux x86-64 bundle runs `llama.cpp` with XDNA 2 prompt processing and RADV Vulkan decode over a single shared weight allocation. It uses the in-tree `amdxdna` driver and needs no AMD XRT.

## Highlights

- **WP-19 four-channel row-sliced `v4-m512` catalogs:** All three promoted catalogs now use four-channel row-sliced activation DMA (`ACT_ABI_V4`, `token_tiles = 8`, `M_group = 512`) so each weight pass serves a full `-ub 512` microbatch. Peak standalone 4×8 NPU throughput rose from **5.21 → 9.28 TOPS** (`q4v3`), **5.21 → 9.34 TOPS** (`q4`), and **6.72 → 12.18 TOPS** (`bfp16`).
- **WP-20 compact `Q4_XDNA2` v3 (`4.500 bpw`):** `Q4_K` models automatically use `q4v3-4x8-v4-m512` (`Q4Xdna2SuperBlock`, `0%` byte overhead vs. GGUF `Q4_K`), closing the Vulkan `tg128` decode regression from `-6.7%`–`-9.5%` down to **`-0.79%`–`-2.66%`** and reducing peak PRIME residency by **10–12.5%** (for example, `Qwen2.5-32B-Instruct` drops from `15.540` to **`14.026 GiB`**).
- **WP-21 GPU activation packing, GPU watchdog, and depth-2 pipelining:** Vulkan compute shaders (`pack_bfp16_xdna2.comp` and `check_finite_xdna2.comp`) eliminate **>98.9%** of CPU native overhead while keeping the NaN watchdog with clean Vulkan fallback, and queue-depth-2 sibling bursts pipeline matching `ffn_gate`/`ffn_up` and `attn_k`/`attn_v` pairs.
- **Three-catalog automatic selection:** `q4v3-4x8-v4-m512` for `Q4_K`, `q4-4x8-v4-m512` for `Q4_0` (splitting `Q4_0` from `Q4_K` in patch `0012`), and `bfp16-4x8-v4-m512` for dominant `Q8_0`. The small-model auto-routing floor drops from `2.5B` to **`1.0B`** eligible elements when a `v4-m512` catalog and GPU pack are active (retaining `2.5B` for legacy M256 catalogs or `GGML_XDNA_GPU_PACK=0`). MoE models continue to default to Vulkan.
- **New `xdna-ctl bench` command:** Run `xdna-ctl bench <model>` (or `xdna-ctl model bench <model>`) for XDNA-ready `llama-bench` defaults, `--compare` same-build stock Vulkan vs. hybrid A/B deltas, `--energy` AMDGPU hwmon PPT `J/token` sampling, `--trace` catalog/dispatch/PRIME/PSS diagnostics, and `--markdown` or `--json` output.
- **Stability and correctness fixes:** Resolved WP-18 RADV `ErrorDeviceLost` on multi-chunk `Q8_0` prompts via 8-token-tiled `mul_mat_bfp16_xdna2.comp` and per-node Vulkan submit splitting for `M > 1` fallback nodes; drained in-flight queue-depth-2 NPU slots cleanly on error before returning to Vulkan.

## Benchmarks (WP-20/21 on Radeon 860M)

Same-build stock Vulkan versus hybrid on AMD Ryzen AI 7 PRO 350 with Radeon 860M (RADV, `-b 512 -ub 512`, read-only `TURBO (4)`):

| Model | Catalog | `pp512` Δ | `pp2048` Δ | `pp2048` PPT J/tok Δ | `tg128` Δ | Peak PRIME + reserves (GiB) | Evidence |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3-14B `Q8_0` | `bfp16-4x8-v4-m512` | **+105.24%** | **+100.52%** | **-52.3%** | — | 13.797 | [WP-21](../test-results/report-wp21.md) |
| Qwen2.5-32B-Instruct `Q4_K_M` | `q4v3-4x8-v4-m512` | **+41.49%** | **+63.08%** | **-46.61%** | **-0.93%** | **14.026** | [WP-21](benchmarks/qwen2.5-32b-instruct.md#wp-21-retest-q4v3-4x8-v4-m512--gpu-packwatchdog--depth-2) |
| Phi-4 14B `Q4_K_M` | `q4v3-4x8-v4-m512` | **+50.49%** | **+49.41%** | — | **-1.09%** *(WP-20)* | **5.557** | [WP-20](../test-results/report-wp20.md) · [WP-21](../test-results/report-wp21.md) |
| Ornith-1.5-9B `Q4_K_M` | `q4v3-4x8-v4-m512` | **+51.59%** | **+52.13%** | — | **-2.66%** *(WP-20)* | **3.442** | [WP-20](../test-results/report-wp20.md) · [WP-21](../test-results/report-wp21.md) |
| Gemma 4 E4B `Q4_K_M` | `q4v3-4x8-v4-m512` | **+25.56%** *(warmed)* | **+22.96%** *(cold)* / **+24.03%** *(warmed)* | **-33.23%** | **-2.54%** | **1.601** | [WP-21](benchmarks/gemma-4-e4b-it.md#wp-21-retest-q4v3-4x8-v4-m512--gpu-packwatchdog--depth-2) |
| Gemma 4 E2B `Q4_K_M` | `q4v3-4x8-v4-m512` | **+14.76%** *(warmed)* | **+2.66%** *(cold)* / **+9.06%** *(warmed)* | **-13.53%** | **+0.01%** *(pair 1)* / **-1.89%** *(pair 2)* | **1.279** | [WP-21](benchmarks/gemma-4-e2b-it.md#wp-21-retest-q4v3-4x8-v4-m512--gpu-packwatchdog--depth-2) |

On 8-CU Krackan Point, WP-22 ([report](../test-results/report-wp22.md)) confirmed that concurrent GPU + NPU co-execution throttles the iGPU under the shared ~34 W PPT budget, so Path A sequential execution remains the default policy.

Optional experimental catalogs (`q2-4x8`, `unified-4x8`) remain outside the release bundle and can be built from source with `just build-kernels --weight-mode q2` or `just build-kernels --unified-weights`.

## Install and verify

Download `ggml-xdna-v0.9.0-linux-x86_64.tar.gz` and `SHA256SUMS` from the same [release](https://github.com/jeff-roche/ggml-xdna/releases/tag/v0.9.0):

```sh
sha256sum -c SHA256SUMS
tar -xzf ggml-xdna-v0.9.0-linux-x86_64.tar.gz
cd ggml-xdna-v0.9.0-linux-x86_64
sudo env PREFIX=/usr/local ./install.sh
/usr/local/bin/xdna-ctl doctor
```

The installer verifies the archive payload and all three bundled catalog manifests (`q4v3-4x8-v4-m512`, `q4-4x8-v4-m512`, and `bfp16-4x8-v4-m512`). Uninstall an earlier bundle before installing this one. For a user-only install, run `PREFIX="$HOME/.local" ./install.sh`. The bundle requires glibc 2.39 or newer, Vulkan with Mesa RADV, and an accessible `/dev/accel/accel0`.
