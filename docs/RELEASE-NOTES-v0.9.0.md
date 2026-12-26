# ggml-xdna v0.9.0

The Linux x86-64 bundle runs `llama.cpp` with XDNA 2 prompt processing and RADV Vulkan decode over a single shared weight allocation. It uses the in-tree `amdxdna` driver and needs no AMD XRT.

## Highlights

- **WP-19 four-channel row-sliced `v4-m512` catalogs:** All three bundled catalogs use four-channel row-sliced activation DMA (`ACT_ABI_V4`, `token_tiles = 8`, `M_group = 512`) so each weight pass serves a full `-ub 512` microbatch. Standalone 4×8 NPU peak throughput rose from **5.21 → 9.28 TOPS** (`q4v3`), **5.21 → 9.34 TOPS** (`q4`), and **6.72 → 12.18 TOPS** (`bfp16`).
- **WP-20 compact `Q4_XDNA2` v3 (`4.500 bpw`):** `Q4_K` models automatically use `q4v3-4x8-v4-m512` (`Q4Xdna2SuperBlock`, `0%` byte overhead vs. GGUF `Q4_K`), closing the Vulkan `tg128` decode regression from `-6.7%`–`-9.5%` down to **`-0.79%`–`-2.66%`** and reducing peak PRIME residency by **10–12.5%** (`Qwen2.5-32B-Instruct`: `15.540` → **`14.026 GiB`**).
- **WP-21 GPU activation packing, GPU watchdog, and depth-2 pipelining:** Vulkan compute shaders (`pack_bfp16_xdna2.comp` and `check_finite_xdna2.comp`) eliminate **>98.9%** of CPU native overhead while keeping the NaN watchdog with clean Vulkan fallback, and queue-depth-2 sibling bursts pipeline matching `ffn_gate`/`ffn_up` and `attn_k`/`attn_v` pairs.
- **WP-23 native `MXFP4_XDNA2` (`4.250 bpw`, `0%` overhead):** Adds canonical `8,704 B` `Mxfp4Xdna2SuperBlock` ABI, streaming repacker, AIE2P LUT kernel (**11.623 TOPS** at `5120×17408 M=512`, `+25.2%` vs. `q4v3`), and Wave32 LDS LUT Vulkan decode/fallback shaders (`+0.60%` vs. stock). Delivers **+79.5% `pp512` / +84.9% `pp2048` / -50.8% `J/tok`** on `Devstral Small 2 24B MXFP4` and **+52.2% `pp2048`** on `Qwen3.8-27B MXFP4`.
- **WP-24 MoE subspace hybrid offload & unpinned compute arena:** Replaces the blanket MoE bypass with `GGML_XDNA_BYPASS_MOE=auto` (`1.2B` eligible 2D-dense floor, strict router/expert/PLE exclusions, `1.0M` per-weight cutoff, `K >= 1024`, rectangular `RESHAPE` view admission). Unpins KV cache, DeltaNet/SSM states, and the entire `ggml_gallocr` compute arena into cached RADV `DEVICE_LOCAL` memory via a `96 MiB` `dst_staging` BO + deferred `copy_check_finite_xdna2.comp` watchdog (cutting pure-GPU `CONCAT`/`ADD`/`TANH` by `1.5–2.0×` and lifting `Gemma 4 E4B` to **`+31.69% pp512` / `+34.33% pp2048`**). Upgrades `mul_mat_vec_bfp16_xdna2.comp` to coalesced Wave32 `subgroupShuffleXor` (`4–10%` faster per kernel than stock `Q8_0`). Auto-routes `Qwen4-35B-A3B` and `Mistral 5 Nano 95B-A7B` (`3.90 GiB` PRIME, `0 MiB` swap growth at 64K context) while auto-bypassing small pure-routed MoEs (`OLMoE-1B-7B`: `0` NPU dispatches, byte-identical logits).
- **WP-25 Dual-`4×4` split-broadcast (`n_align = 256`, 8-channel activation DMA) & looped MoE:** Adds `--split-broadcast 2` AIE2P topology and 5-binding `DualGemmShape` driver supporting Mode 1 (odd-`256` widths such as `Inkling-2-Mini` `N = 2304` with `0%` padding), Mode 2 (spatial dual-sibling co-dispatch `P_L ‖ P_R` in 1 `EXEC_CMD`), and Mode 3 (wide `512`-aligned). Raises standalone `bfp16` peak to **16.302 TOPS** (`+33.8%` vs. `4×8`) at `M=512` and **5.629 TOPS** (`+75%`) at `M=64`, cuts `Qwen4-35B-A3B` `EXEC_CMD`s `178 → 129` (`-27.5%`), upgrades `mul_mat_vec_bfp16_xdna2.comp` to 1-Wave32 (`rows_per_wg = 8`) to eliminate `N = 2304` tail waves, and calibrates default MoE `min_prefill_tokens = 128` (`+10.81%` tok/s, `-9.88%` `J/tok` at `M = 128` on `Qwen4`; `0` dispatches at `M = 64`; `GGML_XDNA_MIN_TOKENS=64` opts in).
- **New `xdna-ctl bench` command:** Run `xdna-ctl bench <model>` (or `xdna-ctl model bench <model>`) for XDNA-ready `llama-bench` defaults, `--compare` same-build stock Vulkan vs. hybrid A/B deltas, `--energy` AMDGPU hwmon PPT `J/token` sampling, `--trace` catalog/dispatch/PRIME/PSS diagnostics, and `--markdown` or `--json` output.
- **Upstream `llama.cpp` rebase & stability fixes:** Rebased `third_party/llama.cpp` onto upstream master with verified Vulkan-only patch series `0001–0015`; resolved WP-18 RADV `ErrorDeviceLost` on multi-chunk `Q8_0` prompts and drained in-flight queue-depth-2 NPU slots cleanly on error before returning to Vulkan.

## Benchmarks (WP-20–25 on Radeon 860M)

Same-build stock Vulkan versus hybrid on AMD Ryzen AI 7 PRO 350 with Radeon 860M (RADV, `-b 512 -ub 512`):

### Dense models

| Model | Catalog | `pp512` Δ | `pp2048` Δ | `pp2048` PPT J/tok Δ | `tg128` Δ | Peak PRIME (GiB) | Evidence |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3-14B `Q8_0` | `bfp16-4x8-v4-m512` | **+105.24%** | **+100.52%** | **-52.3%** | — | 13.797 | [WP-21](../test-results/report-wp21.md) |
| Devstral Small 2 24B `MXFP4` | `mxfp4-4x8-v4-m512` | **+79.52%** | **+84.92%** | **-48.44%** | **-0.74%..-1.4%** *(steady)* | 11.145 | [WP-23](../test-results/report-wp23.md) |
| Qwen2.5-32B-Instruct `Q4_K_M` | `q4v3-4x8-v4-m512` | **+41.49%** | **+63.08%** | **-46.61%** | **-0.93%** | **14.026** | [WP-21](benchmarks/qwen2.5-32b-instruct.md#wp-21-retest-q4v3-4x8-v4-m512--gpu-packwatchdog--depth-2) |
| Qwen3.8-27B `MXFP4` | `mxfp4-4x8-v4-m512` | **+28.46%** | **+52.16%** | **-34.51%** | -7.94% *(ramp)* | 11.793 | [WP-23](../test-results/report-wp23.md) |
| Phi-4 14B `Q4_K_M` | `q4v3-4x8-v4-m512` | **+50.49%** | **+49.41%** | — | **-1.09%** *(WP-20)* | **5.557** | [WP-20](../test-results/report-wp20.md) · [WP-21](../test-results/report-wp21.md) |
| Ornith-1.5-9B `Q4_K_M` | `q4v3-4x8-v4-m512` | **+51.59%** | **+52.13%** | — | **-2.66%** *(WP-20)* | **3.442** | [WP-20](../test-results/report-wp20.md) · [WP-21](../test-results/report-wp21.md) |
| Gemma 4 E4B `Q4_K_M` | `q4v3-dual4x4-v4-m512` | **+31.69%+** | **+34.33%+** | **-33.23%** *(WP-21)* | **-2.18%** | **1.601** | [WP-24](../test-results/report-wp24.md) · [WP-25](../test-results/report-wp25.md) |
| Gemma 4 12B IT `MXFP4` | `mxfp4-4x8-v4-m512` | **+15.32%** | **+14.24%** | **-12.46%** | -3.77% *(ramp)* | 3.846 | [WP-23](../test-results/report-wp23.md) |
| Gemma 4 E2B `Q4_K_M` | `q4v3-4x8-v4-m512` | **+14.76%** *(warm)* | **+2.66%** *(cold)* / **+9.06%** *(warm)* | **-13.53%** | **+0.01%** / **-1.89%** | **1.279** | [WP-21](benchmarks/gemma-4-e2b-it.md#wp-21-retest-q4v3-4x8-v4-m512--gpu-packwatchdog--depth-2) |

### Sparse, hybrid-linear, & looped MoE models

| Model | Catalog | `pp512` Δ | `pp2048` Δ | PPT J/tok Δ | `tg128` Δ | Peak PRIME (GiB) | Evidence |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen4-35B-A3B `UD-Q4_K_XL` | `bfp16-dual4x4-v4-m512` | **+4.46%** *(28W)* / **+6.07%** *(cold)* | **+3.17%** *(28W)* / **+5.79%** *(cold)* | **-7.7%..-22.2%** | **-1.35%..+1.98%** | **1.428** | [Qwen4](benchmarks/qwen4-35b-a3b.md) · [WP-25](../test-results/report-wp25.md) |
| Inkling-2-Mini `UD-Q4_K_XL` *(48 looped)* | `bfp16-dual4x4-v4-m512` | **+11.33%** *(balanced)* / -0.80% *(28W)* | **+8.12%** *(balanced)* / -1.06% *(28W)* | **-3.5%..-16.4%** | -5.99% *(tg32 -2.35%)* | **0.653** | [Inkling-2](benchmarks/inkling-2-mini.md) · [WP-25](../test-results/report-wp25.md) |
| Mistral 5 Nano 95B-A7B (`49.7 GiB`) | `bfp16-4x8-v4-m512` | **+11.30%** *(fresh `-fa 1`)* / -2.84% *(28W)* | -4.32% *(28W)* | +2.9% *(28W)* | **-2.58%** | **3.897** | [Mistral 5 Nano](benchmarks/mistral-5-nano-95b-a7b.md) · [WP-24](../test-results/report-wp24.md) |
| OLMoE-1B-7B `Q4_K_M` *(control)* | Auto-bypass (`0` ops) | -0.60% | -1.09% | parity | -1.01% | **0.000** | [WP-24](../test-results/report-wp24.md) |

On 8-CU Krackan Point, WP-22 ([report](../test-results/report-wp22.md)) confirmed that concurrent GPU + NPU co-execution throttles the iGPU under the shared ~34 W PPT budget, so Path A sequential execution remains the default policy.

## Bundled & optional catalogs

The `v0.9.0` binary archive bundles and SHA-256 verifies all **seven** promoted `v4-m512` catalogs out of the box:
- **Dual-`4×4` split-broadcast (`n_align = 256`, 8-ch activation DMA, auto-preferred):** `q4v3-dual4x4-v4-m512` (`Q4_K`), `q4-dual4x4-v4-m512` (`Q4_0`), `bfp16-dual4x4-v4-m512` (`Q8_0`), and `mxfp4-dual4x4-v4-m512` (`MXFP4`).
- **`4×8` single-broadcast (`n_align = 512`, retained for compatibility & A/B overrides):** `q4v3-4x8-v4-m512`, `q4-4x8-v4-m512`, and `bfp16-4x8-v4-m512`.

All seven catalogs can be reproduced from source with `bash scripts/build-v4-catalogs.sh <out_dir> [catalog...]`. Experimental catalogs (`q2-4x8`, `unified-4x8`) remain outside the release bundle and can be built from source with `just build-kernels --weight-mode q2` or `just build-kernels --unified-weights`.

## Install and verify

Download `ggml-xdna-v0.9.0-linux-x86_64.tar.gz` and `SHA256SUMS` from the same [release](https://github.com/jeff-roche/ggml-xdna/releases/tag/v0.9.0):

```sh
sha256sum -c SHA256SUMS
tar -xzf ggml-xdna-v0.9.0-linux-x86_64.tar.gz
cd ggml-xdna-v0.9.0-linux-x86_64
sudo env PREFIX=/usr/local ./install.sh
/usr/local/bin/xdna-ctl doctor
```

The installer verifies the archive payload and all seven bundled catalog manifests (`{q4v3,q4,bfp16,mxfp4}-dual4x4-v4-m512` and `{q4v3,q4,bfp16}-4x8-v4-m512`). Uninstall an earlier bundle before installing this one. For a user-only install, run `PREFIX="$HOME/.local" ./install.sh`. The bundle requires glibc 2.39 or newer, Vulkan with Mesa RADV, and an accessible `/dev/accel/accel0`.
