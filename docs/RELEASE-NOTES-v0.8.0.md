# ggml-xdna v0.8.0

The Linux x86-64 bundle runs `llama.cpp` with XDNA 2 prefill and RADV Vulkan decode over a single shared weight allocation. It uses the in-tree `amdxdna` driver and needs no AMD XRT.

## What ships

- **Automatic catalog selection at model load:** `wp08-m256-runtime` for eligible `Q4_K` and `Q4_0` weights; standalone `bfp16-4x8` for dominant `Q8_0`. Both verified catalogs ship in the bundle.
- **Automatic MoE bypass:** MoE models default to Vulkan. Dense attention offload for MoE remains an explicit experiment.
- **Bundled tools:** `llama-cli`, `llama-server`, `llama-bench`, and `xdna-ctl`. Use `xdna-ctl status` and `doctor` to check both catalog manifests and see auto-PDI readiness.

## Benchmarks

Same-build Vulkan comparisons on the Radeon 860M validation host:

| Model and evidence | Long prefill | Decode and residency |
| --- | --- | --- |
| Qwen3-14B `Q8_0` ([WP-17](../test-results/report-wp17.md)) | `pp2048` rose from **141.936** to **164.529 tok/s** (+15.92%); PPT fell from **0.1973** to **0.1684 J/token** (14.65% less). | Retained **92.11%** of stock `tg128`; **13.797 GiB** peak PRIME plus reserves. |
| Qwen2.5-32B-Instruct `Q4_K_M` ([WP-10](../test-results/report-wp10.md), [WP-13 matrix](../test-results/report-wp13.md)) | Banked `pp2048` throughput improved **11.63%** and used **16.54% less** PPT J/token. | `tg128` throughput decreased **7.80%**; peak PRIME plus reserves was **15.540 GiB**. |

Short prompts and steady decode can favor stock Vulkan. For example, Qwen3-14B `Q8_0` `pp512` was **17.94% slower** in [WP-17](../test-results/report-wp17.md). `Q6_K` and `Q5_K` stay in their original format on Vulkan by default. `Q2_K` stayed within the PRIME budget but did not improve `pp2048` throughput or energy on either tested model.

Build the optional catalogs with `just build-kernels --weight-mode q2` or `just build-kernels --unified-weights`. `GGML_XDNA_Q2=1` allows auto-selection of an installed `q2-4x8` for dominant `Q2_K`. To try mixed BFP16 placement, select `unified-4x8` by explicit path and set `GGML_XDNA_BFP16_QUANTS=q8_0,q6_k,q5_k,q4_1`. Set that variable to `none` to disable automatic BFP16 placement.

## Install and verify

Download `ggml-xdna-v0.8.0-linux-x86_64.tar.gz` and `SHA256SUMS` from the same [release](https://github.com/jeff-roche/ggml-xdna/releases/tag/v0.8.0):

```sh
sha256sum -c SHA256SUMS
tar -xzf ggml-xdna-v0.8.0-linux-x86_64.tar.gz
cd ggml-xdna-v0.8.0-linux-x86_64
sudo env PREFIX=/usr/local ./install.sh
/usr/local/bin/xdna-ctl doctor
```

The installer verifies the archive payload and both catalog manifests. Uninstall an earlier bundle before installing this one. For a user-only install, run `PREFIX="$HOME/.local" ./install.sh`. The bundle requires glibc 2.39 or newer, Vulkan with Mesa RADV, and an accessible `/dev/accel/accel0`.
