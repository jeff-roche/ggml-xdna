---
title: Supported Hardware & Linux Requirements
description: AMD Ryzen AI XDNA 2 APU families (Krackan Point, Strix Point, Strix Halo), unsupported hardware, Linux kernel, driver, Mesa RADV, and distro requirements.
---

`ggml-xdna` targets AMD Ryzen AI Linux systems equipped with an **XDNA 2 (`4×8` AIE2P)** NPU and a **Radeon RDNA 3.5** integrated GPU sharing unified LPDDR5X memory.

## Supported XDNA 2 APU families

| Family | Example SKUs | iGPU (CUs) | Example Systems | Validation Status |
| --- | --- | --- | --- | --- |
| **Krackan Point** | Ryzen AI 7 350 / PRO 350, Ryzen AI 5 340 | Radeon 860M / 840M (`8 CU`) | Business laptops & compact mini-PCs | **Primary validated baseline** (all published `v0.9.0` benchmarks) |
| **Strix Point** | Ryzen AI 9 HX 370 / HX 375 / 365 | Radeon 890M / 880M (`12–16 CU`) | Framework Laptop 13 Ryzen AI 300, ThinkPad T14s Gen 6 AMD, ASUS Zenbook S 16 | Expected compatible (`4×8` XDNA 2); **seeking community benchmarks** |
| **Strix Halo** | Ryzen AI Max+ 395, Max 390, Max 385 | Radeon 8060S / 8050S (`32–40 CU`) | Framework Desktop, HP ZBook Ultra G1a, ASUS ROG Flow Z13, GMKtec EVO-X2 | Expected compatible (`4×8` XDNA 2); **seeking community benchmarks** |

### Multi-SKU crossover expectations (`8` vs. `16` vs. `40` CU iGPUs)

All three APU families share the same **4×8 XDNA 2 (AIE2P, ~50 TOPS INT8)** NPU array, while their integrated GPU compute scales from **8 CUs → 16 CUs → 40 CUs**:

- On the validated **8-CU Krackan Point** baseline (`Ryzen AI 7 PRO 350`), NPU prefill delivers **+41% to +105%** faster prompt processing and **up to -52.3%** lower PPT `J/token` across 9B–32B dense `Q4_K_M`, `Q8_0`, and `MXFP4` models.
- On **12–16 CU Strix Point** and **32–40 CU Strix Halo** systems, the faster iGPU raises the stock Vulkan prefill baseline and **shifts the prefill crossover point** (especially for smaller models). PPT energy savings per token and behavior on large dense models / high-batch contexts remain important to measure on real hardware.

Help map the crossover across SKUs by running:

```sh
xdna-ctl doctor
xdna-ctl bench <model.gguf> --compare --energy --trace --markdown
```

and posting your report in [GitHub Discussions](https://github.com/jeff-roche/ggml-xdna/discussions/23) along with your APU SKU, system model, RAM size/speed, distro, kernel (`uname -r`), and Mesa RADV version.

## Unsupported hardware

| Hardware | Reason |
| --- | --- |
| **Ryzen 7040 / 8040** (Phoenix / Hawk Point **XDNA 1**) | Uses a narrower first-generation AIE2 array (`< 8` columns). `xdna-ctl doctor` and `xdna-ctl status` reject non-XDNA 2 arrays with an explicit error. |
| **Discrete GPUs** (Radeon RX, NVIDIA, Intel Arc) | Separate VRAM without unified LPDDR5X zero-copy `AMDXDNA_BO_SHARE` memory shared with an XDNA 2 NPU. |
| **Non-x86-64 Linux / Windows / macOS** | Prebuilt release bundles target Linux x86-64 using the mainline `amdxdna` accel driver and Mesa RADV. |

## Linux kernel, driver, and distro requirements

- **Kernel:** **Linux `6.14+`** minimum; **`6.17+` recommended** for the latest mainline `amdxdna` PRIME `dma-buf` and ioctl support.
- **Firmware:** Up-to-date `linux-firmware` package containing the AMD XDNA 2 NPU firmware.
- **Vulkan & GPU driver:** Vulkan loader (`vulkan-icd-loader` / `libvulkan1`) and **Mesa RADV** (`vulkan-radeon` / `mesa-vulkan-drivers`). **AMD XRT and `xrt-smi` are not required.**
- **C library:** **`glibc >= 2.39`** for the prebuilt Linux x86-64 release archive.

### Distribution matrix

| Distribution | Notes |
| --- | --- |
| **Ubuntu 24.04+ (HWE)** | `glibc 2.39+`; enable HWE kernel for Linux `6.14+` / `6.17+` and update `linux-firmware`. |
| **Fedora 41+** | Mainline `amdxdna` kernel + current Mesa RADV; install `vulkan-loader` and `mesa-vulkan-drivers`. |
| **Arch Linux / CachyOS** | Rolling `6.14+`/`6.17+` kernel and latest Mesa; AUR recipe available in [`packaging/aur/PKGBUILD`](https://github.com/jeff-roche/ggml-xdna/blob/main/packaging/aur/PKGBUILD). |
| **Debian 13+ (Trixie)** | `glibc >= 2.39`; use backports kernel if older than `6.14`. |
| **NixOS** | Use the repository [`flake.nix`](https://github.com/jeff-roche/ggml-xdna/blob/main/flake.nix) and configure `render` group, `tdr_timeout_ms`, and `memlock` declaratively (see [`packaging/README.md`](https://github.com/jeff-roche/ggml-xdna/blob/main/packaging/README.md)). |

## Required permissions and kernel tuning

`xdna-ctl doctor` checks all three settings below and prints remediation hints if any are missing or below recommended values.

### 1. `/dev/accel/accel0` access (`render` group)

```sh
ls -l /dev/accel/accel0 /dev/dri/renderD128
sudo usermod -aG render,video "$USER"
```

Sign out and back in, then verify with `id`.

### 2. Raise `amdxdna` `tdr_timeout_ms` (critical for long prefills)

The default `tdr_timeout_ms=2000` (~4 s) can abort long prompt-processing chunks with `ERT_CMD_STATE_TIMEOUT`. Raise it to `150000` ms (150 s):

```sh
echo "options amdxdna tdr_timeout_ms=150000" | sudo tee /etc/modprobe.d/amdxdna-tdr.conf
sudo modprobe -r amdxdna && sudo modprobe amdxdna
cat /sys/module/amdxdna/parameters/tdr_timeout_ms
```

### 3. Raise `memlock` limit (`ulimit -l`)

Allow unlimited locked memory for DMA buffer pinning by creating `/etc/security/limits.d/99-xdna.conf`:

```text
@render soft memlock unlimited
@render hard memlock unlimited
```

Log out and back in, then confirm `ulimit -l` prints `unlimited`.

See [Installation](../installation/) to install the release bundle and [Troubleshooting](../../reference/troubleshooting/) if `xdna-ctl doctor` reports any failures or warnings.
