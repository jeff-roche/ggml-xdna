---
title: Installation
description: Install the Linux release and check the XDNA 2 device.
---

Use an AMD Ryzen AI system with a `4×8` XDNA 2 array, a Linux kernel with the in-tree `amdxdna` driver, and Mesa RADV for the Radeon iGPU. The Linux x86-64 bundle targets `glibc 2.39` or newer. See [Supported Hardware & Linux Requirements](../hardware-and-requirements/) for the full Krackan Point, Strix Point, Strix Halo, distro, `tdr_timeout_ms`, and `memlock` matrix. AMD XRT and `xrt-smi` are not required.

## System-wide install

Download the [v0.9.0 Linux archive](https://github.com/jeff-roche/ggml-xdna/releases/download/v0.9.0/ggml-xdna-v0.9.0-linux-x86_64.tar.gz) and its [`SHA256SUMS`](https://github.com/jeff-roche/ggml-xdna/releases/download/v0.9.0/SHA256SUMS). From the download directory:

```sh
sha256sum -c SHA256SUMS
tar -xf ggml-xdna-v0.9.0-linux-x86_64.tar.gz
sudo env PREFIX=/usr/local ./ggml-xdna-v0.9.0-linux-x86_64/install.sh
/usr/local/bin/xdna-ctl doctor
```

The installer verifies the internal payload and all seven bundled catalog manifests. `xdna-ctl doctor` should report the four `Dual-4×4` catalogs (`q4v3-dual4x4-v4-m512`, `q4-dual4x4-v4-m512`, `bfp16-dual4x4-v4-m512`, `mxfp4-dual4x4-v4-m512`) and three `4×8` catalogs (`q4v3-4x8-v4-m512`, `q4-4x8-v4-m512`, `bfp16-4x8-v4-m512`) as SHA-256 verified, followed by `Auto-PDI readiness: ready for Q4_K, Q4_0, Q8_0, and MXFP4`. The executables find all seven under `share/ggml-xdna/kernels/` relative to their installation prefix.

If you are switching from a user-only install, run its `"$HOME/.local/share/ggml-xdna/uninstall.sh"` first so an older copy does not take precedence on your `PATH`.

Changing NPU power mode is optional and requires `sudo`: `sudo -- /usr/local/bin/xdna-ctl set-power-mode turbo`. See [Power modes](../../guides/power-modes/) for details. Inference and `doctor` still run as your normal user.

If `doctor` reports permission errors, check `ls -l /dev/accel/accel0` and `id`. On systems using a group-owned acceleration node, your session needs membership in the device's group, typically `render`. If your administrator adds you to that group, sign out and back in. [Troubleshooting](../../reference/troubleshooting/) covers device and driver checks.

To remove the system installation, run `sudo -- /usr/local/share/ggml-xdna/uninstall.sh`. It only removes files from its installation manifest and stops if it finds local modifications.

## User-only install

To install without `sudo`, run this from the verified, extracted release directory:

```sh
PREFIX="$HOME/.local" ./install.sh
"$HOME/.local/bin/xdna-ctl" doctor
```

For privileged power-mode commands with a user-only install, pass `"$HOME/.local/bin/xdna-ctl"` as the full executable path. Remove this installation with `"$HOME/.local/share/ggml-xdna/uninstall.sh"`.

## Update the installed bundle

Check for a newer stable release as your normal user. To atomically upgrade the entire receipt-managed installation (`bin/`, `lib/`, `share/ggml-xdna/kernels/`, `uninstall.sh`, and `installed-files.sha256`), run:

```sh
/usr/local/bin/xdna-ctl update --check
sudo -- /usr/local/bin/xdna-ctl update
```

For a user-only install, run `"$HOME/.local/bin/xdna-ctl" update` without `sudo`. The updater needs `curl`, `tar`, and `sha256sum`. It verifies the release archive and all catalog manifests against SHA-256 checksums, removes obsolete files from earlier releases, aborts safely if any installed file was locally modified, and rolls back automatically on failure.

If you download a release tarball manually, you can upgrade an existing prefix in one step with `--upgrade`:

```sh
sudo env PREFIX=/usr/local ./ggml-xdna-v0.9.0-linux-x86_64/install.sh --upgrade
```
