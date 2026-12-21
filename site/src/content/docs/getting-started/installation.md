---
title: Installation
description: Install the Linux release and check the XDNA 2 device.
---

Use an AMD Ryzen AI system with a 4×8 XDNA 2 array, a Linux kernel with the in-tree `amdxdna` driver, and Mesa RADV for the Radeon iGPU. The Linux x86-64 bundle targets glibc 2.39 or newer (Ubuntu 24.04+, Fedora 44/45+, current Arch and Debian 13+). Install your distribution's Vulkan loader and Mesa RADV packages. AMD XRT and `xrt-smi` are not required.

Download the Linux archive and `SHA256SUMS` from the same tag on [Releases](https://github.com/jeff-roche/ggml-xdna/releases). From the download directory:

```sh
sha256sum -c SHA256SUMS
tar -xf ggml-xdna-v0.7.0-linux-x86_64.tar.gz
./ggml-xdna-v0.7.0-linux-x86_64/install.sh
~/.local/bin/xdna-ctl doctor
```

Use the archive name for your tag. The installer checks the internal payload before copying into `~/.local`. Set `PREFIX` to install elsewhere. The release tools find the included `share/ggml-xdna/kernels/xdna2-m256-4x8-bfp16` relative to their executable.

If `doctor` reports permission errors, check `ls -l /dev/accel/accel0` and `id`. On systems using a group-owned acceleration node, your session needs membership in the device's group, typically `render`. If your administrator adds you to that group, sign out and back in. [Troubleshooting](../../reference/troubleshooting/) covers device and driver checks.

To remove the default installation, run `~/.local/share/ggml-xdna/uninstall.sh`. It only removes files from its installation manifest and stops if it finds local modifications.
