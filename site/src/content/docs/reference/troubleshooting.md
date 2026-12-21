---
title: Troubleshooting
description: Diagnose device access, native dispatch, and Vulkan fallback.
---

Run `xdna-ctl doctor` first. For `/dev/accel/accel0` `EACCES` or `EPERM`, check ownership, the access mode, and your active groups. Verify kernel messages after a driver failure:

```sh
dmesg | grep amdxdna
journalctl -k --no-pager | grep amdxdna
```

Ensure a RADV device appears in `doctor` and select it with `-dev Vulkan0` when it is the first Vulkan device. A CPU-only machine can exercise installer and ELF loading but cannot verify native prefill.

Native execution uses a sliding PRIME window capped at 18 GiB, including reserves. This is a mapping limit; it does not make the model's physical weights and KV cache fit in a smaller system. `GGML_XDNA_TRACE=1` shows PRIME high-water usage. The watchdog logs a warning and hands recoverable invalid outputs to Vulkan. A short batch, MoE bypass, or an ineligible weight is ordinary Vulkan routing; check prefill trace messages when investigating missing native work.

To build from source, clone [ggml-xdna](https://github.com/jeff-roche/ggml-xdna) recursively and run `just build-rust`, `just build-llama`, and `just install-plugin`. For a source build set `GGML_XDNA_KERNEL_DIR=auto`, and use the verified kernel catalog or build with `just build-kernels`. See the [host setup notes](https://github.com/jeff-roche/ggml-xdna/blob/main/SETUP.md) for toolchains and drivers.
