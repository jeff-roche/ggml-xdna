---
title: Troubleshooting
description: Diagnose device access, native dispatch, and Vulkan fallback.
---

Run `xdna-ctl doctor` first. For `/dev/accel/accel0` `EACCES` or `EPERM`, check ownership, the access mode, and your active groups. Verify kernel messages after a driver failure:

```sh
dmesg | grep amdxdna
journalctl -k --no-pager | grep amdxdna
```

Ensure a RADV device appears in `doctor` and select it with `-dev Vulkan0` when it is the first Vulkan device. Check the separate SHA-256 status lines for `wp08-m256-runtime` and `bfp16-4x8`; reinstall from a verified archive if a bundled catalog is missing or corrupted. A CPU-only machine can exercise installer and ELF loading but cannot verify native prefill.

Native execution uses a sliding PRIME window capped at 18 GiB, including reserves. This is a mapping limit; it does not make the model's physical weights and KV cache fit in a smaller system. `GGML_XDNA_TRACE=1` shows PRIME high-water usage. The watchdog logs a warning and hands recoverable invalid outputs to Vulkan. A short batch, MoE bypass, or an ineligible weight is ordinary Vulkan routing; check prefill trace messages when investigating missing native work.

If a dominant Q8_0 model stays on Vulkan, check that `GGML_XDNA_BFP16_QUANTS` was not set to `none`. `Q2_K` needs `GGML_XDNA_Q2=1` and a `q2-4x8` catalog. `Q6_K`, `Q5_K`, and `Q4_1` BFP16 placement require an explicit `unified-4x8` catalog and a matching `GGML_XDNA_BFP16_QUANTS` list.

For a source build, follow [Build from source](https://github.com/jeff-roche/ggml-xdna#build-from-source). Use the verified catalogs or build with `just build-kernels --weight-mode bfp16`, `just build-kernels --weight-mode q2`, or `just build-kernels --unified-weights`. See [configuration](../configuration/) and the [host setup notes](https://github.com/jeff-roche/ggml-xdna/blob/main/SETUP.md) for toolchains and drivers.
