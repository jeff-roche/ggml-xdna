---
title: Troubleshooting
description: Diagnose device access, native dispatch, and Vulkan fallback.
---

Run `xdna-ctl doctor` first. It checks `/dev/accel/accel0` access, AIE2P `4×8` topology, firmware version, `amdxdna` driver binding, integrated Mesa RADV `VulkanN` index, `tdr_timeout_ms`, `memlock` limits, and all seven kernel catalogs. For `/dev/accel/accel0` `EACCES` or `EPERM`, add your user to the `render` group (`sudo usermod -aG render "$USER"`), sign out and back in, and verify kernel messages after a driver failure:

```sh
dmesg | grep amdxdna
journalctl -k --no-pager | grep amdxdna
```

### Common hardware and kernel errors

- **Non-XDNA 2 NPU rejected (Ryzen 7040/8040 XDNA 1):** Phoenix and Hawk Point APUs expose `/dev/accel/accel0` via `amdxdna` but have a narrower first-generation array (`cols < 8`). `ggml-xdna` requires an 8-column `4×8` XDNA 2 NPU (Krackan Point, Strix Point, or Strix Halo). See [Supported Hardware & Linux Requirements](../../getting-started/hardware-and-requirements/).
- **Timeouts on long prefills (`tdr_timeout_ms`):** The default `amdxdna` `tdr_timeout_ms=2000` can trigger `ERT_CMD_STATE_TIMEOUT` on large contexts. Persist `options amdxdna tdr_timeout_ms=150000` in `/etc/modprobe.d/amdxdna-tdr.conf` and reload `amdxdna` (`sudo modprobe -r amdxdna && sudo modprobe amdxdna`).
- **Low `memlock` limit (`ulimit -l`):** Add `@render soft memlock unlimited` and `@render hard memlock unlimited` to `/etc/security/limits.d/99-xdna.conf`, then log out and back in so DMA buffers can be pinned cleanly.
- **Multi-GPU Vulkan device selection:** On hybrid dGPU + iGPU systems, `xdna-ctl doctor` reports the exact integrated Mesa RADV `VulkanN` index and passes it automatically in `xdna-ctl run`, `serve`, and `bench`.

Ensure a RADV device appears in `doctor` (and select its `VulkanN` index with `-dev` when calling `llama-*` directly). Check the seven separate SHA-256 status lines (`{q4v3,q4,bfp16,mxfp4}-dual4x4-v4-m512` and `{q4v3,q4,bfp16}-4x8-v4-m512`); reinstall from a verified archive if a bundled catalog is missing or corrupted. A CPU-only machine can exercise installer and ELF loading but cannot verify native prefill.

Native execution uses a sliding PRIME window capped at 18 GiB, including reserves. This is a mapping limit; it does not make the model's physical weights and KV cache fit in a smaller system. Run `xdna-ctl bench <model> --trace` (or set `GGML_XDNA_TRACE=1`) to inspect selected catalog, NPU dispatch counts, warnings/fallbacks, and PRIME high-water usage. The deferred GPU watchdog logs a warning and hands recoverable invalid outputs to Vulkan. A short batch (`M < 64` dense or `M < 128` MoE), MoE auto-bypass (below `1.2B` eligible 2D dense elements), a small model below `GGML_XDNA_MIN_MODEL_ELEMS` (1.0B eligible elements with `v4-m512` + GPU pack), or an ineligible weight (`K < 1024`, odd-`256` width without a `Dual-4×4` catalog, or routed `*_exps*`) is ordinary Vulkan routing.

If a dominant Q8_0 model stays on Vulkan, check that `GGML_XDNA_BFP16_QUANTS` was not set to `none`. If a `Q4_0` or `MXFP4` model stays on Vulkan, confirm `q4-dual4x4-v4-m512` / `mxfp4-dual4x4-v4-m512` are present in `xdna-ctl doctor`. `Q2_K` needs `GGML_XDNA_Q2=1` and a `q2-4x8` catalog. `Q6_K`, `Q5_K`, and `Q4_1` BFP16 placement require an explicit `unified-4x8` catalog and a matching `GGML_XDNA_BFP16_QUANTS` list.

For a source build, follow [Build from source](https://github.com/jeff-roche/ggml-xdna#build-from-source). Reproduce the verified release or optional `MXFP4` / `Dual-4×4` catalogs with `bash scripts/build-v4-catalogs.sh <out_dir> [catalog...]`, or build experimental catalogs with `just build-kernels --weight-mode q2` or `just build-kernels --unified-weights`. See [configuration](../configuration/) and the [host setup notes](https://github.com/jeff-roche/ggml-xdna/blob/main/SETUP.md) for toolchains and drivers.
