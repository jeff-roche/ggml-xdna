---
title: Power modes
description: Inspect and optionally change host and NPU power settings.
---

`xdna-ctl status` reads the current NPU mode and clock metadata. The host `tuned` profile and NPU power setting are separate controls. Inference itself runs as your normal user.

## Running the power command with sudo

With a [system-wide installation](../../getting-started/installation/#system-wide-install), the same `xdna-ctl` is available to your user and to `sudo`:

```sh
sudo -- /usr/local/bin/xdna-ctl set-power-mode turbo
```

If you installed under `~/.local` or another custom prefix, pass the exact path because `sudo` may not search that directory. For example: `sudo -- "$HOME/.local/bin/xdna-ctl" set-power-mode turbo`.

## Benchmark profiles

On hosts where `tuned` is installed, you can explicitly select the performance profiles before a benchmark:

```sh
sudo tuned-adm profile throughput-performance
sudo -- /usr/local/bin/xdna-ctl set-power-mode turbo
/usr/local/bin/xdna-ctl status
```

The kernel marks `DRM_IOCTL_AMDXDNA_SET_STATE` as `DRM_ROOT_ONLY`; changing mode requires root even when inference has access to the accelerator. Restore your prior settings after testing. For example, if you began with the balanced host profile and the default NPU mode:

```sh
sudo tuned-adm profile balanced
sudo -- /usr/local/bin/xdna-ctl set-power-mode default
```
