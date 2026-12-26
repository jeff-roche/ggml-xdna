# ggml-xdna v0.9.1

`ggml-xdna v0.9.1` is a pre-launch polish release built on the `v0.9.0` inference engine and kernel catalogs. It delivers turnkey `xdna-ctl` CLI workflows, atomic full-bundle upgrades, hardened hardware/driver diagnostics, dual licensing (`MIT OR Apache-2.0`), packaging recipes, and refreshed documentation.

## Highlights

- **`xdna-ctl` CLI ergonomics (PR #27, closes #16):** Added top-level `xdna-ctl run` and `xdna-ctl serve` aliases (`--jinja` enabled by default on `serve`), `-hf <repo>[:quant]` Hugging Face downloads across `run`, `serve`, and `bench`, and Bash, Zsh, and Fish shell completions (`xdna-ctl completions <bash|zsh|fish>`).
- **Atomic full-bundle updater & installer (PR #25, closes #15):** `xdna-ctl update` now atomically upgrades the full receipt-managed installation (`bin/`, `lib/`, `share/ggml-xdna/kernels/`, `uninstall.sh`, and `installed-files.sha256`), removes obsolete files from older releases, and rolls back automatically on failure. Added `install.sh --upgrade` and manifest-driven `uninstall.sh`, plus `smoke-install` CI verification.
- **Hardware/driver diagnostics & env parsing (PR #21, closes #14):** Hardened `xdna-ctl doctor` and `status` with AIE2P `4×8` geometry and firmware reporting, explicit rejection of unsupported non-XDNA 2 (`cols < 8`, e.g., Ryzen 7040/8040) NPUs, actionable `/dev/accel/accel0` `render` group remediation hints, `tdr_timeout_ms` and `RLIMIT_MEMLOCK` warnings, and integrated Mesa RADV `VulkanN` device index detection. Fixed `GGML_XDNA_TRACE=0` / `GGML_XDNA_PROFILE_PREFILL=0` boolean env parsing and added startup prefill threshold logging (`M >= 64` dense / `M >= 128` MoE).
- **Documentation, hardware matrix, & landing page (PRs #22, #26, #28, closes #17, #18, #19):** Added the [Supported Hardware & Linux Requirements](https://jeff-roche.github.io/ggml-xdna/getting-started/hardware-and-requirements/) matrix (Krackan Point, Strix Point, Strix Halo), the Architecture & Engineering Log, Starlight layout/sidebar fixes, updated `v0.9.0` model benchmark pages (`qwen3-14b.md`, `ornith-1.5-9b.md`), SVG benchmark and `dma-buf` diagrams, and an OpenGraph social card.
- **Licensing, packaging, & community templates (PR #24, closes #20):** Adopted dual `MIT OR Apache-2.0` licensing (`LICENSE-MIT` and `LICENSE-APACHE` are now bundled in release tarballs), added Arch/CachyOS (`packaging/aur/PKGBUILD`) and NixOS (`flake.nix`) packaging recipes, `CONTRIBUTING.md`, GitHub issue/discussion templates, and the community benchmark thread ([Discussion #23](https://github.com/jeff-roche/ggml-xdna/discussions/23)).

## Engine & Benchmarks

`v0.9.1` ships the exact same inference engine and seven SHA-256-verified `v4-m512` kernel catalogs as `v0.9.0`:
- **Dual-`4×4` split-broadcast (`n_align = 256`, 8-channel activation DMA, auto-preferred):** `q4v3-dual4x4-v4-m512`, `q4-dual4x4-v4-m512`, `bfp16-dual4x4-v4-m512`, `mxfp4-dual4x4-v4-m512`.
- **`4×8` single-broadcast (`n_align = 512`):** `q4v3-4x8-v4-m512`, `q4-4x8-v4-m512`, `bfp16-4x8-v4-m512`.

See [RELEASE-NOTES-v0.9.0.md](RELEASE-NOTES-v0.9.0.md) and the [dense crossover matrix](https://jeff-roche.github.io/ggml-xdna/benchmarks/dense-matrix/) for the full benchmark tables.

## Install or upgrade

Download `ggml-xdna-v0.9.1-linux-x86_64.tar.gz` and `SHA256SUMS` from the same [release](https://github.com/jeff-roche/ggml-xdna/releases/tag/v0.9.1):

```sh
sha256sum -c SHA256SUMS
tar -xzf ggml-xdna-v0.9.1-linux-x86_64.tar.gz
cd ggml-xdna-v0.9.1-linux-x86_64

# Fresh system-wide install
sudo env PREFIX=/usr/local ./install.sh

# Or upgrade an existing v0.9.0 installation in place
sudo env PREFIX=/usr/local ./install.sh --upgrade

/usr/local/bin/xdna-ctl doctor
```

For a user-only install, run `PREFIX="$HOME/.local" ./install.sh` (or add `--upgrade`). Once `v0.9.1` is installed, future releases can be upgraded atomically in place with `sudo -- /usr/local/bin/xdna-ctl update` (or `xdna-ctl update` for user-only installs). Requires `glibc 2.39+`, Vulkan with Mesa RADV, and an accessible `/dev/accel/accel0` on a Linux `6.14+` (`6.17+` recommended) Ryzen AI XDNA 2 system; AMD XRT is not required.
