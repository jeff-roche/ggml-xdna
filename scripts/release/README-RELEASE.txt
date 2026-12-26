ggml-xdna @VERSION@ for Linux x86_64

Install to /usr/local from this verified, extracted release: sudo -- ./install.sh
Upgrade an existing prefix in place: sudo env PREFIX=/usr/local ./install.sh --upgrade
For a user-only install, run PREFIX="$HOME/.local" ./install.sh instead.
Check the system installation: /usr/local/bin/xdna-ctl doctor
Run, serve (--jinja default), or benchmark local GGUFs or Hugging Face repos:
    xdna-ctl run model.gguf
    xdna-ctl serve -hf <repo>[:quant]
    xdna-ctl bench model.gguf --compare --energy --trace
To enable shell completions (bash, zsh, or fish):
    xdna-ctl completions <bash|zsh|fish>

Check for a newer stable release: xdna-ctl update --check
Atomically upgrade the full bundle (binaries, libraries, kernels, receipt):
    sudo -- /usr/local/bin/xdna-ctl update
For a user-only install, run xdna-ctl update without sudo.

The loader auto-selects bundled Dual-4x4 v4-m512 catalogs (n_align = 256,
8-channel activation DMA) for Q4_K (q4v3-dual4x4-v4-m512), Q4_0
(q4-dual4x4-v4-m512), dominant Q8_0 (bfp16-dual4x4-v4-m512), and MXFP4
(mxfp4-dual4x4-v4-m512), with 4x8 v4-m512 catalogs also bundled. MoE models
with >= 1.2B eligible 2D dense elements auto-route 2D projections to XDNA 2
while smaller pure-routed MoEs auto-bypass to Vulkan. xdna-ctl doctor verifies
all seven bundled catalogs. No environment settings are needed.
An explicit GGML_XDNA_KERNEL_DIR selects another catalog; an empty value disables
NPU dispatch. Optional Q2 and unified catalogs are built separately from source.
The host must provide glibc 2.39 or newer, the Vulkan loader, Mesa RADV,
libstdc++, libgomp, OpenSSL 3 and zlib.
Inference uses the in-tree amdxdna driver and does not require AMD XRT.

Changing the NPU power mode is optional:
    sudo -- /usr/local/bin/xdna-ctl set-power-mode turbo
With a user-only install, substitute "$HOME/.local/bin/xdna-ctl" for the path above.

Uninstall: sudo -- /usr/local/share/ggml-xdna/uninstall.sh
Documentation: https://jeff-roche.github.io/ggml-xdna/
