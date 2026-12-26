ggml-xdna @VERSION@ for Linux x86_64

Install to /usr/local from this verified, extracted release: sudo -- ./install.sh
For a user-only install, run PREFIX="$HOME/.local" ./install.sh instead.
Check the system installation: /usr/local/bin/xdna-ctl doctor
Run: /usr/local/bin/llama-cli -dev Vulkan0 -ngl 99 -b 512 -ub 512 --ctx-checkpoints 0 -m model.gguf

List, benchmark, and launch local GGUF files with xdna-ctl model --help or xdna-ctl bench --help:
    xdna-ctl bench model.gguf --compare --energy --trace
To enable Bash completion, add this to ~/.bashrc:
    source <(xdna-ctl completions bash)

Check for a newer stable CLI: xdna-ctl update --check
Update just xdna-ctl system-wide: sudo -- /usr/local/bin/xdna-ctl update
For a user-only install, run xdna-ctl update without sudo.
Install a new release archive to upgrade llama.cpp, libraries, or kernels.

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
