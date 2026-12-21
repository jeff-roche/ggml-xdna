ggml-xdna for Linux x86_64

Install to /usr/local from this verified, extracted release: sudo -- ./install.sh
For a user-only install, run PREFIX="$HOME/.local" ./install.sh instead.
Check the system installation: /usr/local/bin/xdna-ctl doctor
Run: /usr/local/bin/llama-cli -dev Vulkan0 -ngl 99 -b 512 -ub 512 --ctx-checkpoints 0 -m model.gguf

List and launch local GGUF files with xdna-ctl model --help.
To enable Bash completion, add this to ~/.bashrc:
    source <(xdna-ctl completions bash)

Check for a newer stable CLI: xdna-ctl update --check
Update just xdna-ctl system-wide: sudo -- /usr/local/bin/xdna-ctl update
For a user-only install, run xdna-ctl update without sudo.
Install a new release archive to upgrade llama.cpp, libraries, or kernels.

The bundled tools use the verified xdna2-m256-4x8-bfp16 catalog by default. An explicit
GGML_XDNA_KERNEL_DIR overrides discovery; an empty value disables NPU dispatch.
The host must provide glibc 2.39 or newer, the Vulkan loader, Mesa RADV,
libstdc++, libgomp, OpenSSL 3 and zlib.
Inference uses the in-tree amdxdna driver and does not require AMD XRT.

Changing the NPU power mode is optional:
    sudo -- /usr/local/bin/xdna-ctl set-power-mode turbo
With a user-only install, substitute "$HOME/.local/bin/xdna-ctl" for the path above.

Uninstall: sudo -- /usr/local/share/ggml-xdna/uninstall.sh
Documentation: https://jeff-roche.github.io/ggml-xdna/
