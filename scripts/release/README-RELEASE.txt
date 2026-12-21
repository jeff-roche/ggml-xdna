ggml-xdna for Linux x86_64

Install from this directory: ./install.sh
Set PREFIX to an absolute path to install somewhere other than ~/.local.
Check the installation: ~/.local/bin/xdna-ctl doctor
Run: ~/.local/bin/llama-cli -dev Vulkan0 -ngl 99 -b 512 -ub 512 --ctx-checkpoints 0 -m model.gguf

The bundled tools use the verified xdna2-m256-4x8-bfp16 catalog by default. An explicit
GGML_XDNA_KERNEL_DIR overrides discovery; an empty value disables NPU dispatch.
The host must provide glibc 2.39 or newer, the Vulkan loader, Mesa RADV,
libstdc++, libgomp, OpenSSL 3 and zlib.
Inference uses the in-tree amdxdna driver and does not require AMD XRT.

Uninstall: ~/.local/share/ggml-xdna/uninstall.sh
Documentation: https://jeff-roche.github.io/ggml-xdna/
