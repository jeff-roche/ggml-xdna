# Developer & Hardware Setup (`ggml-xdna`)

Configure these Linux kernel, driver, permission, and toolchain prerequisites on your AMD Ryzen AI (XDNA 2 — Krackan Point, Strix Point, or Strix Halo) machine before building from source or running hardware verification.

For contributor workflow, architecture invariants, and CI checks, see [CONTRIBUTING.md](CONTRIBUTING.md).

## 1. Clone the Repository

```bash
git clone --recursive https://github.com/jeff-roche/ggml-xdna.git
cd ggml-xdna
```

---

## 2. Linux Kernel, `amdxdna` Driver & Permissions

1. **Kernel:** Verify Linux 6.14+ (6.17+ recommended for latest `amdxdna` PRIME/ioctl support):
   ```bash
   uname -r
   ls -l /dev/accel/accel0 /dev/dri/renderD128
   ```
   If `/dev/accel/accel0` is missing or ioctls return `EOPNOTSUPP`, install the latest staging `amdxdna` driver + firmware from `https://github.com/amd/xdna-driver`.

2. **Raise `amdxdna` TDR Timeout (Critical for Long Context Prefill):**
   The default `tdr_timeout_ms=2000` (~4s) aborts long prefill chunks with `ERT_CMD_STATE_TIMEOUT`. Increase it to 150s:
   ```bash
   echo "options amdxdna tdr_timeout_ms=150000" | sudo tee /etc/modprobe.d/amdxdna-tdr.conf
   sudo modprobe -r amdxdna && sudo modprobe amdxdna
   ```

3. **Device Group & `memlock` Limits:**
   ```bash
   sudo usermod -aG render,video "$USER"
   ```
   Allow unlimited locked memory for DMA buffer pinning by adding to `/etc/security/limits.d/99-xdna.conf`:
   ```text
   @render soft memlock unlimited
   @render hard memlock unlimited
   ```
   Log out and back in, then verify `ulimit -l` prints `unlimited`.

---

## 3. Toolchains & Build Dependencies

1. **Rust Toolchain + `cbindgen`:**
   ```bash
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
   rustup toolchain install stable
   cargo install cbindgen
   ```

2. **C/C++, CMake & Vulkan Build Tools:**
   * **Fedora:**
     ```bash
     sudo dnf install cmake ninja-build gcc-c++ clang lld vulkan-loader-devel \
       vulkan-headers glslc spirv-tools libdrm-devel kernel-headers
     ```
   * **Ubuntu (24.04+):**
     ```bash
     sudo apt install cmake ninja-build build-essential clang lld libvulkan-dev \
       vulkan-headers glslc spirv-tools libdrm-dev linux-libc-dev
     ```
   * **Arch / CachyOS:**
     ```bash
     sudo pacman -S cmake ninja clang lld vulkan-icd-loader vulkan-headers \
       shaderc spirv-tools libdrm
     ```

3. **Containerized IRON / MLIR-AIE Toolchain (for Kernel Compilation):**
   Install `just` and `podman` (or Docker), then build the isolated kernel compiler image once:
   ```bash
   # Fedora
   sudo dnf install just podman
   # Ubuntu
   sudo apt install just podman

   just build-kernels-image
   ```
   Everyday Rust and `llama.cpp` builds (`just build-rust`, `just build-llama`) do not require this image. `just build-kernels` writes `catalog.json`, `.xclbin`, `.pdi`, and instruction binaries to `~/.cache/ggml-xdna/kernels/`.

---

## 4. Verify Baseline Build

Build from the verified Vulkan patch series and confirm dynamic backend loading (`GGML_BACKEND_DL`) sees your AMD Radeon iGPU:

```bash
bash scripts/build-release.sh
install -m 755 target/release/libggml_xdna.so build/release-llama/bin/libggml-xdna.so
./build/release-llama/bin/llama-cli --list-devices
```

You should see your AMD Radeon iGPU listed under Vulkan. Run `target/release/xdna-ctl doctor` (or `/usr/local/bin/xdna-ctl doctor` after installing a release bundle) to verify AIE2P topology, firmware, RADV index, TDR/memlock settings, and kernel catalogs.

## 5. Local Test Models (Do Not Commit)

Place GGUF models in `~/.cache/ggml-xdna/models/` (or set `GGML_XDNA_MODELS_DIR`) for local verification:
1. **Fast smoke-test model (~2.9 GB):** `gemma-4-E2B-it-Q4_K_M.gguf`
2. **Large dense target model (~16–20 GB):** `Qwen2.5-32B-Instruct-Q4_K_M.gguf` or `Qwen3.8-27B-MXFP4.gguf` for sliding-window BO and crossover testing.
