# Developer & Hardware Setup (`ggml-xdna`)

Complete these steps on the target AMD Ryzen AI (XDNA 2 / Strix Halo / Strix Point) Linux machine before running coding agents.

## 1. Fork & Create Repositories

1. **Fork `llama.cpp`** on GitHub (`https://github.com/ggml-org/llama.cpp` -> `https://github.com/<you>/llama.cpp`).
2. **Create a new repository** on GitHub named `ggml-xdna` (MIT or Apache-2.0).
3. **Clone locally and attach your `llama.cpp` fork as a submodule:**

```bash
git clone git@github.com:<you>/ggml-xdna.git
cd ggml-xdna

mkdir -p docs crates kernels/aie2p patches/llama.cpp tools third_party

# Add your llama.cpp fork as a submodule and pin a working branch
git submodule add git@github.com:<you>/llama.cpp.git third_party/llama.cpp
cd third_party/llama.cpp
git remote add upstream https://github.com/ggml-org/llama.cpp.git
git checkout -b xdna-hybrid-v1
cd ../..
```

*(Place `AGENTS.md`, `SETUP.md`, `justfile`, `.gitignore`, `kernels/aie2p/Containerfile`, and `docs/*.md` into the repo and commit them as your initial commit.)*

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

3. **Containerized IRON / MLIR-AIE Toolchain (for WP-03/WP-04 Kernel Compilation):**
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

## 4. Verify Baseline `llama.cpp` Vulkan Build

Confirm dynamic backend loading (`GGML_BACKEND_DL`) and Vulkan work before making any changes:

```bash
just build-llama
./build/llama.cpp/bin/llama-cli --list-devices
```

You should see your AMD Radeon iGPU listed under Vulkan.

After building the catalog and running `just install-plugin`, set `GGML_XDNA_KERNEL_DIR="$HOME/.cache/ggml-xdna/kernels"` and `GGML_XDNA_REPACK=1` when starting `llama.cpp` with `-dev Vulkan0`. `GGML_XDNA_TRACE=1` logs completed NPU prefill dispatches. Prefill uses the NPU for cataloged shapes in full 64-token blocks; decode runs on Vulkan.

## 5. Download Test Models (Local Only — Do Not Commit)

Place two GGUF models in `~/.cache/ggml-xdna/models/` for agent verification:
1. **Fast smoke-test model (~2.9 GB):** `gemma-4-E2B-it-Q4_K_M.gguf`
2. **Strix Halo target model (~16 GB):** `Qwen3.8-27B-UD-Q4_K_M.gguf` for 48 GB memory budget and sliding-window BO testing.
