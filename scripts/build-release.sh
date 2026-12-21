#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
build=$(realpath -m "${LLAMA_BUILD_DIR:-build/release-llama}")
headers="$build/vulkan-headers"
revision=7feeb71f59b8c1531ef5f7bb4b36e1aac46a0acb # Vulkan-Headers v1.4.363
if [[ ! -f "$headers/$revision" ]]; then
    mkdir -p "$headers"
    curl --fail --silent --show-error --location \
        "https://codeload.github.com/KhronosGroup/Vulkan-Headers/tar.gz/$revision" |
        tar -xz --strip-components=1 -C "$headers"
    touch "$headers/$revision"
fi

# ggml-vulkan links the Rust static repacker at configure time.
cargo build --locked --workspace --release
cmake -S third_party/llama.cpp -B "$build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON '-DCMAKE_INSTALL_RPATH=$ORIGIN/../lib' \
    -DCMAKE_PROJECT_TOP_LEVEL_INCLUDES="$PWD/scripts/release-init.cmake" \
    -DGGML_XDNA_ROOT="$PWD" -DGGML_BACKEND_DL=ON \
    -DGGML_NATIVE=OFF -DGGML_VULKAN=ON -DVulkan_INCLUDE_DIR="$headers/include" \
    -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build "$build" --target llama-cli llama-server llama-bench test-backend-ops llama-perplexity
