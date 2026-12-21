set shell := ["bash", "-euo", "pipefail", "-c"]

container_engine := env_var_or_default("CONTAINER_ENGINE", "podman")
vol_opt          := env_var_or_default("VOL_OPT", ":Z")
iron_image       := "localhost/ggml-xdna-iron:latest"
cache_dir        := env_var("HOME") + "/.cache/ggml-xdna"
kernel_out_dir   := cache_dir + "/kernels"
llama_build_dir  := "build/llama.cpp"

# Show available recipes
default:
    @just --list

# Build Rust workspace and regenerate q4_xdna2_layout.h via cbindgen
build-rust:
    cargo build --workspace --release

# Run all Rust unit tests (ABI layout, repacker, driver mocks)
test-rust:
    cargo test --workspace

# Configure and build patched llama.cpp with dynamic backends + Vulkan (Zen 4+ CPU)
build-llama:
    cmake -S third_party/llama.cpp -B {{llama_build_dir}} -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=ON \
        -DGGML_BACKEND_DL=ON \
        -DGGML_NATIVE=OFF \
        -DGGML_SSE42=ON \
        -DGGML_AVX=ON \
        -DGGML_F16C=ON \
        -DGGML_FMA=ON \
        -DGGML_AVX2=ON \
        -DGGML_BMI2=ON \
        -DGGML_AVX512=ON \
        -DGGML_AVX512_VBMI=ON \
        -DGGML_AVX512_VNNI=ON \
        -DGGML_AVX512_BF16=ON \
        -DGGML_VULKAN=ON
    cmake --build {{llama_build_dir}} --target llama-cli llama-bench test-backend-ops -j

# Install libggml-xdna.so alongside llama.cpp binaries
install-plugin: build-rust
    cp target/release/libggml_xdna.so {{llama_build_dir}}/bin/libggml-xdna.so

# Build the isolated IRON / MLIR-AIE compiler container image
build-kernels-image:
    {{container_engine}} build -t {{iron_image}} -f kernels/aie2p/Containerfile kernels/aie2p

# Compile AIE2P kernels into ~/.cache/ggml-xdna/kernels/ (default: BFP16 4×8 runtime)
build-kernels *options:
    mkdir -p "{{kernel_out_dir}}"
    {{container_engine}} run --rm \
        -v "$(pwd)/kernels/aie2p:/workspace/kernels{{vol_opt}}" \
        -v "$(pwd)/crates/q4-xdna2-abi/include:/workspace/include:ro,Z" \
        -v "{{kernel_out_dir}}:/out{{vol_opt}}" \
        -e NPU_CACHE_HOME=/tmp/iron_cache \
        {{iron_image}} \
        "python3 /workspace/kernels/build_catalog.py --out-dir /out --abi-include /workspace/include {{options}}"

# Run WP-01 Vulkan dma-buf <-> amdxdna interop harness
bench-interop:
    cargo run --release -p interop-bench

# Run llama.cpp MUL_MAT backend conformance tests
test-ops: build-llama install-plugin
    ./{{llama_build_dir}}/bin/test-backend-ops -o MUL_MAT

# Run llama-bench against a local GGUF model
bench model=(cache_dir + "/models/gemma-4-E2B-it-Q4_K_M.gguf"): build-llama install-plugin
    GGML_XDNA_KERNEL_DIR="${GGML_XDNA_KERNEL_DIR-auto}" ./{{llama_build_dir}}/bin/llama-bench -m "{{model}}" -p 512,2048 -n 128

# Export commits from third_party/llama.cpp branch into patches/llama.cpp/
export-patches:
    rm -f patches/llama.cpp/*.patch
    git -C third_party/llama.cpp format-patch -o "$(pwd)/patches/llama.cpp" upstream/master..HEAD

# Package a release build produced by bash scripts/build-release.sh.
package-release version:
    bash scripts/package-release.sh "{{version}}"

# Ryzen AI hardware regression (read-only power policy).
pre-release-check:
    just build-rust
    just build-llama
    cmake --build {{llama_build_dir}} --target llama-perplexity
    cp target/release/libggml_xdna.so {{llama_build_dir}}/bin/libggml-xdna.so
    bash scripts/pre-release-check.sh
