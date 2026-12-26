# Contributing to `ggml-xdna`

Thank you for your interest in contributing! This guide covers the project's architecture invariants, local builds, kernel catalog reproduction, tests, and how to update the `llama.cpp` Vulkan patch series.

For Linux kernel, driver, `tdr_timeout_ms`, and `memlock` setup on your host machine, see [SETUP.md](SETUP.md).

## Architecture Invariants

Please keep these invariants intact in every pull request:

1. **Single-copy weights (zero duplication):** Never keep both GGUF and repacked weights resident in RAM. Stream-repack directly into shared `dma-buf` slabs and release source GGUF mmap pages immediately with `madvise(..., MADV_DONTNEED)`.
2. **Single source of truth for binary layouts:** Define structs shared across Rust, C++ (`ggml-vulkan`), and AIE2P host code in `crates/q4-xdna2-abi/src/lib.rs` (`#[repr(C)]`). Never hand-edit the generated `crates/q4-xdna2-abi/include/q4_xdna2_layout.h` header (`cbindgen` regenerates it automatically).
3. **18 GiB `amdxdna` BO mapping ceiling:** Simultaneously mapped `amdxdna` BOs must stay within `max_bo_bytes` (default `18 GiB`) using the LRU `PRIME_FD_TO_HANDLE` / `GEM_CLOSE` sliding window.
4. **NaN watchdog:** Native prefill outputs must remain protected by the GPU/CPU NaN/Inf watchdog with clean fallback to `ggml-vulkan`.
5. **Minimal `llama.cpp` diff:** Keep all upstream `llama.cpp` modifications strictly confined to `ggml/src/ggml-vulkan/`, exported as clean patches under `patches/llama.cpp/`.
6. **No binary artifacts in git:** `.xclbin`, `.pdi`, `insts.bin`, `.q4x`, and `.gguf` files stay out of git (under `~/.cache/ggml-xdna/`). Commit only kernel source files under `kernels/aie2p/` and checksums under `assets/kernels/`.

## Building from Source

Clone recursively so the `third_party/llama.cpp` submodule is populated:

```sh
git clone --recursive https://github.com/jeff-roche/ggml-xdna.git
cd ggml-xdna
```

Build the Rust workspace, patched `llama.cpp` binaries, and plugin:

```sh
bash scripts/build-release.sh
install -m 755 target/release/libggml_xdna.so build/release-llama/bin/libggml-xdna.so
```

If you have [`just`](https://github.com/casey/just) installed, convenient shortcuts are available:

- `just build-rust` / `just test-rust` — Build and test Rust crates (auto-regenerates `q4_xdna2_layout.h`).
- `just build-llama` / `just install-plugin` — Build patched `llama.cpp` and copy `libggml-xdna.so`.
- `just bench-interop` — Run the Vulkan `dma-buf` ↔ `amdxdna` interop harness.
- `just test-ops` — Run `test-backend-ops -o MUL_MAT`.

## Reproducing Audited AIE2P Kernel Catalogs

Everyday Rust and `llama.cpp` development does not require compiling AIE2P kernels. To reproduce all seven audited `v4-m512` catalogs (verified against `assets/kernels/*/SHA256SUMS`):

```sh
bash scripts/build-v4-catalogs.sh build/release-llama/share/ggml-xdna/kernels
```

You can also pass specific catalog names to build a subset, or use `just build-kernels-image` and `just build-kernels` for the isolated IRON / MLIR-AIE container toolchain.

## Running Checks & Tests

Run these checks before opening a pull request (they match `.github/workflows/ci.yml`):

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
bash scripts/check-patches.sh
cd site && npm ci && npm run build
```

When reporting hardware benchmarks, please use real outputs from `xdna-ctl bench <model> --compare --energy --trace --markdown` and share them in [GitHub Discussions](https://github.com/jeff-roche/ggml-xdna/discussions).

## Updating `patches/llama.cpp/`

If you modify `third_party/llama.cpp/ggml/src/ggml-vulkan/`:

1. Verify changes stay strictly inside `ggml/src/ggml-vulkan/`.
2. Regenerate the patch series with `just export-patches`.
3. Verify the series applies and reverses cleanly with `bash scripts/check-patches.sh`.

## Licensing

Contributions are dual-licensed under **MIT OR Apache-2.0** ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)), matching `Cargo.toml`. By submitting a pull request, you agree that your contribution will be licensed under both terms.
