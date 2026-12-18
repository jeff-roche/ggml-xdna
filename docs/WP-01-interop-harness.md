# WP-01: ABI Crate, `xdna-driver` Ioctl Layer & `dma-buf` Interop Harness

## Goal
Freeze the `Q4_XDNA2` binary layout, build a safe Rust wrapper over Linux `/dev/accel/accel0` ioctls (no XRT runtime dependency), and verify zero-copy Vulkan `dma-buf` -> `amdxdna` sharing + fence handoff on real hardware.

## Deliverables

1. **`Cargo.toml`** (workspace root) containing `crates/q4-xdna2-abi`, `crates/xdna-driver`, `tools/interop-bench`.
2. **`crates/q4-xdna2-abi/`**
   * `#![no_std]` crate defining `Q4Xdna2Tile` (`#[repr(C, align(256))]`, exact size `2560` bytes), `XdnaVkSlabExport`, and tile indexing helpers.
   * `build.rs` invoking `cbindgen` to emit `include/q4_xdna2_layout.h`.
   * Compile-time `const_assert!` checks for struct size (`2560`), alignment (`256`), and field offsets (`qweights=0`, `scales=2048`, `mins=2304`).
   * Unit tests verifying round-trip pack/dequantization math for both `Q4_0` and `Q4_K` reference blocks.
3. **`crates/xdna-driver/`**
   * Safe Rust bindings to Linux `<drm/amdxdna_accel.h>` and `<drm/drm.h>` ioctls via `nix` or `rustix` (generate constants from system kernel headers or vendor minimal ioctl structs with a kernel-version probe).
   * `XdnaDevice::open("/dev/accel/accel0")` + device/AIE2P topology query (`AMDXDNA_GET_INFO`).
   * `BoWindowManager`: LRU-tracked `PRIME_FD_TO_HANDLE` / `DRM_IOCTL_GEM_CLOSE` manager enforcing `max_bo_bytes = 18 GiB`.
   * `drm_syncobj` create/import/export/wait/signal wrappers.
4. **`tools/interop-bench/`**
   * Standalone Rust CLI using `ash` (Vulkan) + `xdna-driver`.
   * Allocates a 1 GiB Vulkan buffer with `VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT`, writes a known test pattern via Vulkan compute shader, exports the `dma-buf` FD, imports into `amdxdna`, verifies contents without CPU copies, and benchmarks:
     * `PRIME_FD_TO_HANDLE` + `GEM_CLOSE` round-trip latency across 1, 8, and 20 slabs (testing LRU eviction at the 18 GiB boundary).
     * `drm_syncobj` Vulkan -> `amdxdna` -> Vulkan fence handoff latency.

## Exit Criteria
- [ ] `cargo test -p q4-xdna2-abi` passes with exact layout assertions and `q4_xdna2_layout.h` generated cleanly.
- [ ] `just bench-interop` runs on `/dev/accel/accel0` and `/dev/dri/renderD128` with zero errors.
- [ ] Zero-copy write-on-Vulkan / read-on-`amdxdna` data integrity check passes.
- [ ] Recorded `PRIME_FD_TO_HANDLE` + `GEM_CLOSE` latency is under `1 ms` per 1 GiB slab, and `drm_syncobj` handoff is under `0.5 ms`.
