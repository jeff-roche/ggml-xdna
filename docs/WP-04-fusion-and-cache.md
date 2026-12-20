# WP-04: Dynamic DMA Patching, `.q4x` Weight Cache & Subgraph Fusion

## Goal
Eliminate `.xclbin` reload overhead across layer shapes, remove load-time repacking latency via an optional disk cache, and fuse adjacent prefill ops on the NPU.

## Deliverables

1. **Runtime DMA Instruction Patching (`crates/xdna-driver/`)**
   * Replace static per-shape `insts.bin` files with a Rust BD (Buffer Descriptor) / DMA instruction generator that patches loop counts and buffer offsets at runtime per `(M, K, N)` shape.
   * Reduces `.xclbin` catalog to a single universal AIE2P `Q4_XDNA2` GEMM binary per column configuration.
2. **Pre-Repacked `.q4x` Disk Cache (`crates/xdna-repack/`)**
   * Env var `GGML_XDNA_CACHE_WEIGHTS=1` caches repacked slabs under `~/.cache/ggml-xdna/weights/<sha256_prefix>.q4x` with a versioned header (`magic`, `abi_version`, `gguf_fingerprint`).
   * On cache hit, streams directly from `.q4x` into `Vulkan_XDNA_Shared` slabs, skipping GGUF repacking on 20B–32B models.
3. **Prefill Subgraph Fusion (`crates/ggml-xdna/` + `kernels/aie2p/`)**
   * Pattern-match `RMSNorm -> Q/K/V` and `SwiGLU (gate_proj, up_proj, silu, mul, down_proj)` inside `graph_compute()`.
   * Keep intermediate prefill activations in AIE2P L2 MemTile SRAM instead of round-tripping through LPDDR5X.
4. **Power & Telemetry Harness (`tools/interop-bench/`)**
    * Logs package power and Joules/token from `/sys/class/powercap/intel-rapl` and `amdgpu` hwmon sensors during `llama-bench` sweeps (`pp512`, `pp2048`, `pp8192`, `tg128`).

## Fusion catalog

`just --set kernel_out_dir "$HOME/.cache/ggml-xdna/kernels/fusion" build-kernels --swiglu`
builds one native PDI with the projection, RMSNorm and SwiGLU sequences.
Set `GGML_XDNA_KERNEL_DIR` to that directory to use the catalog.
The fused paths cover weighted width-2048 RMSNorm feeding eligible Q/K/V
projections, and width-2048, hidden-5632 SwiGLU, as used by TinyLlama 1.1B.
SwiGLU keeps its packed intermediate in MemTile SRAM. RMSNorm writes Q8_1
directly to native scratch for consumption by the projections. The host
does not repack those normalized activations.

## Exit Criteria
- The original 50% cold-load target is retired. `.q4x` caching remains experimental and opt-in (`GGML_XDNA_CACHE_WEIGHTS=0` by default).
- [ ] Zero `.xclbin` reloads during a full 64-layer prefill pass (verified via driver debug trace).
- [ ] Measure `pp2048` and `pp8192` throughput and Joules/token with zero accuracy regression. Carry the unverified `pp8192` energy improvement into WP-05 verification.
