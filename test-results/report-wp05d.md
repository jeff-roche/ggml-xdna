# WP-05d — native floating-point AIE2P GEMM

Hardware: Ryzen AI 7 PRO 350 (Krackan 1 XDNA 2), Radeon 860M, Linux `amdxdna` 0.10.0, firmware 1.1.2.64. Raw logs and traces are under `/tmp/opencode/ggml-xdna-wp05d/`; artifacts are under `~/.cache/ggml-xdna/kernels/wp05d-*`.

**Outcome:** BFP16 met the single-tile cycle target and reached 1.600 TOPS on the 4×8 array. Both FP formats passed the Gemma logits gate and missed the perplexity gate. Neither format replaces INT8 by default, and G5C remains gated.

The known-good WP-05b preflight on `/dev/accel/accel0` returned two finite outputs (cosine `0.99998716`, 597,528 warm core cycles). The WP-05c compensated control was 487,512 cycles and 1.110 TOPS on the standalone 4×8 workload.

## G5A-FP — single tile

Both modes consume unmodified Q4_XDNA2 weight tiles. The core vector-decodes and dequantizes 8×64 strips once per incoming `64×64` weight tile, reusing those operands across the token blocks on that core. Native `accfloat` updates accumulate each K=64 input into the same blocked FP32 C tile. The worker retains C in L1 between input tiles and publishes it once after the full K reduction. There is no K=32 affine update on the FP projection path.

| Mode (`M=64 K=2048 N=64`) | Warm core cycles | OPS/cycle | Warm HRX ms | Worst cosine | Accumulator spills | L1 extent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bfp16ebs8`, `aie::mmul<8,8,8>` | 148,234 | 113.181 | 0.403778 | 0.99996989 | 0 | 50.5 KiB |
| `bfloat16`, `aie::mmul<4,8,8>` | 1,002,118 | 16.742 | 0.841223 | 0.99999738 | 0 | 56 KiB |

Each final probe used an 8 KiB stack, a depth-two A and W FIFO and a depth-one C FIFO. All five samples in each mode were finite. The spill check examined Peano stack loads and stores in the uninstrumented assembly. The BFP instructions consume native block-vector inputs; on the installed toolchain the BF16 API lowers its matrix operation to a series of vector floating-point MACs. BFP met the cycle, OPS/cycle, accuracy, stack and extent targets. **G5A-FP missed the 0.20 ms warm HRX target.**

The initial BFP prototype took 279,653.5 cycles; sharing one strip across paired token blocks reduced that to 179,811. The first fully unrolled 2×2 schedule reached 164,323 cycles but spilled an accumulator. Partial unrolling retained the independent chains without the spill. Biasing each Q4 nibble around `192` constructs the BF16 operand with an integer add; the vectorized dequantization offset cancels the bias. This reduced the spill-free result from 163,846.5 to 148,234 cycles. The initial BF16 prototype took 1,025,899 cycles at cosine `0.99999721`.

The signed, zero and subnormal weight-factor probe passed for both modes (worst cosine `0.99997030` for BFP16 and `0.99999740` for BF16).

## G5B-FP — activation ABI v3 and array

Version 3 adds activation-only layouts for BFP16 and BF16, identified by both version and `compute_mode`. Existing INT8 catalogs use activation ABI v2. BFP16 stores one shared exponent and eight signed mantissas per row of an 8×8 microtile; BF16 stores eight little-endian BF16 values. The runtime pads each shape header to one activation tile and validates the corresponding DMA template. Neither mode changes or repacks the shared weight slabs.

The host packs directly from contiguous F32 or F16, without passing through Q8_1. The F16 smoke ran both native shapes with one dispatch each and matched the F32-input probe results for the exactly representable input fixture. The existing v2 runtime catalog also passed both shapes with the rebuilt plug-in (`f16-smoke.log`, `legacy-smoke.log`).

Host packing for `M=512 K=2048`, median of 20 warm iterations with eight Rayon threads:

| Q8_1 | BFP16 | BF16 |
| ---: | ---: | ---: |
| 0.536 ms | 0.373 ms | 0.196 ms |

```bash
RAYON_NUM_THREADS=8 cargo test --release -p ggml-xdna activation_packing_benchmark -- --ignored --nocapture
```

The BFP16 array was linked and audited on 4×4 before being tested and then expanded to 4×8. Per core: 22,528 B FIFO payload, 8,192 B stack, 53,248 B address extent and six locks. MemTile `(0,1)` uses 47,104 B and 12 locks (330,240 B address extent); each other MemTile uses 37,888 B and 10 locks (199,168 B extent). The graph continues to retire each token block's shim tasks before issuing the next block.

| Standalone (`M=512 K=2048 N=2048`) | Warm HRX ms | Effective TOPS | Worst cosine |
| --- | ---: | ---: | ---: |
| BFP16 4×4 | 4.655853 | 0.922488 | 0.99996805 |
| BFP16 4×8 | 2.685081 | 1.599567 | 0.99996805 |
| BF16 4×4 | 12.810503 | 0.335269 | 0.99999738 |
| BF16 4×8 | 6.696676 | 0.641358 | 0.99999738 |

The BF16 cores had the same 52 KiB extent and lock counts, with 29,696 B FIFO payload and 8,192 B stack. MemTile `(0,1)` used 54,272 B, within the same address extent. The physical programs for both formats had at most 10 queued shim tasks on 4×4 and 18 on 4×8. All five samples per array were finite, and no WP-05d dispatch timed out. **G5B-FP missed 3.0 TOPS.**

### Native alternating shapes

Each runtime catalog completed six `M=512` projections, alternating shapes three times. Each trace shows six successful `EXEC_CMD` ioctls, one PDI open, one context configuration, zero reloads and zero fallbacks. Wait time is the `SYNCOBJ_TIMELINE_WAIT` duration; it excludes activation packing and host submission.

| Format | `(K,N)` | Warm wait ms | Wait-based TOPS | Cosine vs FP32 |
| --- | --- | ---: | ---: | ---: |
| BFP16 | `(2048,2048)` | 2.260000 | 1.900428 | 0.999711866 |
| BFP16 | `(5120,1024)` | 2.761500 | 1.944128 | 0.997960674 |
| BF16 | `(2048,2048)` | 6.371500 | 0.674090 | 0.999906273 |
| BF16 | `(5120,1024)` | 7.834000 | 0.685309 | 0.999295956 |

The original BFP16 probe stopped after the second projection because `0.997960674` fell below its `0.999` FP32 threshold. The rerun retained the same fixtures and added an independent CPU reference using BFP16-quantized operands. It matched the NPU output to nine decimal places of cosine on both shapes and reproduced the original FP32 cosine loss. The loss was due to BFP16 quantization on that synthetic fixture, not the runtime shape patch.

Build and standalone verification commands:

```bash
cache="$HOME/.cache/ggml-xdna/kernels"
base=/tmp/opencode/ggml-xdna-wp05d
just --set kernel_out_dir "$cache/wp05d-bfp16-bias" build-kernels --single-tile --compute-mode bfp16
just --set kernel_out_dir "$cache/wp05d-bf16-v3" build-kernels --single-tile --compute-mode bf16
for mode in bfp16 bf16; do
    for columns in 4 8; do
        name="$mode-${columns}col"
        just --set kernel_out_dir "$cache/wp05d-$name" build-kernels --array-columns "$columns" --compute-mode "$mode"
        bash "$base/audit.sh" "$name"
        bash <(sed 's/wp05c/wp05d/g' /tmp/opencode/ggml-xdna-wp05c/verify.sh) "$name" 0.9995
    done
    just --set kernel_out_dir "$cache/wp05d-runtime-$mode" build-kernels --runtime-array 8 --compute-mode "$mode"
done
```

## G5-PPL — Gemma 4 E2B

The stock and hybrid tests used the same `llama.cpp` build, model, corpus and 20-chunk WikiText-2 settings (`-c 512 -b 512 -ub 512 --chunks 20 --no-warmup`). Each hybrid mode completed 116 NPU projections for the 1,024-token logits check and all 2,560 for perplexity, with no fallbacks.

| Mode | Token 512 cosine | Token 1,024 cosine | First decode cosine | WikiText-2 PPL | Signed delta vs stock | Absolute delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock Vulkan | — | — | — | 186.3932 | — | — |
| Native BFP16 | 0.999978388 | 0.999997474 | 0.999993555 | 185.5123 | −0.8809 | 0.8809 |
| Native BF16 | 0.999982721 | 0.999997730 | 0.999997607 | 186.7028 | +0.3096 | 0.3096 |

Both modes cleared `0.999` on logits and missed the `≤0.15` absolute PPL delta. Retesting with the F16-capable plug-in reproduced the F32-input logits byte for byte and the same PPL to the reported precision. No FP mode was promoted.

```bash
base=/tmp/opencode/ggml-xdna-wp05d
bash "$base/accuracy.sh" stock
bash "$base/accuracy.sh" runtime-bfp16
bash "$base/accuracy.sh" runtime-bf16
```

## G5C — gated

No full-model throughput, energy or 32B physical memory measurements were taken. G5A-FP dispatch latency, G5B-FP throughput and G5-PPL all missed their gates.

| Model | pp512 / pp2048 / pp8192 / tg128 | PPT J/token | PSS / MemAvailable / peak PRIME |
| --- | --- | --- | --- |
| Gemma 4 E2B | Gated | Gated | — |
| Qwen3.8 27B | Gated | Gated | — |
| Qwen2.5 32B | Gated | Gated | Gated |

The weight ABI, Vulkan source and 32B weight placement are unchanged. `RUST_TEST_THREADS=1 just test-rust` passed 17 tests, including v3 packing and DMA-stride regressions and the existing weight-layout invariants. The existing BO-window test `mapped_window_reuses_sva_and_unmaps_on_eviction` failed its `mincore` assertion in parallel runs and passed serially. Python syntax checks and `git diff --check` passed. The full 3,013-case Vulkan rerun remains part of gated G5C.
