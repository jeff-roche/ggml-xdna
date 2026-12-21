# WP-05b — single-tile AIE2P cycle breakdown

Hardware: Ryzen AI 7 PRO 350 (Krackan 1 XDNA 2), Linux `amdxdna`, HRX/FastFlow and the repository's Peano container. G5A uses `M=64, K=2048, N=64`, or 32 `64×64×64` tiles and 16,777,216 operations at two operations per MAC.

The existing activation ABI v2 already stores both Q8_1 metadata fields as FP32. The Rust packer and NumPy fixture round the scale and scaled sum independently to IEEE binary16 and widen them to FP32 for compatibility with Vulkan Q8_1. There is no tile-side activation half decoding and no activation format migration is needed.

## Measurement

```bash
# Run on the baseline source before applying the optimizations below.
out="$HOME/.cache/ggml-xdna/kernels/wp05b-baseline"
just --set kernel_out_dir "$out" build-kernels --single-tile --profile-phases
sdk=/tmp/opencode/ggml-xdna-hrx-sdk/fastflow-sdk-linux-x86_64
timeout -k 5s 30s podman run --rm --security-opt label=disable \
  --device /dev/accel/accel0 --group-add keep-groups --ulimit memlock=-1:-1 \
  -v "$sdk:/opt/hrx:ro" -v "$out:/out:ro" -v "$PWD/kernels/aie2p:/workspace/kernels:ro" \
  -v "$PWD/crates/q4-xdna2-abi/include:/workspace/include:ro" \
  -e HRX_LIBHRX=/opt/hrx/lib/libhrx.so -e IRON_HRX_TIMEOUT=10 localhost/ggml-xdna-iron:latest \
  'OPENBLAS_NUM_THREADS=1 python3 /workspace/kernels/verify_catalog.py --catalog /out/benchmark.json --abi-include /workspace/include --runs 7 --min-cosine 0.9999'
```

Timing trailers exist only in the standalone probe; the plug-in and DMA weight/activation layouts do not use them. Each phase counter sums elapsed tile cycles across the projection. FIFO timings bracket A/W acquire and release and record the C acquire separately; the final C release publishes the result and cannot append timing to that same output. Phase counters include read/call overhead and any stalls within the measured region. Compare throughput using `--single-tile` without the extra phase probes.

## G5A-0 — measured baseline

| Phase | WP-05b baseline cycles (32 tiles) | Vector weight metadata | Plus vector activation packing | Plus 32-lane compensated epilogue |
| --- | ---: | ---: | ---: | ---: |
| Weight FP16 decode, coefficients and Q4_0 zero-point preparation | 1,014,738 | 30,016 | 30,016 | 30,016 |
| Vector nibble unpack, centering and transpose | 33,792 | 39,424 | 39,424 | 38,912 |
| Activation operand packing | 1,056,384 | 1,056,384 | 16,832 | 16,832 |
| INT8 `mmul`, operand loads and conversion to int32 | 196,608 | 196,608 | 196,608 | 196,608 |
| FP32 affine epilogue | 3,072,000 | 3,072,000 | 3,072,000 | 999,424 |
| Other in-kernel cycles (core total minus the five measured regions) | 465,248 | 431,712 | 431,712 | 431,584 |
| **Core total, with phase instrumentation** | **5,838,770** | **4,826,144** | **3,786,592** | **1,713,376** |
| Input FIFO acquire/release (warm median, outside core total) | 50,830 | 50,709.5 | 50,774 | 51,167.5 |
| Output FIFO acquire (warm median, outside core total) | 34.5 | 34.5 | 34.5 | 34.5 |

The 5,838,770-cycle instrumented run was 9.6% above the 5,326,930-cycle original measurement, with the same cosine (`0.99998724`). Two initial Peano attempts failed on profiling instrumentation (a barrier asm lowering error and a post-register-allocation scheduler assertion); out-of-line clock reads compiled. The largest cost was the epilogue, followed by activation packing and weight metadata. Nibble unpacking was already vectorized and represented 0.58% of core time, so it was not the bottleneck.

The weight decode step moved FP16 sign, exponent, and significand extraction to 16-lane vectors. Multiplying the FP16 significand by the six-bit coefficient in integer lanes is exact; the exponent is applied when forming the FP32 value. This computes the metadata once per `64×64` weight tile, before the token loop. It reduced the measured metadata phase 33.8×, with unchanged cosine and maximum error.

Activation packing now loads each 32-byte Q8_1 row group, interleaves groups of 8 bytes across eight rows, and emits four contiguous `8×8` INT8 operands. This brings measured activation packing down 62.8×, with the same output accuracy.

On this AIE2P toolchain the default FP32 multiply lowers to three BF16 pieces per input and nine partial products. The first epilogue trial used the Peano two-piece, three-product operations at 32 lanes, with FP32 accumulation. It reduced the instrumented epilogue to 999,424 cycles at cosine `0.99998716`; omitting the residual terms is the rejected BF16-only path.

| Phase | Hoist operand splits | Block C in L1 | Pair both 32-lane halves | Independent affine chains | Unrolled K, register handoff |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weight metadata and split preparation | 53,577 | 53,575 | 53,580 | 53,580 | 53,578.5 |
| Weight unpack | 39,424 | 39,424 | 38,912 | 38,912 | 39,424 |
| Activation packing and split preparation | 77,248 | 77,248 | 77,248 | 77,248 | 77,248 |
| INT8 `mmul` | 196,608 | 196,608 | 196,608 | 196,608 | 151,552 |
| FP32 affine epilogue | 744,768 | 726,720 | 378,592 | 362,208 | 370,368 |
| Other in-kernel cycles | 448,992 | 443,808 | 394,656 | 394,656 | 397,216 |
| **Core total, phase instrumentation** | **1,560,617.5** | **1,537,382.5** | **1,139,596** | **1,123,213** | **1,089,385** |
| Input FIFO acquire/release | 51,975.5 | 56,137.5 | 70,431 | 55,098.5 | 59,537 |
| Output FIFO acquire | 34.5 | 35.5 | 35.5 | 35.5 | 35.5 |

These are warm medians; because medians are taken independently they may differ by a few cycles from a sum. Hoisting moved the activation and weight residuals out of the hot loop. Blocked C allows contiguous vector loads/stores and an in-place transpose after the full K reduction, before FIFO release; Vulkan still receives its existing layout. Pairing both halves reuses weights and lets Peano schedule independent operations together. Separate affine offset and scale-residual chains reduce dependencies before the FP32 combine. Unrolling the remaining three K steps and passing the two halves by value avoids the previous stack transfer at the epilogue call site. All five variants had cosine `0.99998716`.

## Peano assembly

`q4_xdna2_gemm_kernel.s` from `--single-tile` (no per-phase probes) has no folded accumulator spill or reload. `dot_group` lowers to one `vmul` and three consecutive `vmac` issues spaced two cycles apart, holding the grouped dot until the register handoff. This unrolled K region has no steady-state loop II. The earlier rolled trial had a three-bundle hardware-loop body. Weight unpack's software-pipelined hardware loop has a ten-bundle initiation interval (counted from the loop-header bundles through `L_LEnd`); its packed input load is `vldb.unpack`, followed by `vsub.8` and `vshuffle`, with no scalar byte loads. Activation packing uses vector loads, shuffles, and vector stores. Peano defines `chess_prepare_for_pipelining` as an empty compatibility macro in this toolchain; the schedule is verified in the emitted assembly.

The final phase-instrumented build has additional stack spill/reload pairs around out-of-line counter calls with the dot live. The `--single-tile` rate below excludes this instrumentation. The final depth-2 probe attributed about 5% of the profiled compute-plus-FIFO interval to timed FIFO operations.

## Standalone gates

For the final G5A build, run the same HRX command from the measurement section with the following output directory and without phase probes. For G5B, use the second output directory and the same verifier.

```bash
just --set kernel_out_dir "$HOME/.cache/ggml-xdna/kernels/wp05b-g5a-register" build-kernels --single-tile
just --set kernel_out_dir "$HOME/.cache/ggml-xdna/kernels/wp05b-g5b" build-kernels --array-columns 8
```

| G5A (one compute tile) | Core cycles, warm median | Operations/core cycle | HRX dispatch, warm median | Dispatch GOPS | Worst cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| WP-05 control, core counter only | 5,326,930 | 3.150 | 3.145 ms | 5.334 | 0.99998724 |
| Paired halves, core counter only | 641,160.5 | 26.167 | 0.632 ms | 26.565 | 0.99998716 |
| Independent chains, core counter only | 624,776.5 | 26.853 | 0.603 ms | 27.801 | 0.99998716 |
| Unrolled K, register handoff, core counter only | **599,320** | **27.994** | 0.630 ms | 26.632 | 0.99998716 |

**G5A-1 and G5A-2 missed.** The final kernel took 8.89× fewer core cycles than the WP-05 control. The maximum reported NPU clock of 1,800 MHz bounds its core rate at 50.39 GOPS. None of the seven outputs contained NaN/Inf. The 32-tile AIE2P program built, and the offline linked layouts place every activation, weight, and output FIFO buffer on at least a 64-byte boundary.

| G5B (`M=512, K=2048, N=2048`, 4×8 array) | Warm HRX dispatch | Effective TOPS | Operations/core cycle | Worst cosine |
| --- | ---: | ---: | ---: | ---: |
| WP-05 control | 38.255 ms | 0.11227 | — | 0.99998628 |
| WP-05b candidate | No completed dispatch | — | — | — |

**G5B blocked.** The first array run timed out in `hrx_stream_synchronize` (`IRON_HRX_TIMEOUT=10s`). The known-good single-tile artifact then also timed out, as did FastFlow's packaged `self-test` under a 20-second outer timeout. `fastflow probe --json` could still enumerate `/dev/accel/accel0` and query firmware. This establishes an unhealthy execution path after the timeout; it does not identify the original cause. Recovery needs a driver/device reset, and noninteractive `sudo` was unavailable. The array timing and same-PDI alternating-shape check therefore remain unverified for WP-05b.

The `--runtime-array 8` and `--swiglu` catalogs both compiled. The fused hardware checks and `--edge-factors` run remain unverified after the device timeout. A separate NumPy check compared all 4,063,232 finite binary16 × unsigned six-bit coefficient cases bitwise with the new sign/exponent/significand arithmetic, including negative and subnormal values. `just test-rust` passed 15 tests; Python syntax and `git diff --check` passed. Raw logs: `/tmp/opencode/ggml-xdna-wp05b/`.

## G5C

G5C remains gated by G5A-2 and G5B. No new full-model throughput, PPT J/token, perplexity, or 32B PSS/MemAvailable measurements were taken.
