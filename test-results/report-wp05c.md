# WP-05c — XDNA 2 array recovery and kernel tuning

Hardware: Ryzen AI 7 PRO 350 (Krackan 1), eight-column XDNA 2 NPU, firmware 1.1.2.64. The known-good `wp05b-g5a-register` HRX preflight completed twice, at cosine `0.99998716` and warm dispatch `0.634392 ms` (597,529 core cycles). Raw logs are in `/tmp/opencode/ggml-xdna-wp05c/`.

**Outcome:** The 4×8 array recovered. The tuned compensated kernel is spill-free, but its 487,512 single-tile cycles and 1.110 TOPS on the standalone array miss the final throughput targets. Native alternating shapes use one command each with zero reloads. BF16 remains opt-in after failing the Gemma perplexity check. G5C remains gated.

## G5B-0 — WP-05b timeout triage

The host capture (`/tmp/opencode/wp05b-g5b-dmesg.log`) shows a TDR with no reported fatal AIE exception (`Fatal error type: 0x0`; DPU PC and transaction op ID both `0xffffffff`). The subsequent firmware context restart failed mapping its 64 MiB host buffer at `0xffffffffffffffff` (`-EINVAL`). This explains the failed recovery; the log does not identify what stalled the original dispatch.

Rebuilding the exact failed artifact's saved MLIR and AIE object with `aiecc --get-xclbin --get-npu-insts` reproduced its instruction stream byte for byte. The instruction stream is also byte-identical to the previously passing WP-05 4×8 artifact. A different host instruction stream is therefore ruled out, but timing-sensitive behavior in the core/lock/DMA interaction is still possible.

`llvm-size`, `llvm-objdump -h` and `llvm-readobj --stack-sizes` were run in `localhost/ggml-xdna-iron:latest` on the linked core ELFs (`wp05b-g5b-elf.log`). Core `(0,2)` has 5,088 bytes of program text, no `.data` or `.bss`, and 4,736 bytes reserved for stack. Its deepest visible call chain is 4,672 bytes (`core`: 64; `gemm_tile`: 3,968; `decode_weights`: 640). Hoisted weight and activation scratch are in these frames. Each core consumes 23,552 bytes of depth-two A/W/C FIFO payload (10,240 + 5,120 + 8,192), for 28,288 bytes with the stack before physical bank placement. The recovery trial reserves 8 KiB stack per worker and retires each token block's shim transfers before queuing the next block within the same NPU command. Depth-two core/MemTile FIFOs remain in place.

| Original physical tile allocation | Payload | Locks |
| --- | ---: | ---: |
| Each of the 32 cores, A/W/C FIFO payload | 23,552 B | 6 |
| MemTile `(0,1)`, activation + weights + joined C | 48,128 B | 12 |
| MemTiles `(1..7,1)`, weights + joined C | 37,888 B each | 10 each |

The `aiecc --dump-intermediates` address map for the original artifact is in `wp05c-failed-audit/tmp-dump/input_with_addresses.mlir`. The highest allocated MemTile address extent was 330,240 B, including bank gaps, under 512 KiB. The recovery trial's per-core payload plus stack is 31,744 B. Its 32 core address extents are all 53,248 B (52 KiB), under the 56 KiB target and 64 KiB hard limit. The MemTiles retain the same payload and lock counts as the failed artifact. The physical runtime sequence queues at most 18 shim tasks before a wait, down from 36 (two token blocks) in the failed build. There is no evidence of a static memory-capacity overflow. The two recovery changes were staged together; neither the firmware log nor the successful retry distinguishes a stack runtime fault from a timing-sensitive DMA/lock stall.

```bash
verify=/tmp/opencode/ggml-xdna-wp05c/verify.sh
bash "$verify" g5b-4col 0.9999 --array-columns 4
bash "$verify" g5b-8col 0.9999 --array-columns 8
```

| Compensated array, `M=512 K=2048 N=2048` | Warm HRX dispatch | Effective TOPS | Worst cosine |
| --- | ---: | ---: | ---: |
| 4×4, verified first | 8.396247 ms | 0.511534 | 0.99998628 |
| 4×8 | 4.543433 ms | 0.945313 | 0.99998628 |

**G5B-0 passed the recovery retest:** both runs completed five finite outputs without a timeout. The corresponding `wp05c-g5b-4col` and `wp05c-g5b-8col` artifacts are banked separately in `~/.cache/ggml-xdna/kernels/`.

## G5A-BF16 — native BF16 operands, FP32 accumulation

`--epilogue bf16-acc32` keeps the integer dot and vectorized binary16 weight decode, emitting one BF16 operand per factor and accumulating each output in FP32. There is no weight or activation ABI change.

```bash
bash "$verify" bf16-single 0.9995 --single-tile --epilogue bf16-acc32
bash "$verify" bf16-4col 0.9995 --array-columns 4 --epilogue bf16-acc32
bash "$verify" bf16-8col 0.9995 --array-columns 8 --epilogue bf16-acc32
```

| BF16 benchmark | Warm HRX dispatch | Effective rate | Core cycles | Ops/core cycle | Worst cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| One tile, `M=64 K=2048 N=64` | 0.536131 ms | 31.293 GOPS | 481,088 | 34.873 | 0.99962996 |
| 4×4, `M=512 K=2048 N=2048` | 7.339854 ms | 0.585157 TOPS | — | — | 0.99964098 |
| 4×8, `M=512 K=2048 N=2048` | 3.868032 ms | 1.110375 TOPS | — | — | 0.99964098 |

All outputs were finite. The first BF16 build cleared the relaxed standalone accuracy bar and missed the 320k-cycle target.

### Gemma accuracy gate

`bash /tmp/opencode/ggml-xdna-wp05c/accuracy.sh` built the eight-column runtime catalog and compared Gemma 4 E2B Q4_K_M with stock Vulkan. The 1,024-token probe ran 116 NPU projections; the WikiText-2 test ran 2,560. The latter used the same 20 chunks, 512-token context and batch settings on each path.

| Comparison | Measured | Required |
| --- | ---: | ---: |
| Logits cosine at token 512 | 0.999717644 | ≥0.999 |
| Logits cosine at token 1,024 | 0.999956461 | ≥0.999 |
| First decode logits cosine | 0.999930684 | ≥0.999 |
| Stock / BF16 perplexity | 186.3932 / 191.9036 | — |
| Absolute perplexity delta | **5.5104** | ≤0.15 |

**BF16 stays opt-in.** It passed the logits check and missed the perplexity gate.

The tuned BF16 accuracy retest produced byte-identical saved logits and the same perplexity to the reported precision. A matched run with the tuned compensated catalog yielded PPL `186.9077` (delta `+0.5145` from stock). The BF16 PPL delta is `+4.9959` against that control, also above `0.15`. The respective token-1,024 logits cosines against stock were `0.999956461` and `0.999997008`.

```bash
base=/tmp/opencode/ggml-xdna-wp05c
bash "$base/tuned-accuracy.sh" runtime-bf16-tuned
bash "$base/tuned-accuracy.sh" runtime-tuned
cmp "$base/bf16-logits.bin" "$base/runtime-bf16-tuned-logits.bin"
```

### Phase profile

These are warm medians from `--single-tile --profile-phases`, summed over 32 K tiles. The counter calls and spills they introduce inflate the measured times, so use only the core-counter builds for acceptance.

| Phase | BF16 | Compensated |
| --- | ---: | ---: |
| Core total | 971,136 | 1,089,385 |
| Weight metadata and split preparation | 51,232 | 53,576 |
| Weight unpack | 39,424 | 39,424 |
| Activation packing and split preparation | 70,080 | 77,248 |
| INT8 `mmul` including loads and extraction | 151,552 | 151,552 |
| Epilogue | 261,632 | 370,368 |
| Input FIFO, outside core total | 68,215.5 | 55,719 |
| Output acquire / clear / finalize, outside core total | 37.5 / 838 / 3,454 | 38 / 838.5 / 3,454 |

## G5A-Final — INT8 scheduling and in-kernel overhead

Two independent 8×8 token blocks reused the same four weight operands and reached 556,245 warm-median cycles. The compiler then spilled the second dot across the first epilogue call. Inlining that trial into the entire tile increased accumulator spilling. The retained schedule instead overlaps two exact integer partial sums for one 8×8 block. Peano emits `vmul`, `vmul`, `vmac`, then `vaddmac` to merge and consume the last K operand. The first-to-last integer instruction distance is four bundles, versus six in WP-05b. The epilogue runs inside the column-block loop; using a BF16 multiply-subtract for the exact integer conversion bias avoids holding a dedicated FP32 accumulator for that constant. Vector shuffles also replace scalar replication of Q4_0 zero points and planar activation metadata.

| Non-instrumented G5A trial | Warm core cycles | Warm HRX dispatch | Accumulator spill / reload instructions |
| --- | ---: | ---: | ---: |
| WP-05b known-good preflight | 597,529 | 0.634392 ms | 0 |
| Reuse weights across two 8×8 dots | 556,245 | 0.589085 ms | 24 |
| Paired dots with inline epilogue | 553,509.5 | 0.606563 ms | 167 |
| Vectorized zero points, single dot | 590,804.5 | 0.606442 ms | 0 |
| Paired dots converted to FP32 before epilogue | 565,743 | 0.625313 ms | 48 |
| Split K into two independent partial sums | 582,614 | 0.632246 ms | 0 |
| Dot and affine update in one call, compensated | 543,389 | 0.709496 ms | 0 |
| Dot and affine update in one call, BF16 | 432,672 | 0.553604 ms | 0 |
| Column-block loop, compensated | 516,730.5 | 0.581256 ms | 16 |
| Column-block loop, BF16 | 396,000 | 0.552126 ms | 0 |
| Column-block loop and vector conversion bias | 519,384 | 0.615094 ms | 0 |
| Column-block loop and vector conversion bias, BF16 | 396,512 | 0.417498 ms | 0 |
| Plus vectorized planar activation metadata, compensated | 487,512 | 0.560957 ms | 0 |
| Plus vectorized planar activation metadata, BF16 | 366,560 | 0.500464 ms | 0 |
| Split operands during weight decode, compensated | 491,294 | 0.611478 ms | 0 |
| Split operands during weight decode, BF16 | 367,328 | 0.565431 ms | 0 |

The spill audit counts accumulator-register stack loads and stores marked as folded spills or reloads in the corresponding standalone `.s` files. The compensated kernel maintained cosine `0.99998716`; the BF16 kernel maintained `0.99962996`. All samples were finite.

Splitting the factors during weight decode did not improve performance. The retained compensated kernel runs at 34.414 operations/core cycle versus 28.078 in the known-good preflight. G5A-Final missed both the 220,000-cycle and 0.25 ms targets. The BF16 build still missed 320,000 cycles.

| Tuned phase profile (warm median cycles) | BF16 | Compensated |
| --- | ---: | ---: |
| Core total | 906,624 | 1,040,012.5 |
| Weight metadata and split preparation | 41,504 | 44,522.5 |
| Weight unpack | 38,464 | 38,464 |
| Activation packing and split preparation | 40,256 | 45,504 |
| INT8 `mmul` including loads and extraction | 172,032 | 172,032 |
| Epilogue | 208,576 | 333,632 |
| Input FIFO, outside core total | 56,541 | 57,513.5 |
| Output acquire / clear / finalize, outside core total | 38 / 834.5 / 3,454 | 37.5 / 841 / 3,454 |

The instrumented `mmul` region increased from 151,552 to 172,032 cycles despite the shorter uninstrumented issue sequence. Its timing includes operand access and compiler scheduling around the probes, so the measured improvement is in whole-kernel throughput; the counters do not establish lower elapsed time for the dot phase itself.

The compensated G5A probe allocates 48,256 B in its FIFO buffers and 8,960 B of stack (57,216 B in total, under 56 KiB). The highest address extent, including bank gaps, is 59,392 B, under the 64 KiB limit. The linked core has 8,096 B of program text and no static data; its deepest visible call chain is 8,896 B. The BF16 single-tile artifact used the same FIFO bytes and 6,272 B of stack, with a 56,832 B address extent. The signed, zero and subnormal weight-factor fixture produced five finite outputs per mode, with worst cosine `0.99998724` for compensated and `0.99963713` for BF16.

## G5B-Final — tuned array and native dispatch

The fixed-size standalone arrays were audited and tested in 4×4, then 4×8 order. The final compensated artifacts are `wp05c-tuned-4col`, `wp05c-tuned-8col`, and `wp05c-runtime-tuned`.

| Compensated standalone array, `M=512 K=2048 N=2048` | Warm HRX dispatch | Effective TOPS | Worst cosine |
| --- | ---: | ---: | ---: |
| 4×4 | 7.433593 ms | 0.577778 | 0.99998628 |
| 4×8 | 3.870191 ms | 1.109756 | 0.99998628 |

Both arrays returned five finite results. The depth-two core FIFOs and 8,192 B stack consume 31,744 B per core, with a 53,248 B maximum core address extent and six locks per core. Each tuned core ELF has 6,240 B of program text and no static data. MemTile `(0,1)` uses 48,128 B and 12 locks; other MemTiles use 37,888 B and 10 locks each. Maximum MemTile extent is 330,240 B. The same placement was checked on the runtime artifact.

The tuned BF16 4×4 and 4×8 arrays had the same data-memory and lock allocations and were tested in that order. They ran in 5.997253 ms (0.716156 TOPS) and 3.258289 ms (1.318166 TOPS), respectively, at a worst cosine of `0.99964098`; all ten outputs were finite.

The native probe (`bash /tmp/opencode/ggml-xdna-wp05c/native.sh runtime-tuned`) alternated the two required shapes three times via the Vulkan shared-buffer entry point. `strace` recorded six successful `EXEC_CMD` calls, one PDI open, one context configuration and zero reloads. All six results were finite, with no Vulkan fallback. The times below measure the driver timeline wait; they exclude host-side packing and submission.

| Native runtime shape (`M=512`) | Warm median wait | Wait-based TOPS | Worst cosine |
| --- | ---: | ---: | ---: |
| `K=2048 N=2048` | 3.535 ms | 1.214984 | 0.999984439 |
| `K=5120 N=1024` | 4.357 ms | 1.232203 | 0.999923073 |

**G5B-Final passed the dispatch and reload checks but missed 2.5 TOPS.** No WP-05c HRX dispatch timed out.

## G5C — gated

G5A-Final and G5B-Final did not pass, so full-model throughput and power telemetry were not run. The Gemma runs above are the separate BF16 accuracy check. `just test-rust` passed 15 tests (one hardware-dependent test was ignored); Python syntax checks and `git diff --check` passed. The `--swiglu` compatibility catalog compiled. `ggml-vulkan` and `crates/q4-xdna2-abi` were unchanged.
