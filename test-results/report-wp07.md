# WP-07 — Turbo clocks, load-time weight flush, and `M=128` weight reuse

Hardware and control: AMD Ryzen AI 7 PRO 350, Radeon 860M (RADV), eight-column XDNA 2, and the retained WP-06 `wp05d-runtime-bfp16` catalog. See [WP-06](report-wp06.md) for the default-mode baseline.

## G7A — Live Turbo with unchanged 4×8 BFP16

`DRM_AMDXDNA_GET_POWER_MODE` returned `4` (`TURBO`) before and after the runs. `tuned` reported `throughput-performance`; the `thinkpad-acpi` platform profile was `performance` and `amd-pmf` reported `balanced`. Clock metadata was sampled during a separate loaded `M=512` loop so polling did not affect timed waits. Each clock run supplied 200 samples; each wait row is the median of 20 warm dispatches at `K=N=2048`.

| NPU power mode | MP-NPU median / max (MHz) | H Clock median / max (MHz) |
| --- | ---: | ---: |
| WP-06 default | 930 / 1,153 | 1,417 / 1,673 |
| WP-07 Turbo | 1,221 / 1,251 | 1,744.5 / 1,788 |

| M | Default wait (ms) | Turbo wait (ms) | Default TOPS | Turbo TOPS |
| ---: | ---: | ---: | ---: | ---: |
| 64  | 0.351019 | 0.327975 | 1.529 | 1.637 |
| 128 | 0.611858 | 0.592832 | 1.755 | 1.811 |
| 256 | 1.158804 | 1.136047 | 1.853 | 1.890 |
| 512 | 2.279267 | 2.244061 | 1.884 | 1.914 |

**G7A measurement passed.** The sweep used one configuration and one `EXEC_CMD` per dispatch. Median MP-NPU clock increased 31.3%; `M=512` wait dropped 1.5%. Effective scheduled weight bandwidth at `M=512` increased from 9.201 to 9.345 GB/s.

The manual `interop-bench --set-power-mode <default|performance|turbo>` command maps `performance` to the kernel's `POWER_MODE_HIGH`. The command layout and encoding were verified by Rust unit tests and C static assertions against the installed `<drm/amdxdna_accel.h>`. No `SET_STATE` call was made.

## G7B — Load-time weight flush

The Vulkan repack path flushes each shared weight tile on its Rayon writer and fences once per worker per tensor, before marking that tensor ready. The older Vulkan registry path retains lazy slab flushing. The paired before/after runs below used the same Turbo mode, unchanged catalog, Qwen 32B model, and `-b 512 -ub 512`. Model load is measured separately from context creation and prompt execution.

| Qwen 32B `pp512` (ms) | WP-06 host, Turbo | WP-07b host, Turbo |
| --- | ---: | ---: |
| Model load | 15,384.021 | 10,778.622 |
| Prompt wall (begin to ready) | 19,634.550 | 17,766.512 |
| NPU wait | 12,126.616 | 12,137.151 |
| Activation packing | 518.250 | 596.169 |
| Total cache flush | 2,535.822 | 262.972 |
| First-use weight flush | 2,267.491 | 0.000 |
| Other native | 530.147 | 859.626 |
| Outside native | 3,923.716 | 3,910.596 |

**G7B passed before kernel edits.** Both probes used 318 commands, one configuration, zero reloads and zero fallbacks. Prompt and first-decode logits matched byte for byte, including the banked WP-06 capture. The after run stayed at 18,327,820 KiB minimum `MemAvailable`, 986,580 KiB peak swap growth, and 15.833 GiB of PRIME plus reserves. The observed model load delta was −4,605.399 ms across single runs; page-cache and swap conditions were not controlled. Parallel `just test-rust` passed 19 tests, with two benchmark tests ignored.

The separate `llama-bench` `pp512` run took 17,126.001 ms, with 260.777 ms cache flushing and 0.000 ms first-use weight flushing. The comparable WP-06 `llama-bench` split was 19,814.439 ms, with 2,527.172 ms cache flushing (2,258.037 ms first-use weight).

The final host build uses a worker-local `SFENCE` to complete each worker's flushes and one caller `MFENCE` before publishing each tensor. The repeat on the unchanged catalog again produced bit-identical logits and zero first-use weight flush. The `pp512` repeat took 17,608.281 ms wall: 12,122.665 ms wait, 523.638 ms packing, 267.270 ms flushing, 771.966 ms other native, and 3,922.742 ms outside native. Model load took 25,332.445 ms in this repeat (+9,948.424 ms versus the WP-06 host sample above); the single-run load measurements varied substantially. Final parallel Rust tests passed 20 tests with two benchmark tests ignored.

## G7C — Two 64-token tiles per weight stream

The BFP16 candidate interleaves two existing ABI v3 activation tiles by K. Each worker consumes two existing 16-row activation FIFO elements, reuses its dequantized weight strip, and writes two 16-row output FIFO elements. A single 64-token tail uses the same configured program and DMA channels. The shim queues one group at a time: 10 transfers on 4×4 and 18 on 4×8. `M=512` uses four groups and streams 10 MiB of weights instead of 20 MiB at `K=N=2048`.

| Standalone layout | Per-core stack | Max L1 extent | Max MemTile extent | Warm HRX median (ms) | HRX TOPS | Effective weight GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4×4 | 8,192 B | 53,248 B | 330,240 B | 3.017543 | 1.423 | 3.475 |
| 4×8 | 8,192 B | 53,248 B | 330,240 B | 1.729696 | 2.483 | 6.062 |

Both `M=512` runs completed 20 warm HRX dispatches with minimum cosine `0.99996805`, matching the WP-05d fixture. The 4×4 run finished before the 4×8 dispatches. Linked ELFs contained no static data. The 16-row Peano operand-update inner loop had no accumulator spills. The effective bandwidth columns divide scheduled weight bytes by the measured HRX runtime.

The initial native stress wrapper expired after 24 of 25 commands returned successfully; journal checks showed no NPU timeout, and the device entered `D3hot`. The wrapper deadline was extended to account for CPU reference computation. A full compiler-unroll trial kept the L1 allocation within budget but spilled 256 bytes of accumulators in the 16-row inner loop and was rejected before dispatch.

Interleaving the two dequantized weight operands in K order removed the strided weight-operand reads and passed the same static and staged hardware checks. HRX `M=512` medians were 2.973028 ms on 4×4 and 1.703396 ms on 4×8 (1.445 and 2.521 TOPS). Native runtime verification returned all 20 alternating warm projections and the four tail checks, with one configuration, one command per projection, zero reloads, zero fallbacks and zero device timeouts. Both `M=512` cosines matched the WP-06 values (`0.999711866` and `0.997960674`); all 25 comparisons against the packed CPU BFP16 reference were `1.000000000`.

| Native `M=512` shape | Warm wait (ms) | Wait TOPS | Effective weight GB/s |
| --- | ---: | ---: | ---: |
| `K=N=2048` | 1.512177 | 2.840 | 6.934 |
| `K=5120, N=1024` | 1.843514 | 2.912 | 7.110 |

The three-deep activation-consumer FIFO experiment produced a byte-identical runtime PDI and instruction stream, so the original FIFO depth was retained. The repeated `K=N=2048` median was 1.507613 ms (2.849 TOPS).

**G7C passed the staged correctness and memory audits and missed the 3.0 TOPS target.** The selected catalog cut wait time by 32.6% compared with the unchanged Turbo catalog. The final full-model verification uses that catalog explicitly.

The compiled standalone transactions contain four retired groups: 200 operations on 4×4 and 360 on 4×8, with at most 10 and 18 outstanding shim transfers respectively. The 4×8 runtime template has 90 operations for one pair. The native driver instantiates and retires groups in one submission, using a shortened final group for an odd number of 64-token tiles.

The final back-to-back native sweep gave warm medians of 0.322045, 0.409693, 0.767159, and **1.496703 ms** at `M=64,128,256,512`, respectively (`K=N=2048`, 20 warm waits each). The busiest case was **2.870 TOPS**, still below 3.0.

## G7D — Full models with the interleaved BFP16 catalog

Prefill and decode workloads use `-b 512 -ub 512`. Power is the AMDGPU hwmon PPT estimate over the workload; package RAPL was unavailable. The WP-06 comparison uses its verified `ub512` runs. The three-model timings used the banked host build with a fence on each Rayon worker; the final single-`MFENCE` host was rerun for the Qwen 32B parity/split and the Muse extension.

Gemma reached **185.5123 PPL** on 20 WikiText-2 chunks, the same as WP-06 and 0.4726% below the banked 186.3932 stock PPL. The second prompt chunk's last successful NPU wait to the first dependent Vulkan submit took **0.190 ms** (WP-06: 0.185 ms; target: `<5 ms`).

| Model | Workload | WP-07 stock Vulkan tok/s / J/token | WP-06 hybrid tok/s / J/token | WP-07 hybrid tok/s / J/token | WP-07 hybrid commands |
| --- | --- | ---: | ---: | ---: | ---: |
| Gemma 4 E2B | pp512 | 664.752 / 0.0348 | 341.991 / 0.0723 | 435.194 / 0.0650 | 58 |
| Gemma 4 E2B | pp2048 | 1,827.850 / 0.0179 | 1,034.489 / 0.0261 | 1,246.471 / 0.0252 | 232 |
| Gemma 4 E2B | pp8192 | 1,666.725 / 0.0215 | 978.033 / 0.0310 | 1,180.659 / 0.0304 | 928 |
| Gemma 4 E2B | tg128 | 25.607 / 1.4029 | 21.412 / 1.5849 | 22.954 / 1.7910 | 0 |
| Qwen 27B | pp512 | 68.566 / 0.5035 | 52.301 / 0.6504 | 56.734 / 0.6993 | 69 |
| Qwen 27B | pp2048 | 72.867 / 0.5012 | 59.382 / 0.6373 | 65.906 / 0.5575 | 276 |
| Qwen 27B | tg128 | 2.322 / 13.7620 | 2.249 / 15.7643 | 2.182 / 16.4939 | 0 |
| Qwen 32B | pp512 | 57.374 / 0.6096 | 24.751 / 0.9522 | 38.066 / 0.7847 | 318 |
| Qwen 32B | pp2048 | 56.471 / 0.6431 | 32.046 / 0.7862 | 43.882 / 0.6975 | 1,272 |
| Qwen 32B | tg128 | 1.924 / 17.1838 | 1.741 / 20.6885 | 1.742 / 21.0419 | 0 |

Each hybrid sweep used a single context configuration with zero reloads, fallbacks, and device timeouts. Stock Vulkan had zero NPU submissions. Hybrid Qwen 32B peaked at **19,438,076 KiB PSS (18.54 GiB)** and **18,077,948 KiB minimum `MemAvailable` (17.24 GiB)**, with 345,824 KiB peak swap growth and **15.833 GiB PRIME plus reserves**. Hybrid Qwen 27B peaked at 16,366,869 KiB PSS, with 25,996,076 KiB minimum `MemAvailable`, 1,600 KiB swap growth, and 3.099 GiB PRIME plus reserves. Stock Qwen 32B peaked at 19,477,115 KiB PSS, 969,024 KiB swap growth, and 22,713,940 KiB minimum `MemAvailable`.

Separate profiled runs:

| Hybrid workload | Wall (ms) | NPU wait | Pack | Cache flush (weights) | Other native | Outside native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma `pp2048` | 2,425.535 | 583.672 | 143.771 | 54.240 (0) | 103.095 | 1,540.757 |
| Qwen 32B `pp512` | 13,265.138 | 7,873.383 | 495.747 | 268.854 (0) | 765.631 | 3,861.523 |
| Qwen 32B `pp2048` | 48,131.516 | 31,463.143 | 1,913.951 | 1,050.353 (0) | 1,290.955 | 12,413.115 |

Outside-native time includes Vulkan and llama scheduling. Qwen 32B `pp512` gained 53.8% throughput and used 17.6% less energy per token than WP-06. At `pp2048`, throughput improved 20.5% on Gemma, 11.0% on Qwen 27B, and 36.9% on Qwen 32B; estimated energy per token fell 3.4%, 12.5%, and 11.3%, respectively. All three decode rows used more PPT energy per token than in WP-06.

Stock Vulkan reproduced **186.3932 PPL** and passed **3,013/3,013 Vulkan `MUL_MAT` cases**. It remained faster on every workload in the three-model comparison. On the final single-`MFENCE` build, Vulkan passed all 3,013 cases again, and Gemma hybrid reproduced 185.5123 PPL with 2,560 commands and no fallbacks.

**G7D passed on the selected catalog.** The prefill gains, accuracy and handoff checks, large-model memory limits, and Vulkan conformance passed. The separate G7C throughput target remains open.

## Additional model — Muse-Glimmer-1.5-30B Q4_K_M

The local GGUF uses the `muse-glimmer` architecture with 52 layers. Each layer has Q4_K feed-forward gate and up projections at `K=6656, N=19968` and a down projection at `K=19968, N=6656`. The Muse test catalog adds those two shapes to the interleaved runtime manifest, using the same PDI and instruction template. Its Q8_0 attention tensors use Vulkan. The default catalog is unchanged.

The two synthetic `M=512` projections completed in 44.382 and 44.244 ms native wait, one command each with one configuration and no reload or fallback. Every output was finite. The sampled packed-BFP16 CPU comparison gave cosine `1.000000000` for both shapes; the sampled FP32-reference cosines were `0.997191018` and `0.997597194`, respectively.

Run the two synthetic projection checks with `verify-muse.sh`, then run the guarded stock and hybrid telemetry with `g7d.sh "$HOME/.cache/ggml-xdna/kernels/wp07-muse-runtime" muse-only`. The Muse sweep uses `pp512`, `pp2048`, and `tg128` with the same batch size and memory limits as the Qwen sweeps.

| Workload | Stock Vulkan tok/s | Hybrid tok/s | Stock PPT J/token | Hybrid PPT J/token | Hybrid commands |
| --- | ---: | ---: | ---: | ---: | ---: |
| pp512 | 73.546 | 46.773 | 0.4419 | 0.5327 | 153 |
| pp2048 | 73.952 | 57.724 | 0.4454 | 0.4232 | 612 |
| tg128 | 2.086 | 1.950 | 14.5414 | 14.3674 | 0 |

The hybrid run configured the NPU once, with no reloads, fallbacks, or device timeouts. Each 512-token microbatch offloaded three feed-forward projections in each of the first 51 layers. The last layer gathers only the requested output rows before its feed-forward block, so those projections stay on Vulkan at the configured 32-token threshold. Decode submitted no NPU commands.

The stock run peaked at 17,755,130 KiB PSS and 24,358,332 KiB minimum `MemAvailable`, with zero swap growth and zero PRIME mappings. Hybrid peaked at **18,962,914 KiB PSS (18.08 GiB)**, **21,487,468 KiB minimum `MemAvailable` (20.49 GiB)**, and **12.573 GiB PRIME plus reserves**, with zero swap growth. Stock Vulkan was faster on all three workloads; hybrid used **5.0% less PPT energy per token** on `pp2048`.

Raw timing, memory, command-count, clock, and ELF audit records are under `~/.cache/ggml-xdna/wp07-evidence/`. The main runtime catalog is `~/.cache/ggml-xdna/kernels/wp07-interleaved-runtime/`; the Muse-specific manifest is in `~/.cache/ggml-xdna/kernels/wp07-muse-runtime/`. The report's Vulkan source change is exported as [patch 0005](../patches/llama.cpp/0005-vk-flush-NPU-weights-during-repack.patch). Read-only power-mode queries still reported `TURBO` after the Muse runs.
