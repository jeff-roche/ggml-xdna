# WP-06 — Host dispatch overhead and 4×8 BFP16 waits

Hardware: AMD Ryzen AI 7 PRO 350, Radeon 860M (RADV), and eight-column XDNA 2. Baseline: [WP-05e](report-wp05e.md), Vulkan build `a80e7300c`, banked `wp05d-runtime-bfp16` kernel catalog. WP-06a used the same catalog throughout. Logs, timing samples, and repro scripts are in `/tmp/opencode/ggml-xdna-wp06/`; a persistent copy is in `~/.cache/ggml-xdna/wp06-evidence/`.

## G6A — Host checkpoint

The runtime flushes immutable weights at first use, keyed by dma-buf slab identity. PRIME window eviction does not clear that state; Vulkan's allocation-release callback does. Subsequent dispatches flush the activation range and the output ranges they touch. A CPU mapping for activation packing is reused, and the trace logs PRIME high-water marks instead of printing the same usage at each projection. The default `GGML_XDNA_WATCHDOG=sampled` checks every row and 64-column tile, preserving the first-lane NaN sentinel check for every 16-row array worker. `full` checks all values; `off` skips the numerical check. Synthetic NaN tests exercise both enabled modes.

The guarded Qwen 32B `pp512` probe at `-b 512 -ub 128` saved byte-identical prompt and first-decode logits for WP-05e and WP-06a (`cmp`, 1,216,512 bytes). The first WP-06a attempt was stopped during loading at 1,048,880 KiB swap growth; its guarded retry completed. No benchmark result uses the interrupted run.

| Profiled workload | Wall (ms) | NPU wait | Pack | Cache flush (first-use weights) | Other native | Outside native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma `pp2048`, WP-05e `ub512` | 2,868.790 | 878.639 | 133.183 | 175.362 | 256.612 | 1,424.994 |
| Gemma `pp2048`, WP-06a `ub512` | 2,956.008 | 877.149 | 141.243 | 190.550 (131.382) | 273.953 | 1,473.113 |
| 32B `pp512`, WP-05e `ub128` repeated control | 20,253.613 | 12,229.678 | 626.872 | 1,633.647 | 1,863.134 | 3,900.282 |
| 32B `pp512`, WP-06a `ub128` matched probe | 19,312.582 | 12,241.659 | 677.407 | 2,609.641 (2,306.923) | 628.958 | 3,154.917 |
| 32B `pp512`, WP-06a `ub512` bench | 20,426.137 | 12,125.312 | 525.775 | 2,605.184 (2,343.573) | 538.471 | 4,631.395 |
| 32B `pp2048`, WP-06a `ub512` bench | 64,273.155 | 48,497.942 | 2,096.571 | 1,071.208 (0) | 779.521 | 11,827.913 |

Outside native includes Vulkan and llama scheduling. At 32B `pp512 -ub 512`, other native includes 136.053 ms BO lookup/binding, 25.219 ms scratch sync, 0.794 ms DMA BD patching, 0.878 ms instruction sync, 138.105 ms watchdog and 3.119 ms trace logging. At Gemma `pp2048` these were 10.397, 6.611, 0.493, 0.528, 32.781 and 1.806 ms, respectively. Timing excludes the cost of writing the profiling lines themselves.

| Model | `-ub` | `pp512` tok/s / EXEC_CMD | `pp2048` tok/s / EXEC_CMD | Min `MemAvailable` (KiB) | Peak swap growth (KiB) | PRIME + reserves (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 27B | 512 | 46.874 / 69 | 59.112 / 276 | 25,445,364 | 0 | 3.099 |
| Qwen 32B | 512 | 25.066 / 318 | 31.864 / 1,272 | 18,299,288 | 710,436 | 15.833 |

Both large-model sweeps used one configuration with zero reloads, fallbacks, and timeouts. No AMDGPU ring timeout appeared, so neither model needed an `-ub 256` retry. The guarded WP-06a 32B `ub128` parity run had 18,707,004 KiB minimum available memory, 19,940 KiB peak swap growth, and 15.601 GiB PRIME plus reserves.

**Checkpoint: parity, command count, memory, and the 32B `pp512` other-native budget passed. The cache-flush and wall-time gates did not.** The matched 32B probe improved by **4.65%**. 32B `pp512` spent **261.612 ms** flushing touched activation/output ranges at `ub512`, plus **2,343.573 ms** flushing weights once. That misses 200 ms even if the cold weight flush is excluded. `ub512` completed both prompt sizes, so there is no observed microbatch limit to account for missing the 20% wall-time target.

## G6B-0 — Unchanged 4×8 catalog

Twenty warm timeline waits per shape, `K=N=2048`; one `EXEC_CMD` per dispatch, one configuration across the sweep. Effective weight bandwidth divides scheduled DDR weight bytes (2.5 MiB per 64-token block) by timeline wait. It is end-to-end delivered bandwidth, not a standalone measurement of the DDR controller.

| M | Warm median wait (ms) | Wait TOPS | Effective DDR weight GB/s |
| ---: | ---: | ---: | ---: |
| 64 | 0.351019 | 1.529 | 7.468 |
| 128 | 0.611858 | 1.755 | 8.569 |
| 256 | 1.158804 | 1.853 | 9.049 |
| 512 | 2.279267 | 1.884 | 9.201 |

`DRM_AMDXDNA_QUERY_CLOCK_METADATA` on the unchanged catalog reported a median MP-NPU clock of 930 MHz over a two-second loaded sample, rising to 1,153 MHz at the end; H Clock reached 1,673 MHz. On unloading, MP-NPU fell to 448 MHz. Clock telemetry is sampled separately to avoid instrumenting the measured wait. At 930–1,153 MHz, extrapolating the isolated WP-05d 148,234-cycle single-core probe to the equivalent work per array core gives about 1.03–1.28 ms at M=512. Array scheduling, FIFO waits, and differences in 16-row vs. 64-row utilization limit the comparison.

Wait grew by about 0.275 ms per additional 64 rows, while the fixed intercept was about 0.07 ms. The growth combines worker execution, repeated DDR reads, and block-boundary shim retirement. Host DMA patching was under 1 ms across all 318 commands on 32B and cannot explain this per-command wait. Effective weight bandwidth flattened at about 9.2 GB/s, which does not by itself show DDR saturation. The two-block trial kept the weights and worker code identical to test the contribution of the retirement barriers.

## G6B-1 — Two-block shim overlap

The 4×4 candidate changed only the IRON shim task-group depth from one to two. The rebuilt instruction stream was identical to the candidate's saved stream. The linked ELFs and physical allocation passed the memory audit: each core had 22,528 bytes of FIFO payload, an 8,192-byte stack, no static data, a 53,248-byte L1 address extent (52 KiB), and six locks. The largest visible call chain in the ELF stack-size records used 3,392 bytes. The first MemTile extent was 330,240 bytes; the other three were 199,168 bytes. The transaction queued two groups (20 transfers) before the first wait, versus 10 transfers in the control. The two outstanding groups used distinct BD IDs on the same channels.

**The 4×4 candidate timed out at the HRX synchronization limit of 10 s before it produced a verification result.** No 4×8 overlap dispatch was attempted. The HRX process stopped; `overlap-4col-dmesg.log` captured the kernel journal and `overlap-4col-fault-elf.log` retained the ELF diagnostics. The journal contained no new `amdxdna` fault or TDR line in this interval. Passing the L1 audit rules out exceeding the static allocation limits, but does not isolate the queue or lock state at the hang.

The task-group change was removed. A bounded recovery probe with the unchanged WP-05d catalog submitted its first native `EXEC_CMD`, failed to complete the wait within 15 s, and was stopped. Its immediate journal capture was empty. A delayed kernel TDR appeared during the stock-only Qwen 27B run, which submitted zero NPU commands:

```text
Dec 20 15:50:53 jeroche-fedlap kernel: amdxdna 0000:c5:00.1: [drm] *ERROR* aie2_tdr_detect: TDR timeout detected
```

The firmware report had context ID 14, DPU PC and transaction op ID `0xffffffff`, and fatal error type `0x0` (`final-qwen27-stock-kernel.log`). After the delayed TDRs and a verified runtime suspend (`D3hot`), the unchanged 4×8 catalog recovered. The pinned catalog, PDI, instructions, and object match the WP-05e argument-free BFP16 build byte for byte. Six `M=512` projections successfully alternated `(2048,2048)` and `(5120,1024)`: one `EXEC_CMD` each, one configuration, zero reloads, zero fallbacks and zero timeouts. FP32-reference cosines matched the WP-05d values `0.999711866` and `0.997960674`; both were `1.000000000` against the packed-operand CPU reference. Warm median waits were 2.285 and 2.885 ms, respectively.

G6B-1 did not pass. The overlap candidate did not reach a 4×8 run, the 20-warm-dispatch acceptance test, or 3.0 TOPS. The full-model rerun uses the retained WP-05d shim sequence.

## G6C — Full-model verification

The full-model runs use `-b 512 -ub 512` on both backends, with one repetition per workload and no benchmark warmup. PPT is the AMDGPU package-power estimate from hwmon over the timed workload; package RAPL was unavailable. In the earlier G6A 32B `ub512` prompt sweep, peak sampled PSS was **20,087,890 KiB (19.16 GiB)** and minimum `MemAvailable` was **18,299,288 KiB (17.45 GiB)**.

Parallel Rust verification passed **18 tests** (two hardware-dependent benchmarks ignored), including the sampled/full NaN injection test. An end-to-end synthetic Q4_K projection with a NaN weight scale completed one NPU command and triggered the watchdog and Vulkan fallback in both modes (`watchdog-sampled.log`, `watchdog-full.log`). The release build passed. Vulkan passed **3,013/3,013 `MUL_MAT`** cases, including a final rerun with only `GGML_XDNA_MIN_TOKENS=999999` and the catalog variable unset (`final-vulkan-exact.log`).

Gemma hybrid PPL was **185.5123** versus **186.3932** on stock Vulkan (−0.4726%, passes the one-sided +1.0% limit). The 20-chunk hybrid run completed 2,560 commands and zero reloads or fallbacks. The warmed Gemma probe's final NPU-to-Vulkan submit handoff was **0.185 ms** on the second 512-token chunk (target `<5 ms`), and 0.324 ms on the first. The longest internal transition was 32.676 ms; the gate measures the final transition.

| Model | Workload | WP-05e hybrid tok/s / J/token | WP-06 stock tok/s / J/token | WP-06 hybrid tok/s / J/token | WP-06 hybrid EXEC_CMD |
| --- | --- | ---: | ---: | ---: | ---: |
| Gemma 4 E2B | pp512 | 363.715 / 0.0726 | 665.163 / 0.0366 | 341.991 / 0.0723 | 58 |
| Gemma 4 E2B | pp2048 | 926.182 / 0.0291 | 1,830.100 / 0.0192 | 1,034.489 / 0.0261 | 232 |
| Gemma 4 E2B | pp8192 | 877.735 / 0.0333 | 1,664.346 / 0.0268 | 978.033 / 0.0310 | 928 |
| Gemma 4 E2B | tg128 | 21.417 / 1.5780 | 25.735 / 1.5939 | 21.412 / 1.5849 | 0 |
| Qwen 27B | pp512 | 51.894 / 0.6926 | 70.822 / 0.5817 | 52.301 / 0.6504 | 69 |
| Qwen 27B | pp2048 | 55.918 / 0.6491 | 68.472 / 0.5352 | 59.382 / 0.6373 | 276 |
| Qwen 27B | tg128 | 2.269 / 15.3970 | 2.379 / 15.0981 | 2.249 / 15.7643 | 0 |
| Qwen 32B | pp512 | 24.369 / 1.0153 | 58.135 / 0.6926 | 24.751 / 0.9522 | 318 |
| Qwen 32B | pp2048 | 25.972 / 0.9279 | 57.187 / 0.6686 | 32.046 / 0.7862 | 1,272 |
| Qwen 32B | tg128 | 1.769 / 19.7850 | 1.933 / 18.1654 | 1.741 / 20.6885 | 0 |

The WP-05e large-model rows used `-ub 128`; the WP-06 large-model sweeps used `-ub 512`. The WP-05e Gemma rows already used `-ub 512`. Each hybrid sweep used one context configuration, with zero reloads, fallbacks, and timeouts. Stock Vulkan led throughput on all workloads. Compared with WP-05e hybrid, WP-06 hybrid improved `pp2048` throughput by 11.7% on Gemma, 6.2% on Qwen 27B, and 23.4% on Qwen 32B.

The Qwen 27B stock process completed all workloads with minimum `MemAvailable` of 25,742,208 KiB, peak swap growth of 4,188 KiB, and zero PRIME usage. The wrapper stopped the sweep after observing the delayed NPU TDR; the listed measurements came from the completed Vulkan-only process. The 27B hybrid sweep completed with minimum `MemAvailable` of 26,160,332 KiB, 873,540 KiB peak swap growth, 3.099 GiB PRIME plus reserves, and one context configuration.

The first 32B stock attempt was stopped by the guard at 1,113,412 KiB swap growth. The guarded retry completed at 22,470,272 KiB minimum `MemAvailable`, 1,276 KiB peak swap growth, 19,418,998 KiB peak sampled PSS, and zero PRIME usage. The wrapper captured a second delayed NPU TDR at `15:54:47` (context 15); the 32B stock process completed all workloads with zero NPU submissions.

The final 32B hybrid sweep peaked at **20,233,206 KiB PSS (19.30 GiB)**, with **18,227,212 KiB minimum `MemAvailable` (17.38 GiB)**, 652,712 KiB peak swap growth, and 15.833 GiB PRIME plus reserves. The separate 32B split run had 18,634,384 KiB minimum `MemAvailable` and 151,932 KiB swap growth.

Separate profiles on the final host build:

| Workload | Wall (ms) | NPU wait | Pack | Cache flush (first-use weights) | Other native | Outside native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma `pp2048`, `ub512` | 2,925.968 | 878.660 | 146.189 | 200.682 (140.896) | 124.198 | 1,576.240 |
| Qwen 32B `pp512`, `ub512` | 19,814.439 | 12,128.310 | 520.870 | 2,527.172 (2,258.037) | 527.323 | 4,110.763 |

**G6C passed on the retained BFP16 catalog.** The full-model results do not change the missed G6A cache-flush and wall-time targets or the failed G6B-1 overlap trial.

Verification commands and raw records:

- `just test-rust` with the default parallel runner (`final-test-rust.log`).
- `bash /tmp/opencode/ggml-xdna-wp06/diagnostics.sh` for the native shape sweep. `clocks.c` uses the clock metadata ioctl alongside a separate dispatch loop.
- `bash /tmp/opencode/ggml-xdna-wp06/g6c.sh` for full telemetry, guarded large-model runs, and conformance. The stock-only branch runs with the catalog unset, the shared path disabled, and `GGML_XDNA_BENCH_UBATCH=512`.
