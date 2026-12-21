# WP-08 — `v0.2-bfp16` milestone and four-strip weight reuse

## G8-Tag — Verified WP-07 baseline

| Repository | Local tag | Commit SHA |
| --- | --- | --- |
| `ggml-xdna` | `v0.2-bfp16` | `53b3ead4970dff594c22b376cc00175ff5e771af` |
| `third_party/llama.cpp` | `v0.2-bfp16` | `e9280d7df438382323a3cea6174fbc915622f629` |

The verified changes were uncommitted at preflight, so they were committed locally before tagging. The submodule changes are confined to `ggml/src/ggml-vulkan/`, and patch `0005` passed `git apply --reverse --check`. Neither tag was pushed. The baseline measurements are in [report-wp07.md](report-wp07.md).

Read-only preflight returned `DRM_AMDXDNA_GET_POWER_MODE=4` (Turbo). `tuned` reported `throughput-performance`, with ThinkPad ACPI `performance` and AMD PMF `balanced`.

## G8A — Four 64-token strips per weight pass

Each worker decodes one Q4_XDNA2 tile into a 4,672-byte L1 workspace containing K-interleaved BFP16 operands and a validity record. It streams 16-row activation strips through its depth-two FIFO. The worker holds one 16-row result in the depth-one output FIFO and stages up to three other results in L1, then emits them sequentially after the full K reduction. The existing control header's first reserved word encodes the number of additional strips (0–3), preserving both wire layouts and the WP-07 paired control values.

| Standalone `M=512, K=N=2048` | Core L1 extent | Stack / static data | Max MemTile extent | Warm HRX median | HRX TOPS | Effective weight GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4×4 | 55,808 B | 8,192 / 0 B | 330,240 B | 1.939164 ms | 2.215 | 2.704 |
| 4×8 | 55,808 B | 8,192 / 0 B | 330,240 B | 1.155113 ms | 3.718 | 4.539 |

Each standalone configuration completed one warmup and 20 warm dispatches, with minimum FP32-reference cosine `0.99996805`. The 4×4 run preceded the 4×8 run. Core allocation and lock counts matched across both standalone builds and the runtime audit: 35,392 B of buffers per core, six locks per core, and 10 MemTile locks (12 on the activation ingress tile). Peano emitted no accumulator spills or reloads in the 16-row inner update loop. Both standalone layouts schedule two weight passes, or 5 MiB of scheduled weight traffic per dispatch. Parsing the compiled transactions confirmed a maximum of 10 queued shim transfers on 4×4 and 18 on 4×8, retiring each group before queuing another.

| M | WP-07 warm wait (ms) | WP-08 warm wait (ms) | WP-08 wait TOPS | WP-08 effective weight GB/s |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 0.322045 | 0.330595 | 1.624 | 7.929 |
| 128 | 0.409693 | 0.360972 | 2.975 | 7.262 |
| 256 | 0.767159 | 0.507792 | 4.229 | 5.162 |
| 512 | 1.496703 | 0.979043 | 4.387 | 5.355 |

The table uses the median of 20 warm native waits at `K=N=2048`. The `M=512` wait fell by **34.6%** versus WP-07. The separate 20-warm alternating-shape stress run measured **1.041465 ms / 4.124 TOPS** for `(2048,2048)` and **1.153205 ms / 4.655 TOPS** for `(5120,1024)`; effective weight bandwidth was 5.034 and 5.683 GB/s respectively.

**G8A passed.** All 33 stress projections (one warmup, 20 alternating warm projections, and both shapes at `M=64,128,192,256,320,512`) matched the packed-BFP16 CPU reference at `1.000000000` cosine. There was one `EXEC_CMD` per projection and one configuration, with zero reloads, fallbacks, and timeouts.

The single-run tail waits (ms) in the same context were:

| M | `(2048,2048)` | `(5120,1024)` |
| ---: | ---: | ---: |
| 64 | 0.390062 | 0.395332 |
| 128 | 0.384492 | 0.453291 |
| 192 | 0.474861 | 0.544462 |
| 256 | 0.559400 | 0.600226 |
| 320 | 0.848222 | 0.973317 |
| 512 | 1.054329 | 1.170116 |

## G8B — Default catalog and full-model verification

The argument-free catalog build reproduced the audited `wp08-m256-runtime` manifest, PDI, instructions, and kernel object byte for byte. It was installed at `~/.cache/ggml-xdna/kernels/` and selected via `GGML_XDNA_KERNEL_DIR=auto`. Both Muse projection shapes are in its 25-entry allowlist. The previous default files that would have been overwritten are archived under `~/.cache/ggml-xdna/wp08-evidence/previous-default/`.

Same-build stock Vulkan and hybrid telemetry use `-b 512 -ub 512` with one timed repetition. PPT is the AMDGPU hwmon estimate over the timed workload. Profiled wall-time splits are separate runs; outside-native time includes Vulkan and scheduling.

Gemma's 20-chunk WikiText-2 PPL was **185.5123** hybrid and **186.3932** stock (−0.4726%), reproducing WP-07. The final warm NPU-to-Vulkan handoff was **0.170 ms**, versus 0.190 ms in WP-07. Parallel `just test-rust` passed 20 tests (two benchmarks ignored); Vulkan passed **3,013/3,013** `MUL_MAT` cases.

Both Muse shapes also passed with the installed default: sampled packed-BFP16 CPU cosines were `1.000000000`, agreeing with WP-07, with one command per projection and a single context. Native waits in this two-dispatch probe were 27.230 ms for `(6656,19968)` and 25.870 ms for `(19968,6656)`, versus 44.382 and 44.244 ms in the WP-07 probe.

| Model | Workload | Same-build stock tok/s / J/token | WP-07 hybrid tok/s / J/token | WP-08 hybrid tok/s / J/token | WP-08 hybrid commands |
| --- | --- | ---: | ---: | ---: | ---: |
| Gemma 4 E2B | `pp512` | 676.160 / 0.0394 | 435.194 / 0.0650 | 378.329 / 0.0735 | 58 |
| Gemma 4 E2B | `pp2048` | 1,835.318 / 0.0195 | 1,246.471 / 0.0252 | 1,336.479 / 0.0223 | 232 |
| Gemma 4 E2B | `pp8192` | 1,671.420 / 0.0260 | 1,180.659 / 0.0304 | 1,308.382 / 0.0269 | 928 |
| Gemma 4 E2B | `tg128` | 25.682 / 1.5256 | 22.954 / 1.7910 | 23.489 / 1.5795 | 0 |
| Qwen 27B | `pp512` | 65.017 / 0.4220 | 56.734 / 0.6993 | 61.768 / 0.4399 | 69 |
| Qwen 27B | `pp2048` | 68.590 / 0.4084 | 65.906 / 0.5575 | 68.563 / 0.4073 | 276 |
| Qwen 27B | `tg128` | 2.285 / 12.1616 | 2.182 / 16.4939 | 2.300 / 12.1121 | 0 |
| Qwen 32B | `pp512` | 57.249 / 0.6665 | 38.066 / 0.7847 | 51.293 / 0.5647 | 318 |
| Qwen 32B | `pp2048` | 56.468 / 0.6596 | 43.882 / 0.6975 | 59.884 / 0.4845 | 1,272 |
| Qwen 32B | `tg128` | 1.917 / 17.4898 | 1.742 / 21.0419 | 1.762 / 16.9094 | 0 |
| Muse-Glimmer 30B | `pp512` | 69.870 / 0.3954 | 46.773 / 0.5327 | 73.030 / 0.3500 | 153 |
| Muse-Glimmer 30B | `pp2048` | 71.226 / 0.3939 | 57.724 / 0.4232 | 82.368 / 0.3149 | 612 |
| Muse-Glimmer 30B | `tg128` | 2.115 / 13.2371 | 1.950 / 14.3674 | 2.005 / 13.9009 | 0 |

Hybrid `pp2048` speedups over WP-07 were **7.2%** for Gemma, **4.0%** for Qwen 27B, **36.5%** for Qwen 32B, and **42.7%** for Muse. Compared with same-build stock Vulkan, Qwen 32B and Muse were **6.1%** and **15.6%** faster, respectively, on `pp2048`, and used **26.5%** and **20.1%** less PPT energy per token. Gemma's cold `pp512` was slower than WP-07 in this sweep.

| Workload | Backend | Wall (ms) | NPU wait | Pack | Cache flush (weights) | Other native | Outside native |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma `pp2048` | Stock Vulkan | 1,115.883 | 0 | 0 | 0 | 0 | 1,115.883 |
| Gemma `pp2048` | WP-07 hybrid | 2,425.535 | 583.672 | 143.771 | 54.240 (0) | 103.095 | 1,540.757 |
| Gemma `pp2048` | WP-08 hybrid | 2,336.926 | 411.222 | 124.516 | 55.779 (0) | 135.857 | 1,609.552 |
| Qwen 32B `pp512` | Stock Vulkan | 8,943.418 | 0 | 0 | 0 | 0 | 8,943.418 |
| Qwen 32B `pp512` | WP-07 hybrid | 13,265.138 | 7,873.383 | 495.747 | 268.854 (0) | 765.631 | 3,861.523 |
| Qwen 32B `pp512` | WP-08 hybrid | 11,003.303 | 4,821.354 | 446.727 | 264.280 (0) | 843.317 | 4,627.624 |
| Qwen 32B `pp2048` | Stock Vulkan | 36,268.339 | 0 | 0 | 0 | 0 | 36,268.339 |
| Qwen 32B `pp2048` | WP-07 hybrid | 48,131.516 | 31,463.143 | 1,913.951 | 1,050.353 (0) | 1,290.955 | 12,413.115 |
| Qwen 32B `pp2048` | WP-08 hybrid | 36,349.484 | 19,277.357 | 1,782.495 | 1,042.227 (0) | 1,392.694 | 12,854.712 |

Qwen 32B's profiled `pp2048` wall time dropped **24.5%** versus WP-07 (48,131.516 ms), and its native wait dropped **38.7%** (31,463.143 ms). First-use weight flush remained zero in both profiled 32B runs.

In the telemetry sweep, Qwen 32B `pp2048` was **36.5% faster than WP-07**, **6.1% faster than stock Vulkan**, and used **26.5% less PPT energy per token than stock**. Its hybrid peak PSS was **20,788,357 KiB (19.83 GiB)**, minimum `MemAvailable` was **18,253,856 KiB (17.41 GiB)**, peak swap growth was 919,464 KiB, and peak PRIME plus reserves was **15.833 GiB**. The stock run peaked at 19,490,546 KiB PSS, with 22,384,540 KiB minimum `MemAvailable`, 55,920 KiB peak swap growth, and zero PRIME mappings.

| Model | Backend | Peak PSS (KiB) | Min `MemAvailable` (KiB) | Peak swap growth (KiB) | PRIME plus reserves (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Gemma 4 E2B | Stock Vulkan | 2,017,941 | 34,597,772 | 0 | 0 |
| Gemma 4 E2B | WP-07 hybrid | 3,670,927 | 33,310,584 | 0 | 1.517 |
| Gemma 4 E2B | WP-08 hybrid | 3,671,174 | 32,918,324 | 0 | 1.517 |
| Qwen 27B | Stock Vulkan (retry) | 16,319,968 | 27,028,752 | 144,648 | 0 |
| Qwen 27B | WP-07 hybrid | 16,366,869 | 25,996,076 | 1,600 | 3.099 |
| Qwen 27B | WP-08 hybrid | 16,320,569 | 26,476,024 | 104 | 3.099 |
| Qwen 32B | Stock Vulkan | 19,490,546 | 22,384,540 | 55,920 | 0 |
| Qwen 32B | WP-07 hybrid | 19,438,076 | 18,077,948 | 345,824 | 15.833 |
| Qwen 32B | WP-08 hybrid | 20,788,357 | 18,253,856 | 919,464 | 15.833 |
| Muse-Glimmer 30B | Stock Vulkan | 18,249,981 | 24,212,452 | 20,240 | 0 |
| Muse-Glimmer 30B | WP-07 hybrid | 18,962,914 | 21,487,468 | 0 | 12.573 |
| Muse-Glimmer 30B | WP-08 hybrid | 19,499,873 | 21,740,144 | 0 | 12.573 |

The first Qwen 27B stock attempt was stopped by the memory guard at 1,072,124 KiB swap growth. The completed retry supplied the stock results above. All accepted large-model runs stayed within the 5 GiB available-memory floor, 1 GiB swap-growth limit, and 18 GiB PRIME ceiling.

**G8B passed.** All four hybrid telemetry sweeps used one configuration, with zero reloads, fallbacks, or device timeouts. The separate synthetic NaN check triggered the intended Vulkan fallback in both sampled and full watchdog modes. A read-only query after the full-model suite still reported Turbo.

## Reproduction

The raw build, audit, dispatch, and telemetry records are banked in `~/.cache/ggml-xdna/wp08-evidence/`. The staged artifact is `~/.cache/ggml-xdna/kernels/wp08-m256-runtime/`; `just build-kernels` now builds the same catalog by default. The evidence contains the staged HRX wrapper, native stress probe and warm-wait sweep, guarded full-model runner, and telemetry summary script.
