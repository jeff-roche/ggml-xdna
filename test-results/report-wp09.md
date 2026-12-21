# WP-09 — `v0.3-hybrid-win` and shared-input co-dispatch

## G9-Tag — WP-08 milestone

| Repository | Local tag | Commit |
| --- | --- | --- |
| `ggml-xdna` | `v0.3-hybrid-win` | `4a68d14261d34ec2a4e91b8bbfad34cf3d88d44b` |
| `third_party/llama.cpp` | `v0.3-hybrid-win` | `e9280d7df438382323a3cea6174fbc915622f629` |

The verified WP-08 changes were committed before tagging. The submodule diff was confined to `ggml/src/ggml-vulkan/`, and patch `0005` passed the reverse-apply check. Neither tag was pushed. The default WP-08 catalog's manifest, PDI, instructions, and object were checksummed before the run. The read-only `DRM_AMDXDNA_GET_POWER_MODE` query reported `4` (`TURBO`). `tuned` reported `throughput-performance`; the ThinkPad ACPI provider reported `performance` and AMD PMF reported `balanced`, the same readouts as WP-08.

## G9A — Dispatch audit

WP-08 already batches some adjacent siblings with RMSNorm inputs. Its native traces show 152 group calls for 232 Gemma `pp2048` commands and 1,020 for 1,272 Qwen 32B `pp2048` commands. Counting every NPU command as a separate WP-08 Vulkan boundary would overstate the baseline. The Vulkan path submits the preceding GPU range, then uses a separate fence-only queue submission and wait when work is pending (nonserialized path).

WP-09 brings eligible same-input siblings together after Vulkan has chosen its node order and before graph allocation. It leaves Vulkan nodes in their existing relative order, and checks for producer, consumer, and storage dependencies before moving a projection. Each native group packs and flushes its common input once per scratch block. Reuse is scoped to the group and block, so a new graph, a new microbatch, or a return to Vulkan cannot inherit a stale scratch entry. For siblings with different output widths, only the control headers are updated and flushed; the packed payload is unchanged.

For a CPU handoff, the final Vulkan compute submission can signal the fence directly when transfer-queue dependencies are accounted for. Within a native group, the CPU flushes and checks a completed output while the next sibling command runs on disjoint storage. The current command always retires before a failed watchdog can return control to Vulkan. Queue depth remained **1**; depth 2 was not tested.

Prompt and first-decode logit dumps matched WP-08 byte for byte on both models:

| Probe | SHA-256 (both versions) |
| --- | --- |
| Gemma, 1,024 prompt tokens | `adce88ab4de15ace1c57ac32882b3b8499d9001d33a9cb2dbea638720716a356` |
| Qwen 32B, 512 prompt tokens | `371d5bf4546c4a6efb437db7d6372a5830c0d7522a0d858e3ca203779d31008b` |

| Workload | NPU commands | WP-08 pack hits | WP-09 pack hits | Vulkan-to-NPU handoffs, WP-08 → WP-09 | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gemma `pp2048` | 232 | 80 (34.48%) | 80 (34.48%) | 152 → 152 | 0.00% |
| Qwen 32B `pp512` | 318 | 63 (19.81%) | 159 (50.00%) | 255 → 159 | 37.65% |
| Qwen 32B `pp2048` | 1,272 | 252 (19.81%) | 636 (50.00%) | 1,020 → 636 | 37.65% |
| Muse 30B `pp2048` | 612 | 204 (33.33%) | 204 (33.33%) | 408 → 408 | 0.00% |

A handoff is one native command burst after Vulkan work. The `pp2048` ioctl audit independently confirmed the burst counts for Gemma and Qwen 32B. Their AMDGPU command-submission counts fell from 400 to 348 and from 1,726 to 1,274, respectively; those counts include Vulkan-only submits within a range and are separate from handoff counts. Muse already dispatches every eligible gate/up pair together; each down projection consumes the new SwiGLU output, yielding one reusable pack for every three NPU commands.

**G9A was partially met.** Qwen 32B exceeded both 35% targets. Gemma and Muse reused the same number of inputs as the baseline and missed both targets. The byte comparisons and cache hit/miss and invalidation tests passed. The profiled runs each used a single configuration, with no reloads, fallbacks, or timeouts.

### Prefill wall-time split

These profiled runs use `-b 512 -ub 512`. NPU wait is time in the timeline-wait ioctl, which starts after any overlapped host work. Other native is the remaining native elapsed time after subtracting wait, pack, and cache flush. Outside native includes Vulkan execution, graph recording, fence waits, and scheduling. First-use weight flush was zero in all six hybrid runs.

| Workload | Build | Wall (ms) | NPU wait | Pack | Cache flush | Other native | Outside native |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma `pp2048` | WP-08 | 2,336.926 | 411.222 | 124.516 | 55.779 | 135.857 | 1,609.552 |
| Gemma `pp2048` | WP-09 | 2,117.582 | 376.862 | 122.206 | 53.578 | 111.887 | 1,453.050 |
| Gemma `pp2048` | Delta | −219.344 | −34.360 | −2.310 | −2.201 | −23.970 | −156.502 |
| Qwen 32B `pp512` | WP-08 | 11,003.303 | 4,821.354 | 446.727 | 264.280 | 843.317 | 4,627.624 |
| Qwen 32B `pp512` | WP-09 | 9,937.308 | 4,666.248 | 329.143 | 269.559 | 788.365 | 3,883.992 |
| Qwen 32B `pp512` | Delta | −1,065.995 | −155.106 | −117.584 | +5.279 | −54.952 | −743.632 |
| Qwen 32B `pp2048` | WP-08 | 36,349.484 | 19,277.357 | 1,782.495 | 1,042.227 | 1,392.694 | 12,854.712 |
| Qwen 32B `pp2048` | WP-09 | 34,632.937 | 18,637.512 | 1,321.532 | 1,054.330 | 1,369.069 | 12,250.494 |
| Qwen 32B `pp2048` | Delta | −1,716.547 | −639.845 | −460.963 | +12.103 | −23.625 | −604.218 |

The overlap callback spent 32.922 ms in Gemma `pp2048`, 158.867 ms in Qwen 32B `pp512`, and 637.803 ms in Qwen 32B `pp2048`. These durations are already included in the native phases above. Gemma's outside-native time was still 337.167 ms above WP-08 stock Vulkan's entire profiled workload.

## G9B — Same-build stock controls and hybrid telemetry

The telemetry runs use `-b 512 -ub 512`, one timed repetition, and `GGML_XDNA_KERNEL_DIR=auto` for hybrid. Stock runs use the same WP-09 build with shared repacking and native prefill disabled. WP-08 hybrid figures are from [report-wp08.md](report-wp08.md). PPT is the AMDGPU hwmon estimate over each timed workload.

| Model | Workload | Stock tok/s / J/token | WP-08 hybrid tok/s / J/token | WP-09 hybrid tok/s / J/token | WP-09 NPU commands |
| --- | --- | ---: | ---: | ---: | ---: |
| Gemma 4 E2B | `pp512` | 660.523 / 0.0422 | 378.329 / 0.0735 | 490.108 / 0.0613 | 58 |
| Gemma 4 E2B | `pp2048` | 1,830.276 / 0.0196 | 1,336.479 / 0.0223 | 1,486.936 / 0.0214 | 232 |
| Gemma 4 E2B | `pp8192` | 1,653.153 / 0.0241 | 1,308.382 / 0.0269 | 1,366.377 / 0.0268 | 928 |
| Gemma 4 E2B | `tg128` | 25.472 / 1.4991 | 23.489 / 1.5795 | 23.449 / 1.5968 | 0 |
| Qwen 27B | `pp512` | 65.999 / 0.4204 | 61.768 / 0.4399 | 63.936 / 0.4285 | 69 |
| Qwen 27B | `pp2048` | 68.477 / 0.4090 | 68.563 / 0.4073 | 68.653 / 0.4069 | 276 |
| Qwen 27B | `tg128` | 2.336 / 11.9026 | 2.300 / 12.1121 | 2.299 / 12.1247 | 0 |
| Qwen 32B | `pp512` | 57.091 / 0.6333 | 51.293 / 0.5647 | 52.048 / 0.5272 | 318 |
| Qwen 32B | `pp2048` | 56.695 / 0.6368 | 59.884 / 0.4845 | 61.947 / 0.4374 | 1,272 |
| Qwen 32B | `tg128` | 1.899 / 17.1638 | 1.762 / 16.9094 | 1.764 / 15.8916 | 0 |
| Muse-Glimmer 30B | `pp512` | 69.636 / 0.3979 | 73.030 / 0.3500 | 71.116 / 0.3508 | 153 |
| Muse-Glimmer 30B | `pp2048` | 70.852 / 0.3953 | 82.368 / 0.3149 | 82.570 / 0.3100 | 612 |
| Muse-Glimmer 30B | `tg128` | 2.155 / 12.9234 | 2.005 / 13.9009 | 2.017 / 13.8228 | 0 |

| `pp2048` change vs. WP-08 hybrid | Throughput | PPT J/token |
| --- | ---: | ---: |
| Gemma 4 E2B | +11.26% | −4.04% |
| Qwen 27B | +0.13% | −0.10% |
| Qwen 32B | +3.44% | −9.72% |
| Muse-Glimmer 30B | +0.25% | −1.56% |

Compared with same-build stock Vulkan at `pp2048`, Qwen 32B was **9.3% faster** at **31.3% less PPT energy per token**, and Muse was **16.5% faster** at **21.6% less**. All four runs moved in the intended direction versus WP-08. The single-repetition throughput changes for Qwen 27B and Muse are too small to establish repeatable speedups. Gemma and Qwen 32B missed the 1,500 and 64 tok/s targets, respectively.

| Gemma validation | Stock Vulkan | WP-08 hybrid | WP-09 hybrid |
| --- | ---: | ---: | ---: |
| WikiText-2 PPL, 20 chunks | 186.3932 | 185.5123 | 185.5123 |
| Final warm NPU-to-Vulkan handoff | N/A | 0.170 ms | 0.185 ms |

The final warm handoff was below 5 ms, and hybrid PPL was 0.473% below same-build stock. Both sampled and full watchdog probes injected a nonfinite operand into the first sibling. Both commands retired, and the watchdog triggered Vulkan fallback. `just test-rust` passed 21 tests (two benchmarks ignored), and Vulkan passed **3,013/3,013** `MUL_MAT` cases.

| Model | Build | Peak `Pss:` (KiB) | Min `MemAvailable` (KiB) | Peak swap growth (KiB) | PRIME plus reserves (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Gemma 4 E2B | Stock Vulkan | 2,018,466 | 35,012,608 | 0 | 0 |
| Gemma 4 E2B | WP-08 hybrid | 3,671,174 | 32,918,324 | 0 | 1.517 |
| Gemma 4 E2B | WP-09 hybrid | 3,671,833 | 33,463,436 | 0 | 1.517 |
| Qwen 27B | Stock Vulkan | 16,023,684 | 26,689,952 | 256,160 | 0 |
| Qwen 27B | WP-08 hybrid | 16,320,569 | 26,476,024 | 104 | 3.099 |
| Qwen 27B | WP-09 hybrid | 16,413,852 | 26,124,584 | 0 | 3.099 |
| Qwen 32B | Stock Vulkan | 19,490,965 | 22,538,332 | 198,532 | 0 |
| Qwen 32B | WP-08 hybrid | 20,788,357 | 18,253,856 | 919,464 | 15.833 |
| Qwen 32B | WP-09 hybrid | 20,611,876 | 18,033,780 | 116,188 | 15.833 |
| Muse-Glimmer 30B | Stock Vulkan | 18,014,759 | 24,278,372 | 452,860 | 0 |
| Muse-Glimmer 30B | WP-08 hybrid | 19,499,873 | 21,740,144 | 0 | 12.573 |
| Muse-Glimmer 30B | WP-09 hybrid | 19,763,684 | 21,899,572 | 62,352 | 12.573 |

Every completed large-model run stayed above 5 GiB `MemAvailable`, below 1 GiB of swap growth, and within the 18 GiB PRIME-plus-reserves ceiling. The WP-09 hybrid sweeps each used one configuration and had zero reloads, fallbacks, and timeouts. Stock controls submitted no NPU commands. The final read-only mode check returned `4` (`TURBO`).

**G9B conformance passed; the throughput targets were missed.** The full four-model sweep, memory limits, PPL, warm handoff, and regression checks passed. The single-repetition results do not establish a measurable throughput win across all four models.

## Closeout

The Vulkan host changes are exported as [patch `0006`](../patches/llama.cpp/0006-vk-co-dispatch-xdna-siblings.patch). The patch applies to the tagged submodule baseline and reverse-applies to the working tree. Both repositories passed `git diff --check`. The kernel sources, shared ABI, and Vulkan shaders match the WP-08 tags; the default catalog, PDI, instructions, and kernel object match their preflight SHA-256 checksums.

Raw telemetry, timing and memory logs, ioctl traces, reproduction scripts, and the parsed summary are under `~/.cache/ggml-xdna/wp09-evidence/`.
