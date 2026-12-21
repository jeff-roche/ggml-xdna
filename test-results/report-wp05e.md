# WP-05e — BFP16 promotion and G5C model verification

Hardware: AMD Ryzen AI 7 PRO 350, Radeon 860M (RADV), and eight-column XDNA 2. All new model results use the same `llama.cpp` Vulkan build (`a80e7300c`); hybrid uses the banked WP-05d `wp05d-runtime-bfp16` 4×8 artifact. Raw logs, JSONL results, ioctl records and memory samples are under `/tmp/opencode/ggml-xdna-wp05e/`.

## G5E-1 — preparation

- Prep commit: `e0a11ffdfd91e93df045d2e7ae367c35102cc664`. It promotes BFP16 and changes the Gemma perplexity limit to **at most +1.0% degradation** against same-build stock Vulkan. The retained 1,024-token logits cosine is `0.999997474`; PPL was `185.5123` vs. `186.3932` (**−0.4726%**, pass).
- `just test-rust` passed **10/10** consecutive runs with the default parallel test runner. The BO eviction test identifies its own open memfd in `/proc/self/maps`; it no longer assumes that a freed virtual address remains unmapped.
- `just build-kernels` with no options produced a BFP16 ABI v3 4×8 runtime catalog. Its kernel object and runtime instruction stream each compared byte-for-byte with WP-05d. No kernel tuning or changes to the Q4_XDNA2 weight layout were made.
- Follow-up `0595e1c86958351b1df89d1d584f6991b8c6636e` wires `GGML_XDNA_KERNEL_DIR=auto` into `just bench` and adds the timing controls. With no variable, the existing Vulkan backend does not try native routing. The `auto` smoke completed all 116 Gemma NPU projections using one configuration and zero fallbacks. Its saved logits matched the explicit WP-05d BFP16 run byte-for-byte.
- `just build-rust`, `just install-plugin` and the stock Vulkan `test-backend-ops -o MUL_MAT` command completed. Vulkan passed **3,013/3,013** cases, including the final rerun with only `GGML_XDNA_MIN_TOKENS=999999` and the catalog variable unset. The explicit legacy INT8 catalog also passed the two alternating-shape smoke projections at one dispatch each.

## G5C-Gemma

`interop-bench --telemetry` used `-b 512 -ub 512`, one measured repetition per workload and no in-benchmark warmup. PPT is the `amdgpu` hwmon sensor estimate across each timed workload, excluding model loading. Package RAPL was unavailable. The WP-04 scalar numbers are the archived runtime-shaped baseline, not a rerun.

| Workload | Stock tok/s | WP-04 scalar tok/s | BFP16 tok/s | Stock PPT J/token | WP-04 scalar PPT J/token | BFP16 PPT J/token | BFP16 `EXEC_CMD` / configurations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pp512 | 674.541 | 10.742 | 363.715 | 0.0273 | 0.9050 | 0.0726 | 58 / 1 |
| pp2048 | 1,838.816 | 10.907 | 926.182 | 0.0169 | 0.8288 | 0.0291 | 232 / 0 |
| pp8192 | 1,668.463 | 10.901 | 877.735 | 0.0248 | 0.9081 | 0.0333 | 928 / 0 |
| tg128 | 25.567 | 23.036 | 21.417 | 1.4631 | 1.3339 | 1.5780 | 0 / 0 |

The hybrid sweep completed 1,218 commands and waits, one configuration, **zero reloads** and **zero runtime fallbacks**. Stock submitted zero NPU commands. Intentional Vulkan-only graph work is not a runtime fallback. BFP16 was faster and used less estimated PPT energy per prompt token than the WP-04 scalar path, while stock Vulkan led both metrics on all four workloads.

The warmed 1,024-token / 24-decode Gemma probe in `auto` mode returned finite logits. The final successful NPU wait to the next Vulkan command submit was **0.801 ms** at the end of the second 512-token chunk (target `<5 ms`); the first chunk's final handoff was 0.927 ms. One earlier intermediate transition took 31.440 ms, so the result applies to the final handoff, not every internal transition.

**G5C-Gemma passed the WP-05e verification checks.** The timing and energy results do not establish a performance win over stock Vulkan.

Reproduction: run `target/release/interop-bench --telemetry "$gemma"` with `GGML_XDNA_DISABLE_SHARED=1 GGML_XDNA_REPACK=0` for stock, and `GGML_XDNA_KERNEL_DIR="$HOME/.cache/ggml-xdna/kernels/wp05d-runtime-bfp16" GGML_XDNA_REPACK=1 GGML_XDNA_CACHE_WEIGHTS=0 GGML_XDNA_TRACE=1` for hybrid. The local `ioctl.c` preload records successful `EXEC_CMD`, context configuration and wait events. `gemma-auto-handoff.log` is from the warmed finite-logits probe with the selector set to `auto`. The archived WP-04 baseline is `ggml-xdna-wp04/telemetry-runtime-hybrid.{jsonl,log}` under `/tmp/opencode/`.

## G5C-Large

The large-model sweep used the same stock and hybrid settings, with `interop-bench --telemetry "$model" --large` to select `pp512`, `pp2048`, `tg128`, and `-b 512 -ub 128`. The process-group guard kept the 5 GiB `MemAvailable` floor and 1 GiB swap-growth limit throughout telemetry and finite-logits probes.

`bash /tmp/opencode/ggml-xdna-wp05e/run-large.sh qwen27 qwen32` is the guarded invocation. `memory.py` samples `MemAvailable` and swap every 250 ms and samples the benchmark process's `/proc/<pid>/smaps_rollup` and AMDGPU accounting approximately every second. The `*-memory.tsv` files retain the paired PSS, RSS and host readings; the guard summary in each log includes extrema from the faster host-only checks.

| Model | Workload | Stock tok/s | BFP16 tok/s | Stock PPT J/token | BFP16 PPT J/token | BFP16 `EXEC_CMD` / configurations |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 27B | pp512 | 69.811 | 51.894 | 0.6310 | 0.6926 | 276 / 1 |
| Qwen3.8 27B | pp2048 | 73.718 | 55.918 | 0.5666 | 0.6491 | 1,104 / 0 |
| Qwen3.8 27B | tg128 | 2.247 | 2.269 | 15.6847 | 15.3970 | 0 / 0 |
| Qwen2.5 32B | pp512 | 56.335 | 24.369 | 0.7268 | 1.0153 | 1,272 / 1 |
| Qwen2.5 32B | pp2048 | 56.729 | 25.972 | 0.7025 | 0.9279 | 5,088 / 0 |
| Qwen2.5 32B | tg128 | 1.940 | 1.769 | 17.7109 | 19.7850 | 0 / 0 |

For Qwen 27B, stock and hybrid both completed all three workloads without a guard abort. The hybrid trace recorded 1,380 successful NPU commands across the two prompt workloads, one configuration, zero reloads and zero runtime fallbacks. Separate stock and hybrid probes returned finite logits after the 512-token prompt and both one-token decode calls, with identical greedy token IDs in this fixture.

| Model and mode | Peak sampled PSS (KiB) | Peak sampled RSS (KiB) | Min `MemAvailable` (KiB) | Peak swap increase (KiB) | Peak PRIME (bytes) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen 27B stock | 16,218,404 | 16,247,492 | 26,330,724 | 431,156 | 0 |
| Qwen 27B hybrid | 16,486,654 | 16,515,792 | 25,953,196 | 9,796 | 2,829,189,120 |
| Qwen 32B stock | 19,396,509 | 19,425,068 | 23,091,184 | 225,796 | 0 |
| Qwen 32B hybrid | 20,552,506 | 33,576,800 | 18,590,728 | 609,732 | 16,650,600,448 |

The 27B hybrid peak was 2,929,860,608 bytes including the heap, scratch and command reserve. The loader reported 15,026.84 MiB in the Vulkan shared model buffer and 682.03 MiB in `CPU_Mapped`. Peak process PSS was 15.72 GiB vs. 15.47 GiB stock for a 15.43 GiB file. Peak VRAM/GTT usage increases were 6.91/8.27 GiB hybrid vs. 6.82/8.09 GiB stock. These UMA driver counters can account for some of the same pages as process PSS and are reported separately.

The first guarded 32B stock attempt stopped during loading at **1,063,276 KiB swap growth**, even though `MemAvailable` stayed above the floor. The stock retry completed all three workloads with the same guard thresholds. Measurements from the interrupted run are excluded.

The 32B hybrid completed 6,360 prompt commands with one configuration, zero reloads and zero fallbacks. Its PRIME peak including reserve was **15.601 GiB**, below 18 GiB. The loader reported 20,088.35 MiB of Vulkan shared model buffers and 417.66 MiB of CPU-mapped model buffers (20.03 GiB combined, versus an 18.49 GiB source GGUF). Peak process PSS was 19.60 GiB, versus 18.50 GiB stock.

At the 32B hybrid's peak RSS sample, PSS was **17,370,394 KiB** against RSS **33,576,800 KiB**; `MemAvailable` was **18,631,740 KiB**. At that same instant AMDGPU VRAM/GTT usage was up 4,491,198,464 and 17,146,261,504 bytes from the pre-launch sample. PSS plus the VRAM increase is 20.75 GiB, consistent with one resident set of repacked weights plus working buffers. GTT accounts for shared system pages and is not added again to PSS. The paired sampling supports single-copy weight residency despite the extra virtual mappings reflected in RSS.

Stock and hybrid 32B probes produced finite logits after the prompt and both decode steps, with matching greedy IDs. Both returned exit 0 under the guard. The reported large-model runs completed without OOM or swap abort. Editing the local wrapper while it was running caused one extra 32B diagnostic to run outside the guard and a shell syntax error after the named guarded jobs. That extra invocation is excluded; the results above use the individual guarded jobs and their exit records.

## Prefill wall-time split

The split uses a separate profiled run. NPU waits are timed at `SYNCOBJ_TIMELINE_WAIT`; the plug-in times activation packing and shared-cache `CLFLUSHOPT` calls, including the fence. The outside-native remainder contains attention, non-offloaded projections, the LM head, scheduling and synchronization; it is not an exclusive GPU-kernel timer. Other native time includes mapping/binding, command and scratch sync, and the output watchdog.

| Profiled workload | Wall | NPU wait | BFP16 packing | Cache flush | Other native | Outside native (Vulkan + llama) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma pp2048 | 2,868.790 ms | 878.639 ms | 133.183 ms | 175.362 ms | 256.612 ms | 1,424.994 ms |
| Qwen 27B pp512 finite-logits probe | 9,367.381 ms | 2,243.687 ms | 212.451 ms | 316.755 ms | 470.578 ms | 6,123.909 ms |
| Qwen 32B pp512 finite-logits probe | 20,110.266 ms | 12,232.000 ms | 638.071 ms | 1,680.014 ms | 1,731.270 ms | 3,828.911 ms |

The Gemma diagnostic submitted 232 NPU commands at 1.954 wait-based TOPS. Waits accounted for 30.6% of wall time and work outside native calls for 49.7%. The Qwen 27B diagnostic submitted 276 commands at 1.912 wait-based TOPS; 65.4% of wall time was outside the native calls.

For WP-06, the 32B workload is the strongest case for investigating shim task pipelining: 1,272 waits accounted for **60.8%** of wall time at **2.055** wait-based TOPS. The wait timer combines DMA, queue and core execution, so split these before attributing the time to the shim. On Gemma and Qwen 27B, prioritize finding opportunities to fuse non-offloaded work and reduce Vulkan scheduling gaps; their outside-native remainder is larger than their NPU wait time.
