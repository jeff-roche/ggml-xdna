# WP-10 — Parametric dispatch and selective weight placement

## G10-Tag — WP-09 milestone

| Repository | Local tag | Commit |
| --- | --- | --- |
| `ggml-xdna` | `v0.4-co-dispatch` | `ae015e415aa494578337144f9cd5f0f712864841` |
| `third_party/llama.cpp` | `v0.4-co-dispatch` | `252a7bbfb7db24e0ff73c10d218b7c653a781840` |

Both trees were clean before tagging. Patch `0006` reverse-applied, and the submodule's branch changes were confined to `ggml/src/ggml-vulkan/`. Both tags are local. The read-only power query returned `4` (`TURBO`); `tuned` reported `throughput-performance` and ThinkPad ACPI reported `performance`.

## G10A — Runtime shape envelope

| 4×8 BFP16 catalog check | Value |
| --- | ---: |
| K minimum / alignment / maximum | 64 / 64 / 32,768 |
| N minimum / alignment / maximum | 512 / 512 / 131,072 |
| Maximum packed weight extent | 1 GiB |
| Maximum DMA operations per command | 720 |
| Activation scratch cap | 32 MiB |
| Queue depth | 1 |

N is split into eight equal stripes of 64-column tiles. The 8-bit replay field holds the per-stripe tile count minus one, and the 20-bit output stride holds `N - 1`. Transfer lengths use 32-bit words, and the 10-bit output wrap fits the 256-row tile group. Each group has 18 transfers and 90 operations; the largest 32-tile command has eight groups and a 23,632-byte transaction. The driver validates the template, binding lengths, and group-dependent transfer sizes. K's deployment limit bounds scratch, and the per-weight limit also constrains the product of K and N. GGUF `Q4_K` requires K to be a multiple of 256 independently of the DMA tile alignment.

Explicit older catalogs still use their entries. `auto` also recognizes the 4×8 four-strip catalog emitted by the unchanged kernel builder and applies the built-in matching policy. `GGML_XDNA_STRICT_ALLOWLIST=1` intersects any parametric bounds with the catalog's entries; with an empty list, no weights qualify.

| K | N | M=512 wait (ms) | M=64 wait (ms) | M=192 wait (ms) | Packed-BFP16 CPU cosine at all M |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 14,336 | 14.077 | 5.767 | 5.136 | 1.000000000 |
| 14,336 | 4,096 | 10.737 | 3.700 | 4.774 | 1.000000000 |
| 5,120 | 13,824 | 15.925 | 4.566 | 5.877 | 1.000000000 |
| 13,824 | 5,120 | 14.993 | 4.459 | 5.733 | 1.000000000 |
| 3,584 | 18,944 | 15.852 | 4.380 | 5.953 | 1.000000000 |
| 6,656 | 19,968 | 27.205 | 10.379 | 12.926 | 1.000000000 |

**G10A passed.** A catalog with zero entries dispatched all 18 cases in one context, with one `EXEC_CMD` and one successful timeline wait per case, zero reloads, zero fallbacks, and zero timeouts. The probe verified that unaligned `(96, 512)` Q4_0 and `(4096, 513)` Q4_K weights retained their original Vulkan format with no NPU-mappable flag, produced finite output, and submitted no NPU commands. An unlisted shape also ran only on Vulkan under an explicit legacy catalog and under strict mode. At the 8,388,608-element cutoff, `(4096, 1024)` stayed on Vulkan and `(4096, 2048)` dispatched.

## G10B — Selective placement

The GGUF inventory reads metadata only. Counts in parentheses include tensors that the native policy excludes by name or shape; bytes are the original Q4_K tensor payloads.

| Model | Q4_K tensors | Q4_K bytes | K × N (tensor count) |
| --- | ---: | ---: | --- |
| Gemma 4 E2B | 212 | 1,121,845,248 | 1536×256 (42), 1536×512 (11), 1536×2048 (28), 1536×4096 (7), 1536×6144 (30), 1536×12288 (40), 1536×262144 (1), 2048×1536 (28), 4096×1536 (7), 6144×1536 (8), 12288×1536 (10) |
| Qwen 27B | 74 | 3,142,287,360 | 5120×1024 (1), 5120×6144 (18), 5120×10240 (20), 5120×12288 (4), 5120×17408 (17), 5120×248320 (1), 6144×5120 (4), 17408×5120 (9) |
| Qwen 32B | 385 | 15,348,695,040 | 5120×1024 (96), 5120×5120 (128), 5120×27648 (128), 5120×152064 (1), 27648×5120 (32) |
| Muse-Glimmer 30B | 156 | 11,662,589,952 | 6656×19968 (104), 19968×6656 (52) |

The sweep uses the same parametric manifest for all three thresholds, so a difference between runs measures placement rather than manifest membership. The WP-09 measurements are kept as a separate control. Promotion requires a decode or Gemma prefill gain and at least 98% of the Qwen 32B and Muse `pp2048` throughput and energy advantage over stock.

| Model | Min weight elements | `pp2048` tok/s / PPT J/token | `tg128` tok/s / PPT J/token | `pp2048` NPU commands | Peak `Pss:` (KiB) | Min `MemAvailable` (KiB) | Swap growth (KiB) | PRIME plus reserves (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 E2B | 0 | 1,492.596 / 0.0200 | 23.303 / 1.6126 | 232 | 3,671,517 | 32,776,572 | 0 | 1.517 |
| Gemma 4 E2B | 8,388,608 | 1,543.755 / 0.0194 | 23.580 / 1.3986 | 152 | 3,504,756 | 33,401,456 | 0 | 1.358 |
| Gemma 4 E2B | 16,777,216 | 1,681.433 / 0.0163 | 23.043 / 1.2126 | 0 | 3,113,281 | 33,563,600 | 0 | 0 |
| Qwen 32B | 0 | 61.981 / 0.4786 | 1.771 / 19.6870 | 1,272 | 19,733,495 | 18,280,364 | 45,936 | 15.833 |
| Qwen 32B | 8,388,608 | 62.036 / 0.4409 | 1.820 / 15.9656 | 888 | 19,490,660 | 18,314,264 | 806,624 | 15.540 |
| Qwen 32B | 16,777,216 | 61.801 / 0.4199 | 1.827 / 15.2595 | 888 | 20,185,985 | 18,611,084 | 0 | 15.540 |

The memory guard stopped the first Qwen 32B attempts at thresholds 0 and 16,777,216 at 1,401,600 and 1,141,684 KiB of swap growth, respectively. The table uses the completed retries. Compared with threshold 0, the 8,388,608 cutoff improved Gemma `pp2048` by 3.4% and Qwen 32B `tg128` by 2.8%. Qwen 32B kept 100.14% of WP-09 prefill throughput and 98.47% of its energy savings when measured against the sweep's stock control (56.599 tok/s, 0.6666 J/token). The 16,777,216 cutoff kept 97.27% of Qwen 32B's throughput margin over that control and left Gemma without an NPU handoff to measure.

At 8,388,608 elements, Qwen 32B kept its 96 small `5120×1024` KV weights in Vulkan memory. Over four microbatches this removes 384 NPU commands; their packed size is 0.293 GiB, matching the measured reduction in peak PRIME plus reserves.

**G10B passed; the selected default is 8,388,608 elements.** Muse at the candidate cutoff reached 82.763 tok/s and 0.3119 PPT J/token at `pp2048`, versus 72.927 tok/s and 0.4136 J/token in its paired stock control. It retained 100.23% of WP-09 prefill throughput and 98.17% of the WP-09 energy savings against that stock control. The candidate also passed the Gemma quality check (185.8600 PPL). `GGML_XDNA_MIN_WEIGHT_ELEMS=0` disables the cutoff for profiling.

## G10C — Full-model verification

The final sweep uses `-b 512 -ub 512` with one timed repetition per workload. Hybrid uses `GGML_XDNA_KERNEL_DIR=auto` and the compiled default cutoff, with no placement environment override. Stock controls use the same build, with native dispatch and repacking disabled. PPT energy is estimated from AMDGPU hwmon samples over the timed workloads.

| Model | Workload | Stock Vulkan tok/s / J/token | WP-09 tok/s / J/token | WP-10 tok/s / J/token | WP-10 NPU commands |
| --- | --- | ---: | ---: | ---: | ---: |
| Gemma 4 E2B | `pp512` | 677.457 / 0.0374 | 490.108 / 0.0613 | 439.698 / 0.0519 | 38 |
| Gemma 4 E2B | `pp2048` | 1,808.128 / 0.0163 | 1,486.936 / 0.0214 | 1,562.619 / 0.0171 | 152 |
| Gemma 4 E2B | `pp8192` | 1,637.496 / 0.0182 | 1,366.377 / 0.0268 | 1,441.748 / 0.0194 | 608 |
| Gemma 4 E2B | `tg128` | 25.657 / 1.1527 | 23.449 / 1.5968 | 23.782 / 1.1772 | 0 |
| Qwen 27B | `pp512` | 66.218 / 0.4173 | 63.936 / 0.4285 | 62.273 / 0.4370 | 68 |
| Qwen 27B | `pp2048` | 68.805 / 0.4070 | 68.653 / 0.4069 | 68.829 / 0.4060 | 272 |
| Qwen 27B | `tg128` | 2.352 / 11.8241 | 2.299 / 12.1247 | 2.305 / 12.0896 | 0 |
| Qwen 32B | `pp512` | 54.259 / 0.5153 | 52.048 / 0.5272 | 51.588 / 0.4931 | 222 |
| Qwen 32B | `pp2048` | 54.809 / 0.5140 | 61.947 / 0.4374 | 61.186 / 0.4290 | 888 |
| Qwen 32B | `tg128` | 1.974 / 14.1291 | 1.764 / 15.8916 | 1.820 / 15.3308 | 0 |
| Muse-Glimmer 30B | `pp512` | 71.862 / 0.3835 | 71.116 / 0.3508 | 63.057 / 0.3944 | 153 |
| Muse-Glimmer 30B | `pp2048` | 72.334 / 0.3872 | 82.570 / 0.3100 | 83.151 / 0.3086 | 612 |
| Muse-Glimmer 30B | `tg128` | 2.129 / 13.0749 | 2.017 / 13.8228 | 2.005 / 13.9097 | 0 |

At `pp2048`, Qwen 32B was **11.63% faster** and used **16.54% less PPT energy per token** than its same-build stock control. Muse was **14.95% faster** and used **20.30% less**. Qwen 32B retained 98.77% of WP-09 throughput and lowered PPT J/token by 1.92%. Muse dispatched all **612** projections through the parametric policy with zero entries in the installed manifest. Gemma gained **5.09%** in `pp2048` throughput and **1.42%** in `tg128` throughput versus WP-09; stock Vulkan remained faster on Gemma.

| Gemma validation | Stock Vulkan | WP-09 | WP-10 |
| --- | ---: | ---: | ---: |
| WikiText-2 PPL, 20 chunks | 186.3932 | 185.5123 | 185.8600 |
| Final warm NPU-to-Vulkan handoff | N/A | 0.185 ms | 0.195 ms |

Gemma PPL was 0.286% below same-build stock. The final warm handoff was 0.195387 ms. The Rust workspace passed **23 tests** (two ignored), and Vulkan passed **3,013/3,013** `MUL_MAT` cases.

| Model | Build | Peak `Pss:` (KiB) | Min `MemAvailable` (KiB) | Peak swap growth (KiB) | PRIME plus reserves (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Gemma 4 E2B | Stock Vulkan | 2,018,740 | 34,915,740 | 0 | 0 |
| Gemma 4 E2B | WP-09 | 3,671,833 | 33,463,436 | 0 | 1.517 |
| Gemma 4 E2B | WP-10 | 3,504,840 | 33,382,552 | 0 | 1.358 |
| Qwen 27B | Stock Vulkan | 15,244,032 | 26,535,408 | 87,768 | 0 |
| Qwen 27B | WP-09 | 16,413,852 | 26,124,584 | 0 | 3.099 |
| Qwen 27B | WP-10 | 16,413,658 | 26,176,432 | 0 | 3.095 |
| Qwen 32B | Stock Vulkan | 18,212,298 | 22,278,576 | 835,572 | 0 |
| Qwen 32B | WP-09 | 20,611,876 | 18,033,780 | 116,188 | 15.833 |
| Qwen 32B | WP-10 | 20,348,959 | 18,307,960 | 489,640 | 15.540 |
| Muse-Glimmer 30B | Stock Vulkan | 18,951,521 | 24,218,204 | 0 | 0 |
| Muse-Glimmer 30B | WP-09 | 19,763,684 | 21,899,572 | 62,352 | 12.573 |
| Muse-Glimmer 30B | WP-10 | 18,962,665 | 21,863,384 | 0 | 12.573 |

**G10C passed.** Every final large-model run completed within the 5 GiB `MemAvailable` floor, 1 GiB swap-growth limit, and 18 GiB PRIME ceiling. Each hybrid run used one configuration and had zero reloads, fallbacks, and timeouts. Every NPU command retired before the next submission. The final read-only power query still returned `4` (`TURBO`).

## Closeout

The Vulkan host changes are exported as [patch `0007`](../patches/llama.cpp/0007-vk-select-native-weight-placement.patch). It applies to the tagged submodule baseline and reverse-applies to the working tree. Both repositories passed `git diff --check`. Kernel sources, the weight and activation ABIs, and Vulkan shaders match the `v0.4-co-dispatch` baseline. The installed default and staged WP-08 PDI, kernel object, and instruction templates retain their preflight checksums.

Raw telemetry, guarded-run logs, shape probes, model inventory, manifests, and checksums are in `~/.cache/ggml-xdna/wp10-evidence/`.
