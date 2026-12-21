# WP-16 — Unified Q4/BFP16 array and multi-group prefill

**Decision: keep WP-08 as the default.** The corrected standalone and unified probes passed numerical checks, and the shared Vulkan path produced finite outputs with high cosine agreement. The unified Q4 path missed the 98% throughput gate. Qwen3-14B Q8_0 improved long prefill but regressed short prefill and decode.

Raw evidence: `~/.cache/ggml-xdna/wp16-evidence.5td5Ew/`. The starting revisions were `ggml-xdna` `5c9f28d4` and `llama.cpp` `bc1362265`, with the WP-15 changes in the working tree. The host was AMD Ryzen AI 7 PRO 350 with Radeon 860M (RADV KRACKAN1, Mesa 26.3.2) and Linux `7.3.9-300.fc45.x86_64`. Preflight read `DRM_AMDXDNA_GET_POWER_MODE = 4` (`TURBO`). `tuned` reported `throughput-performance`; ThinkPad ACPI reported `performance` and AMD PMF reported `balanced`. No power settings were written.

## G16A — Standalone M=512 and Q4_1

The WP-15 probe packed a control header followed by 256 rows of activations for every group. The runtime's DMA transaction expects a group to reserve **four** 64-token slots, each sized for one 64-token activation tile plus its control area, even though only the first control area is transferred. For `K=1536`, the first group's compact payload ended at byte **446,976**, where the probe placed the next header. The second group's DMA began at byte **460,800**, 13,824 bytes later. It read activation data as the worker's K/N loop bounds. A one-group run never read that incorrect second header.

The corrected probe uses the same stride as the driver and the model runtime. `RuntimeGemmShape::activation_group_stride()` names that contract, and a unit test covers the complete second-group offset. The WP-15 PDI and instruction template were reused. Neither the 4,608-byte BFP16 weight tile, the weight transfer-length unit of 32-bit words, nor the worker's loop bounds needed a device-side fix. Direct BO output is initialized with a nonfinite sentinel and synchronized before dispatch, then synchronized from the device after the timeline wait. The sentinel helps detect incomplete writes. Without the first synchronization, WP-15 had inconsistent zero cache lines on otherwise matching outputs; the exact source of those lines was not isolated. The Vulkan PRIME runtime flushes each output range before submission and before CPU verification instead of calling `SYNC_BO` on imported memory.

The table uses medians of 20 warm timeline waits, excluding the cold call per case. Both arms used the same sparse activations and a packed-weight CPU reference for their own weight format. One configuration and 336 successful waits were captured per standalone arm; there were zero reloads and zero timeouts.

| K × N | M | BFP16 CPU cosine | BFP16 wait ms / TOPS | WP-08 Q4 wait ms / TOPS |
| --- | ---: | ---: | ---: | ---: |
| 1536×1024 | 64 | 1.000000000 | 0.110773 / 1.817 | 0.153323 / 1.313 |
| 1536×1024 | 192 | 1.000000000 | 0.168992 / 3.574 | 0.204224 / 2.957 |
| 1536×1024 | 256 | 1.000000000 | 0.191615 / 4.203 | 0.237050 / 3.397 |
| 1536×1024 | 512 | 1.000000000 | 0.353344 / 4.558 | 0.422805 / 3.809 |
| 5120×5120 | 64 | 1.000000000 | 0.975764 / 3.439 | 1.690888 / 1.984 |
| 5120×5120 | 192 | 1.000000000 | 1.633925 / 6.161 | 2.230592 / 4.513 |
| 5120×5120 | 256 | 1.000000000 | 1.992053 / 6.738 | 2.602606 / 5.157 |
| 5120×5120 | 512 | 1.000000000 | 3.997532 / 6.715 | 5.128808 / 5.234 |
| 5120×17408 | 64 | 1.000000000 | 3.228307 / 3.534 | 5.617757 / 2.031 |
| 5120×17408 | 192 | 1.000000000 | 5.570187 / 6.144 | 7.502088 / 4.562 |
| 5120×17408 | 256 | 1.000000000 | 6.847778 / 6.664 | 8.834151 / 5.166 |
| 5120×17408 | 512 | 1.000000000 | 13.637030 / 6.693 | 17.524145 / 5.208 |
| 2560×10240 | 64 | 1.000000000 | 1.052993 / 3.187 | 1.687371 / 1.989 |
| 2560×10240 | 192 | 1.000000000 | 1.924321 / 5.231 | 2.376466 / 4.236 |
| 2560×10240 | 256 | 1.000000000 | 2.411106 / 5.567 | 2.915177 / 4.604 |
| 2560×10240 | 512 | 1.000000000 | 4.778078 / 5.618 | 5.765709 / 4.656 |

`Q4_1` uses two independent scale/offset pairs in each 64-element row. Q4_XDNA2 v2's Q4_0 row forces offsets to `-8*d`; its Q4_K row permits a shared scale and shared minimum with six-bit multipliers. For example, two Q4_1 groups with all 16 quant levels, offset zero and scales `1` and `1025/1024`, require a scale ratio that cannot be expressed as a ratio of six-bit multipliers. The Rust repacker therefore preserves the affine expression `d*q + min` before rounding to BFP16. `q4_1` is available as an explicit `GGML_XDNA_BFP16_QUANTS` override. This conversion is approximate; there is no universal lossless Q4_1 mapping into the existing Q4 ABI.

## G16B — Unified two-FIFO catalog

The two worker inputs are activation tiles and one weight FIFO in 512-byte chunks. Q4 DMA streams five chunks per tile, BFP16 streams nine, and neither format consumes host padding or a duplicate resident weight copy. The second reserved control word selects `Q4=0` or `BFP16=1`. Value `2` is reserved for Q2. The worker stages one weight tile in L1; both modes call the same BFP16 MMA loop. The BFP16 path sets the validity marker and bypasses Q4 dequantization. The worker uses the same ACT_ABI_V3 tiles, and the Q4_XDNA2 v2 wire layout is unchanged.

| Compiler audit | Result |
| --- | ---: |
| Worker input channels | 2 |
| Core FIFO and buffer bytes | 33,856 B |
| Core maximum data extent | 53,760 B |
| Core `.text` / data extent plus `.text` | 5,728 / 59,488 B |
| Stack / static data | 8,192 / 0 B |
| Maximum MemTile extent | 328,192 B |
| Accumulator spills in the shared hot MMA loop | 0 |
| Shim task-group depth / NPU queue depth | 1 / 1 |

The unified run completed 872 submissions and waits with one configuration, zero reloads and zero timeouts. This included 100 alternating calls (50 per weight mode) at each of `M=256` and `512` on `5120×5120`, with every alternating output at `1.000000000` cosine against its packed CPU reference.

The lowest `MemAvailable` across the standalone BFP16, WP-08 Q4, and depth-two/depth-four unified direct probes was 29,514,284 KiB, with no swap growth. The direct probes used their own BOs without PRIME imports.

| M | Weight mode | Unified steady wait (ms) | Alternating wait (ms) | Delta vs. unified steady |
| ---: | --- | ---: | ---: | ---: |
| 256 | Q4 | 2.792918 | 2.805467 | +0.45% |
| 256 | BFP16 | 1.884086 | 1.929952 | +2.43% |
| 512 | Q4 | 5.489621 | 5.513014 | +0.43% |
| 512 | BFP16 | 3.735755 | 3.756549 | +0.56% |

The Q4 time at `M=512` was **5.489621 vs. 5.128808 ms** on `5120×5120` and **18.759857 vs. 17.524145 ms** on `5120×17408`, retaining **93.43% and 93.41%** of the corresponding WP-08 throughput. Raising the weight FIFO's MemTile depth from two to four gave 5.521707 and 18.762917 ms. The selected two-FIFO catalog met the numerical, L1 and context-switch tests and missed the 98% Q4 throughput gate.

Build the experimental catalog with `just build-kernels --unified-weights`. Its output goes into `unified-4x8/` below the kernel output directory. Set `GGML_XDNA_KERNEL_DIR` to that directory to select it. `GGML_XDNA_BFP16_QUANTS` is a comma-separated list of lowercase names (`q8_0,q6_k,q5_k,q4_1`); unset or `none` disables BFP16 weight placement. The resolver only honors BFP16 selection with a unified catalog. The verified WP-08 catalog remains selected by `auto`.

## G16C — Shared-slab Vulkan decode

The shader reads the same 9-byte groups as the NPU from `AMDXDNA_BO_SHARE`. It supports one activation vector per dispatch Y index so short batches and Vulkan fallbacks can still consume the native weight slab. Timings are medians of 51 synchronized graph executions after five warmups. Both arms used the same build and input values; the packed arm verified a BFP16 descriptor and logged its NPU-mappable flag. The placement is for immutable dense matrix weights. Explicit readback reconstructs logical GGUF blocks by re-quantizing the BFP16 values, so it does not restore the original byte stream.

| K × N | Source | Stock µs/op | BFP16 µs/op | Delta | Cosine |
| --- | --- | ---: | ---: | ---: | ---: |
| 5120×5120 | Q8_0 | 737.4 | 748.8 | +1.55% | 0.999993236 |
| 5120×5120 | Q6_K | 578.1 | 747.2 | +29.25% | 0.999992741 |
| 5120×5120 | Q5_K | 479.3 | 751.0 | +56.67% | 0.999984826 |
| 5120×17408 | Q8_0 | 2,427.0 | 2,491.9 | +2.67% | 0.999993123 |
| 5120×17408 | Q6_K | 1,858.9 | 2,520.6 | +35.59% | 0.999992581 |
| 5120×17408 | Q5_K | 1,882.6 | 2,558.8 | +35.92% | 0.999984256 |

All six M=1 output comparisons passed. M=4 fallback cosine ranged from 0.999984 to 0.999993, with latency between 2.85× and 5.81× stock. The fallback is a correctness path and streams a weight pass per activation row. The installed default remains WP-08. The unified catalog is selected by explicit path, and `GGML_XDNA_BFP16_QUANTS` defaults to `none`; the throughput gate and the observed Q6_K/Q5_K decode overhead do not support enabling those formats by default.

## G16D — Model inputs and telemetry

The verified Qwen3-14B files are from `bartowski/Qwen_Qwen3-14B-GGUF` revision `bd080f768a6401c2d5a7fa53a2e50cd8218a9ce2`. There was 619 GiB free at download preflight. The exact names have a `Qwen_Qwen3` prefix in the upstream repository.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `Qwen_Qwen3-14B-Q8_0.gguf` | 15,698,534,432 | `62e390154916e1dc6b00f63d997bda39e8f9679c209dcabb69bdff5043fac2e0` |
| `Qwen_Qwen3-14B-Q6_K.gguf` | 12,121,937,952 | `de571a7d7c72b99de6d67e7f2b780d774c74f998e088c77133069568cad54294` |

Both model arms used the same patched build on `Vulkan0`, mmap, eight threads, full GPU offload, `-b 512 -ub 512`, and one measured repetition without warmup. `pp512` and `pp2048` are prompt-processing throughput; `tg128` is Vulkan decode. Energy is estimated by integrating AMDGPU hwmon PPT; package RAPL was unavailable. The benchmark ran with `GGML_XDNA_MAX_BO_GB=18`; the guard checked a 5 GiB `MemAvailable` floor and 1 GiB swap-growth ceiling. The first Q8_0 stock parity attempt reached 1,093,076 KiB swap growth and was stopped; its output is excluded. The retry passed the same limits.

| Qwen3-14B Q8_0 | Stock tok/s | Unified tok/s | Δ | Stock PPT J/token | Unified PPT J/token | Δ | Unified NPU commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 140.637 | 127.230 | −9.53% | 0.2736 | 0.2482 | −9.28% | 197 |
| `pp2048` | 148.074 | 166.086 | +12.16% | 0.2447 | 0.1989 | −18.72% | 788 |
| `tg128` | 2.547 | 2.333 | −8.40% | 14.0633 | 14.9948 | +6.62% | 0 |

| Qwen3-14B Q6_K | Stock tok/s | Unified tok/s | Δ | Stock PPT J/token | Unified PPT J/token | Δ | Unified NPU commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 131.004 | 119.098 | −9.09% | 0.2354 | 0.2286 | −2.89% | 197 |
| `pp2048` | 133.632 | 163.677 | +22.48% | 0.2325 | 0.1700 | −26.88% | 788 |
| `tg128` | 3.292 | 2.412 | −26.74% | 9.0308 | 11.6151 | +28.62% | 0 |

Each unified sweep configured the NPU once and had zero reloads, fallbacks, or timeouts. Every NPU projection used BFP16 weights. Parity used identical 512-token WikiText-2 input and forced stock history for two further decode steps. With 151,936 finite logits per step, the greedy token IDs matched (`553 21315 75923`); Q8_0 cosine was `0.999902038 / 0.999985113 / 0.999952383`, and Q6_K cosine was `0.999906356 / 0.999986038 / 0.999967575`. Each unified parity run dispatched 197 native projections.

| Qwen3-14B sweep | Peak process PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | Peak PRIME + reserves (GiB) |
| --- | ---: | ---: | ---: | ---: |
| Q8_0 stock | 15,431,088 | 23,998,616 | 238,908 | 0.000 |
| Q8_0 unified | 15,985,388 | 17,970,036 | 428,660 | 13.797 |
| Q6_K stock | 11,938,352 | 27,459,344 | 0 | 0.000 |
| Q6_K unified | 15,796,255 | 17,900,576 | 0 | 13.797 |

The Q8_0 result shows a crossover at `pp2048`, but its `pp512` and decode regressions rule out promotion. Q6_K's larger `pp2048` gain came with a 26.74% decode loss and an additional 3,857,903 KiB peak process PSS.

Vulkan stock-path conformance on the patched build passed **3,013/3,013 `MUL_MAT`** and **1,728/1,728 `MUL_MAT_ID`** cases.

### Bolt E4B and Qwen3.8-27B

These runs reuse the verified GGUFs inventoried in [WP-15](report-wp15.md#host-and-inputs). Bolt used `q8_0,q6_k,q5_k` for UD-Q4_K_XL, `q8_0,q6_k` for Q4_K_M, and `q8_0,q6_k,q5_k,q4_1` for Q4_0. The Qwen fixture also has a same-build WP-08 control and a second unified arm enabling `q5_k`.

| Model / arm | `pp512` tok/s / J/token | `pp2048` tok/s / J/token | `tg128` tok/s / J/token | NPU commands (`pp512` / `pp2048` / `tg128`) |
| --- | ---: | ---: | ---: | ---: |
| Bolt UD-Q4_K_XL stock | 369.590 / 0.0713 | 537.601 / 0.0521 | 11.060 / 2.5309 | 0 / 0 / 0 |
| Bolt UD-Q4_K_XL unified | 205.301 / 0.1291 | 353.644 / 0.0791 | 7.782 / 3.5990 | 76 / 304 / 0 |
| Bolt Q4_K_M stock | 390.192 / 0.0669 | 587.324 / 0.0477 | 11.930 / 2.3476 | 0 / 0 / 0 |
| Bolt Q4_K_M unified | 213.250 / 0.1265 | 331.540 / 0.0841 | 10.737 / 2.6101 | 76 / 304 / 0 |
| Bolt Q4_0 stock | 451.910 / 0.0574 | 711.652 / 0.0394 | 13.067 / 2.1412 | 0 / 0 / 0 |
| Bolt Q4_0 unified | 222.266 / 0.1195 | 353.496 / 0.0787 | 11.722 / 2.3895 | 76 / 304 / 0 |

| Bolt arm | Peak process PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | Peak PRIME + reserves (GiB) |
| --- | ---: | ---: | ---: | ---: |
| UD-Q4_K_XL stock | 5,123,720 | 32,553,372 | 0 | 0.000 |
| UD-Q4_K_XL unified | 6,714,205 | 28,240,508 | 0 | 3.570 |
| Q4_K_M stock | 5,223,154 | 32,614,772 | 0 | 0.000 |
| Q4_K_M unified | 5,583,492 | 29,780,216 | 0 | 2.594 |
| Q4_0 stock | 5,283,198 | 32,643,488 | 0 | 0.000 |
| Q4_0 unified | 5,895,357 | 29,691,252 | 0 | 2.599 |

Bolt's parity runs agreed on greedy tokens `691 6984 528` with 262,144 finite logits at each step. The 20-chunk PPL runs used WikiText-2 with context 512 and the same batch and microbatch settings as telemetry.

| Bolt quant | Stock PPL | Unified PPL | Δ | Logit cosine (prefill / decode 1 / decode 2) | Unified PPL NPU commands (Q4 / BFP16) |
| --- | ---: | ---: | ---: | --- | ---: |
| UD-Q4_K_XL | 154.4924 | 155.1301 | +0.413% | 0.999974997 / 0.999991358 / 0.999954181 | 0 / 2,660 |
| Q4_K_M | 144.4836 | 144.5222 | +0.027% | 0.999978927 / 0.999985860 / 0.999956094 | 2,440 / 220 |
| Q4_0 | 193.3894 | 194.4800 | +0.564% | 0.999697783 / 0.999967573 / 0.999726081 | 2,540 / 120 |

All three Bolt unified sweeps and all three PPL arms configured the NPU once each, with no reloads, fallbacks or timeouts. UD-Q4_K_XL dispatched 380 BFP16 projections across `pp512` and `pp2048`; Q4_K_M and Q4_0 each dispatched 355 Q4 and 25 BFP16 projections. The Q4_0 arm exercised the `q4_1` conversion. The largest PPL-arm PRIME peak was 4.213 GiB (UD-Q4_K_XL).

| Qwen3.8-27B UD-Q4_K_M arm | `pp512` tok/s / J/token | `pp2048` tok/s / J/token | `tg128` tok/s / J/token | NPU commands (`pp512` / `pp2048` / `tg128`) |
| --- | ---: | ---: | ---: | ---: |
| Banked WP-10 stock | 66.218 / 0.4173 | 68.805 / 0.4070 | 2.352 / 11.8241 | 0 / 0 / 0 |
| Banked WP-10 hybrid | 62.273 / 0.4370 | 68.829 / 0.4060 | 2.305 / 12.0896 | — / 272 / 0 |
| WP-16 stock | 66.119 / 0.4189 | 68.229 / 0.4105 | 2.368 / 11.7916 | 0 / 0 / 0 |
| WP-16 WP-08 (`auto`) | 61.961 / 0.4461 | 67.068 / 0.4174 | 2.289 / 12.2192 | 68 / 272 / 0 |
| WP-16 unified (`q8_0,q6_k`) | 48.710 / 0.5702 | 51.578 / 0.5425 | 2.262 / 12.3622 | 72 / 288 / 0 |
| WP-16 unified (`q8_0,q6_k,q5_k`) | 20.280 / 1.3780 | 20.946 / 1.3378 | 1.852 / 15.1193 | 167 / 668 / 0 |

| WP-16 Qwen3.8-27B sweep | Peak process PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | Peak PRIME + reserves (GiB) |
| --- | ---: | ---: | ---: | ---: |
| Stock | 16,321,124 | 22,733,804 | 356 | 0.000 |
| WP-08 | 16,586,130 | 22,951,496 | 0 | 3.095 |
| Unified | 16,636,029 | 22,534,904 | 832 | 3.485 |
| Unified with Q5_K | 19,471,036 | 18,956,300 | 272 | 11.297 |

Each hybrid sweep configured once and had zero reloads, fallbacks or timeouts. The three hybrid arms submitted 340/0, 340/20, and 340/495 Q4/BFP16 commands respectively. The matched-history parity runs agreed on greedy IDs `15 16 506`, with 248,320 finite logits at each step. Cosine was `0.999484905 / 0.997935654 / 0.999715857` for WP-08, `0.999770366 / 0.998553195 / 0.999761693` for unified, and `0.999310707 / 0.993188061 / 0.999382946` for unified with Q5_K. Adding Q5_K increased residency and reduced throughput across all three workloads.

## G16E — Dense regression and closeout

Gemma 4 E2B IT `Q4_K_M` used 3,106,738,272 bytes (`740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8`). Phi-4 `Q4_K_M` used 9,053,114,816 bytes (`009aba717c09d4a35890c7d35eb59d54e1dba884c7c526e7197d9c13ab5911d9`). These controls compare WP-08 to the unified catalog with BFP16 weight placement disabled.

Gemma matched the WP-08 and historical WP-10 20-chunk PPL at **185.8600**. Each PPL arm submitted 1,760 Q4 commands, configured once, and peaked at 1.355 GiB PRIME including reserves. Both had zero reloads, fallbacks, timeouts and swap growth.

Gemma's final warm prefill handoff (last NPU timeline wait to the first dependent Vulkan submission) was **0.171582 ms** on WP-08 and **0.227257 ms** on unified, below the 5 ms target. The 1,024-token probe warmed the decode pipelines before two 512-token prompt batches, followed by 24 decode steps; each arm submitted 76 NPU commands and configured once.

| Phi-4 workload | WP-08 tok/s / J/token | Unified tok/s / J/token | Throughput Δ | Energy Δ | NPU commands per arm |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pp512` | 103.200 / 0.2622 | 102.412 / 0.2603 | −0.76% | −0.72% | 99 |
| `pp2048` | 125.864 / 0.2171 | 121.768 / 0.2231 | −3.25% | +2.76% | 396 |
| `tg128` | 3.974 / 7.0465 | 3.976 / 7.0460 | +0.05% | −0.01% | 0 |

| Dense regression arm | Peak process PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | Peak PRIME + reserves (GiB) |
| --- | ---: | ---: | ---: | ---: |
| Gemma WP-08 PPL | 3,463,146 | 29,852,944 | 0 | 1.355 |
| Gemma unified PPL | 3,462,950 | 29,858,080 | 0 | 1.355 |
| Phi-4 WP-08 telemetry | 9,284,381 | 25,826,508 | 20,292 | 6.246 |
| Phi-4 unified telemetry | 9,229,453 | 25,716,584 | 0 | 6.246 |

Both Phi-4 arms dispatched only Q4 projections, configured once, and had no reloads, fallbacks or timeouts.

- `just test-rust`: 39 passed, two ignored. `cargo fmt --all --check` and `cargo clippy --workspace --all-targets --locked -- -D warnings` passed.
- [`0009-vk-add-opt-in-BFP16_XDNA2-decode.patch`](../patches/llama.cpp/0009-vk-add-opt-in-BFP16_XDNA2-decode.patch) confines the upstream diff to `ggml/src/ggml-vulkan/`. Applying patches 0001–0009 to `llama.cpp` `e922afc6e` in a temporary index reproduced the working Vulkan tree.
- All four installed WP-08 files passed the release checksum manifest. The benchmark's explicit unified catalog and its PDI and instruction template passed the evidence manifest.
- The isolated catalog-builder run wrote the 25-shape manifest to `builder-test/unified-4x8/`. Its generated PDI passed all 872 guarded Q4 and BFP16 submissions, including the alternating-mode tests, with one configuration and no timeout.
- The final Vulkan build added guards for packed views and mutation. All 12 packed M=1 and M=4 result buffers matched the measured build byte-for-byte. The final probe verified partial readback through a packed view and rejection of raw view export and unsupported view compute.
- The final build again passed **3,013/3,013 `MUL_MAT`** and **1,728/1,728 `MUL_MAT_ID`** Vulkan cases.
- Completed model arms stayed within the guard limits. The lowest `MemAvailable` was 17,210,692 KiB and the highest mapped PRIME plus reserves was 13.797 GiB. No NPU timeout was observed.
- The read-only power query returned **TURBO (4)** before and after testing. `auto` still resolved to the installed WP-08 catalog.
