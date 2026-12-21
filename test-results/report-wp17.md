# WP-17 — Specialized Q2 and BFP16 catalogs

**Decision:** Promote standalone BFP16 for dominant Q8_0 models. Keep Q2 opt-in because neither Q2 model improved `pp2048` throughput or energy. Dense Q4 models continue to select the verified WP-08 PDI.

Raw evidence: `~/.cache/ggml-xdna/wp17-evidence.XTZhF3/`. The host was an AMD Ryzen AI 7 PRO 350 with Radeon 860M (RADV), Linux `7.3.9-300.fc45.x86_64`. The starting revisions were `ggml-xdna` `5c9f28d4` and `llama.cpp` `bc1362265`, with WP-16 in the working tree. The preflight read `DRM_AMDXDNA_GET_POWER_MODE = 4` (`TURBO`) and verified all four installed WP-08 release checksums. The power mode was queried read-only.

## G17A — Exact affine Q2_XDNA2 tiles

Each tile holds 64 output rows by 64 reduction columns in N-major, K-minor tile order. The matrix requires `K % 256 == 0` and `N % 512 == 0` for the 4×8 path. Four adjacent K tiles carry the four 64-column quarters of each GGUF super-block. The ABI is in `crates/q4-xdna2-abi/src/lib.rs`; cbindgen exports the C layout.

| Offset | Bytes | Contents |
| ---: | ---: | --- |
| 0 | 1,024 | 256 little-endian quant words, indexed by `[16-column group][row]`. Each word stores sixteen 2-bit quants, low bits first. |
| 1,024 | 256 | One coefficient byte per group and row: low nibble `sc`, high nibble `m`. |
| 1,280 | 256 | One little-endian factor word per row: low binary16 `d`, high binary16 `dmin`, copied from the GGUF block. |

The tile is 1,536 bytes, aligned to 256 bytes. This is **3.000 bpw**, or **96 bytes per 256 weights** (+14.286% over GGUF's 84 bytes). The shared weights preserve `w = (d × sc) × q − dmin × m` exactly. The repacker writes directly to the slab and advises away the source pages after the tensor is packed. Readback reconstructs the original GGUF byte range exactly.

The Rust fixture compared every decoded value with an independent GGUF loop (cosine **1.000000000**) and recovered all original GGUF blocks byte-for-byte. It includes zero minima, binary16 subnormal and normal scales, the maximum finite scale, and varied coefficients and quants. Exact sizes and boundary offsets passed for all four target shapes.

## G17B — Standalone array

`just build-kernels --weight-mode q2` emits `q2-4x8/`. `--weight-mode bfp16` emits `bfp16-4x8/`. The Q2 PDI streams whole compact tiles, expands their affine values to BFP16 in L1, and calls the existing four-strip MMA loop. The specialized templates validate their own reference DMA lengths and stripe offsets. They use ACT_ABI_V3, the padded activation group stride, shim task-group depth 1, and NPU queue depth 1.

| Compiler audit | Q2 | Standalone BFP16 |
| --- | ---: | ---: |
| Largest core data extent | 54,784 B | 53,248 B |
| Core `.text` | 4,752 B | 3,040 B |
| Combined core extent and `.text` | **59,536 B** | 56,288 B |
| Stack per core | 8,192 B | 8,192 B |
| Maximum MemTile extent | 329,216 B | 332,288 B |
| Accumulator spills in the shared hot MMA loop | 0 | 0 |

The first, scalar preparation candidate returned nonfinite output with successful timeline waits. The vectorized preparation uses a fresh block-vector stream for each half-strip, so each seek starts at the intended address. The vectorized PDI passed **16/16** cases at **1.000000000** cosine against the packed-Q2 CPU reference (including BFP16 operand rounding): **336** timeline waits, **one** configuration, **zero** reloads and **zero** timeouts. Outputs were initialized with a nonfinite sentinel and synchronized before and after execution.

The table reports median milliseconds / useful TOPS from 20 warm timeline waits per case. Q4 and BFP16 controls are the [WP-16 measurements](report-wp16.md#g16a--standalone-m512-and-q4_1) on the same host and shape grid.

| K × N | M | Standalone Q2 | WP-08 Q4 | Standalone BFP16 |
| --- | ---: | ---: | ---: | ---: |
| 1536×1024 | 64 | 0.233900 / 0.861 | 0.153323 / 1.313 | 0.110773 / 1.817 |
| 1536×1024 | 192 | 0.280797 / 2.151 | 0.204224 / 2.957 | 0.168992 / 3.574 |
| 1536×1024 | 256 | 0.310699 / 2.592 | 0.237050 / 3.397 | 0.191615 / 4.203 |
| 1536×1024 | 512 | 0.574314 / 2.804 | 0.422805 / 3.809 | 0.353344 / 4.558 |
| 5120×5120 | 64 | 3.060610 / 1.096 | 1.690888 / 1.984 | 0.975764 / 3.439 |
| 5120×5120 | 192 | 3.565955 / 2.823 | 2.230592 / 4.513 | 1.633925 / 6.161 |
| 5120×5120 | 256 | 3.883417 / 3.456 | 2.602606 / 5.157 | 1.992053 / 6.738 |
| 5120×5120 | 512 | 7.743870 / 3.466 | 5.128808 / 5.234 | 3.997532 / 6.715 |
| 5120×17408 | 64 | 10.193938 / 1.119 | 5.617757 / 2.031 | 3.228307 / 3.534 |
| 5120×17408 | 192 | 11.938802 / 2.867 | 7.502088 / 4.562 | 5.570187 / 6.144 |
| 5120×17408 | 256 | 13.154881 / 3.469 | 8.834151 / 5.166 | 6.847778 / 6.664 |
| 5120×17408 | 512 | 26.265705 / 3.475 | 17.524145 / 5.208 | 13.637030 / 6.693 |
| 2560×10240 | 64 | 3.055060 / 1.098 | 1.687371 / 1.989 | 1.052993 / 3.187 |
| 2560×10240 | 192 | 3.681662 / 2.734 | 2.376466 / 4.236 | 1.924321 / 5.231 |
| 2560×10240 | 256 | 4.125121 / 3.254 | 2.915177 / 4.604 | 2.411106 / 5.567 |
| 2560×10240 | 512 | 8.204886 / 3.272 | 5.765709 / 4.656 | 4.778078 / 5.618 |

## G17C — Single-copy Vulkan decode

`mul_mat_vec_q2_xdna2.comp` consumes the same `AMDXDNA_BO_SHARE` allocation as the NPU. The probe verified the Q2 and NPU-mappable export flags, byte-exact full and partial readback, rejection of packed-view raw export, and rejection of unsupported view compute. Timings are medians of 51 synchronized graph executions after five warmups.

| K × N | M | Stock Q2_K µs/op | Packed Q2 µs/op | Latency Δ | Cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5120×5120 | 1 | 279.576 | 280.387 | +0.29% | 0.999992810 |
| 5120×17408 | 1 | 761.311 | 895.503 | +17.63% | 0.999992674 |
| 5120×5120 | 4 | 276.639 | 775.116 | +180.19% | 0.999992863 |
| 5120×17408 | 4 | 799.122 | 3,398.175 | +325.24% | 0.999992744 |

The earlier pair measured +8.61% and +15.81% M=1 latency. Cosine was unchanged. M=4 uses the same correctness fallback, with one weight pass per activation row. Stock-path Vulkan conformance on the final measurement build passed **3,013/3,013 `MUL_MAT`** and **1,728/1,728 `MUL_MAT_ID`**.

## G17D — Load-time selection and model comparisons

The Vulkan weight planner tallies eligible dense matrix elements by quantization before shared allocation. It uses the existing MoE detection before choosing a catalog. `auto` and an unset catalog variable use this selection; an explicit path bypasses the histogram. Q4 uses the installed banked WP-08 catalog. The specialized catalogs live alongside it in the standard search roots. `GGML_XDNA_Q2=1` and `GGML_XDNA_BFP16_QUANTS=q8_0` opt into the respective auto candidates for the promotion tests; the explicit unified catalog remains available for experiments. A catalog is held while its native slabs live, so a concurrent incompatible load cannot reconfigure tensors belonging to another model.

| Pinned GGUF | Bytes | SHA-256 |
| --- | ---: | --- |
| `Qwen_Qwen3-14B-Q2_K.gguf`, Bartowski `bd080f768a6401c2d5a7fa53a2e50cd8218a9ce2` | 5,753,984,032 | `4496a2dc7805120ae48c381e41bc81abee89eb7a82c5f33f72868f5d973e2cb2` |
| `Qwen2.5-32B-Instruct-Q2_K.gguf`, Bartowski `2116cbb385b8ce3a4d28cf3bf1cd2039a55821a6` | 12,313,099,136 | `523ccba36e7ef9669b15cb504fde034630082a74c62e0224409a62044704d4e6` |

Both Hugging Face LFS checksums and sizes were verified. The Q8_0 and Q6_K controls reuse the [verified WP-16 files](report-wp16.md#g16d--model-inputs-and-telemetry).

| Model | GGUF tensor counts | Eligible dense elements by quantization |
| --- | --- | --- |
| Qwen3-14B Q2_K | F32 161; Q2_K 161; Q3_K 80; Q4_K 40; Q6_K 1 | Q2_K 8,178,892,800; Q3_K 4,613,734,400 |
| Qwen2.5-32B Q2_K | F32 321; Q2_K 257; Q3_K 128; Q4_K 64; Q6_K 1 | Q2_K 19,797,114,880; Q3_K 10,737,418,240 |
| Qwen3-14B Q8_0 | F32 161; Q8_0 282 | Q8_0 12,792,627,200 |
| Qwen3-14B Q6_K | F32 161; Q6_K 282 | Q6_K 12,792,627,200 |

The stock and auto arms used the same build on `Vulkan0`, full GPU offload, mmap, eight threads, `-b 512 -ub 512`, and one measured repetition without warmup. PPT J/token is estimated from AMDGPU hwmon. The stock arm disabled shared placement and repacking. Each arm ran under the 5 GiB `MemAvailable`, 1 GiB per-arm swap-growth, and 18 GiB PRIME limits. Parity used a fixed 512-token WikiText-2 prompt and two decode steps with identical stock token history.

| Model / arm | `pp512` tok/s / J/token | `pp2048` tok/s / J/token | `tg128` tok/s / J/token | NPU commands (`pp512` / `pp2048` / `tg128`) |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-14B Q2_K stock | 146.116 / 0.2512 | 150.238 / 0.2431 | 6.877 / 5.2297 | 0 / 0 / 0 |
| Qwen3-14B Q2_K auto | 96.865 / 0.3312 | 114.931 / 0.2865 | 6.254 / 5.4743 | 118 / 472 / 0 |
| Qwen2.5-32B Q2_K stock | 59.442 / 0.4668 | 59.410 / 0.4713 | 3.176 / 8.8126 | 0 / 0 / 0 |
| Qwen2.5-32B Q2_K auto | 46.139 / 0.5717 | 48.590 / 0.5467 | 2.860 / 9.7872 | 190 / 760 / 0 |
| Qwen3-14B Q8_0 stock | 136.662 / 0.2035 | 141.936 / 0.1973 | 2.585 / 10.8314 | 0 / 0 / 0 |
| Qwen3-14B Q8_0 auto (standalone BFP16) | 112.148 / 0.2409 | 164.529 / 0.1684 | 2.381 / 11.7637 | 197 / 788 / 0 |
| Qwen3-14B Q8_0 WP-16 stock | 140.637 / 0.2736 | 148.074 / 0.2447 | 2.547 / 14.0633 | 0 / 0 / 0 |
| Qwen3-14B Q8_0 WP-16 unified | 127.230 / 0.2482 | 166.086 / 0.1989 | 2.333 / 14.9948 | 197 / 788 / 0 |

| Model / arm | Peak process PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | Peak PRIME + reserves (GiB) |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-14B Q2_K stock | 5,727,858 | 32,530,156 | 0 | 0.000 |
| Qwen3-14B Q2_K auto | 5,885,229 | 28,543,208 | 0 | 3.250 |
| Qwen2.5-32B Q2_K stock | 12,132,957 | 26,398,468 | 0 | 0.000 |
| Qwen2.5-32B Q2_K auto | 12,637,487 | 24,262,828 | 0 | 7.219 |
| Qwen3-14B Q8_0 stock | 15,438,178 | 23,729,624 | 0 | 0.000 |
| Qwen3-14B Q8_0 auto | 16,029,957 | 17,739,132 | 7,540 | 13.797 |

Each auto sweep configured once and had zero reloads, fallbacks, or timeouts. Q2 used `q2-4x8`; Q8 used `bfp16-4x8`. The raw directory names ending in `-unified` identify the experimental arm in the shared report script; the actual PDI paths are in each arm's stderr.

| Parity / PPL fixture | Finite logits per step | Stock-relative cosine (prefill / decode 1 / decode 2) | 20-chunk PPL (stock → auto) |
| --- | ---: | --- | --- |
| Qwen3-14B Q2_K | 151,936 | 0.999812770 / 0.999967701 / 0.999900325 | 11.5672 → 11.5725 (+0.046%) |
| Qwen2.5-32B Q2_K | 152,064 | 0.999810898 / 0.999931184 / 0.999864138 | — |
| Qwen3-14B Q8_0 | 151,936 | 0.999902038 / 0.999985113 / 0.999952383 | — |

All three pairs matched greedy IDs `553 21315 75923`. The Q2 PPL arm used context length 512 and submitted 2,400 native commands with one configuration. Qwen3-14B Q6_K preserved stock quantization under `auto`: the placement probe submitted zero NPU commands, mapped zero PRIME, and produced finite logits and the same greedy IDs.

**Q2 stays opt-in.** Qwen3-14B and Qwen2.5-32B retained 90.94% and 90.06% of stock decode, respectively. Their `pp2048` throughput fell 23.50% and 18.21%, with PPT J/token up 17.85% and 16.00%. Both fit in the PRIME window; neither passed the `pp2048` ROI gate.

**Standalone BFP16 is enabled for Q8_0 by default.** Against the same-build stock arm, `pp2048` improved 15.92% and used 14.65% less PPT J/token. Decode retained 92.11% of stock, and `pp512` was 17.94% slower. WP-16's unified catalog had a +12.16% throughput and −18.72% energy result at `pp2048` against its own stock arm. The cross-work-package comparison uses those relative results because stock rates and measured PPT differed between sessions. `GGML_XDNA_BFP16_QUANTS=none` disables automatic BFP16 placement.

On the promoted build, a Q8_0 parity run with the catalog and quant environment variables unset selected `bfp16-4x8` and reproduced the candidate's logits byte-for-byte, with 197 native commands. Final default-path checks for Q2_K and Q6_K both had zero NPU commands and zero mapped PRIME.

## G17E — Q4 regression and closeout

Gemma 4 E2B and Phi-4 both selected the verified WP-08 catalog under `auto`. Gemma reproduced the banked 20-chunk perplexity of **185.8600** and measured **0.356440 ms** for the final warm NPU-to-Vulkan handoff, below the 5 ms target. Gemma PPL used 1,760 Q4 commands and 1.355 GiB peak PRIME including reserves.

| Phi-4 `Q4_K_M` arm | `pp512` tok/s / J/token | `pp2048` tok/s / J/token | `tg128` tok/s / J/token | NPU commands |
| --- | ---: | ---: | ---: | ---: |
| WP-16 `auto` WP-08 | 103.200 / 0.2622 | 125.864 / 0.2171 | 3.974 / 7.0465 | 99 / 396 / 0 |
| WP-17 `auto` WP-08 | 105.787 / 0.2524 | 128.118 / 0.2113 | 3.973 / 7.0461 | 99 / 396 / 0 |

The first same-build explicit control used the banked catalog's static entries and dispatched only 40 / 160 / 0 times, so it is not the equivalent WP-08 control for `auto`'s parametric shape policy. The matched control uses the same banked PDI and instruction files with WP-08's existing parametric policy in an evidence-directory manifest. The installed WP-08 files were left intact.

| Phi-4 workload, promoted build | Explicit parametric WP-08 tok/s / J/token | Auto WP-08 tok/s / J/token | Throughput Δ | Energy Δ |
| --- | ---: | ---: | ---: | ---: |
| `pp512` | 92.532 / 0.2901 | 91.459 / 0.2931 | −1.16% | +1.03% |
| `pp2048` | 127.320 / 0.2146 | 126.724 / 0.2158 | −0.47% | +0.56% |
| `tg128` | 3.857 / 7.2638 | 3.955 / 7.0823 | +2.55% | −2.50% |

Both arms dispatched 99 / 396 / 0 Q4 commands with one configuration, zero reloads and fallbacks, and the same 6.246 GiB PRIME peak. The paired runs verified identical routing and residency. Measured throughput and energy varied slightly; the single pairs do not establish exact 100% numerical equality.

- `just test-rust`: **43 passed, two ignored**. `cargo fmt --all --check` and strict workspace clippy passed.
- [Patch 0010](../patches/llama.cpp/0010-vk-select-XDNA-PDI-and-decode-Q2_XDNA2.patch) builds on [WP-16 patch 0009](../patches/llama.cpp/0009-vk-add-opt-in-BFP16_XDNA2-decode.patch). The 0001–0010 series recreated the edited Vulkan tree from upstream `llama.cpp` `e922afc6e`. All `llama.cpp` edits are under `ggml/src/ggml-vulkan/`.
- No NPU timeout was observed. The largest model-run PRIME peak was **13.797 GiB**, the lowest sampled `MemAvailable` was **17,739,132 KiB**, and peak per-arm swap growth was **284,016 KiB**.
- Both repositories passed `git diff --check`. All four installed WP-08 checksums matched before and after. The final read-only query returned **TURBO (4)**.
