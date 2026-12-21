# WP-15 — Q4_0 repacking and native BFP16 weights

Raw inventory, logits, build output, and guarded-run logs: `~/.cache/ggml-xdna/wp15-evidence.f1UYZP/`.

## Host and inputs

The preflight read `DRM_AMDXDNA_GET_POWER_MODE = 4` (`TURBO`) on `/dev/accel/accel0`. `tuned` reported `throughput-performance`. ThinkPad ACPI reported `performance` and AMD PMF reported `balanced`, giving an aggregate ACPI value of `custom`. No power settings were written. Vulkan was Radeon 860M (RADV KRACKAN1). The baseline build is `ggml-xdna` `5c9f28d` and `llama.cpp` `bc1362265`, with the installed WP-08 4×8 M256 catalog selected by `auto`. Its four files passed the release checksum manifest.

| Model | GGUF bytes | SHA-256 |
| --- | ---: | --- |
| Bolt E4B `Q4_0` | 5,223,863,648 | `576045a32183bd9945ecf4b7b007592da8eaa9f277beb7de566101571b1b6628` |
| Bolt E4B `Q4_K_M` | 5,162,292,576 | `5f0f982d11bc1408783d13e4440b06e6c1e989024ac26f9a2999cb4c496bedcc` |
| Bolt E4B `UD-Q4_K_XL` | 5,060,482,240 | `84ff34f5834b929043f5ae74799e8d562d4056998f6a5923ceb44831e8ad84d6` |
| Qwen3.8-27B `UD-Q4_K_M` | 16,564,259,744 | `1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529` |

The Bolt `Q4_0` and `Q4_K_M` files are from Bartowski revision `7a243bc11b80212594a71d2ecddde5798a43e265`; the original local links pointed to missing blobs, so both were fetched at that revision and matched the expected blob digests. Bolt `UD-Q4_K_XL` is from the existing Unsloth cache at `b738967d6da3441a7d1c71fcec15e49e32e16ecd`. Qwen is the local WP-10 fixture.

## G15A — GGUF audit and Q4_0

`Aligned ≥8M` counts metadata entries with `K % 64 == 0`, `N % 512 == 0`, and `K × N >= 8,388,608`. `Dense ≥8M / all` applies the WP-08 dimensional envelope, excludes output and embedding names, and gives counts with the default cutoff and with the cutoff disabled. These are shape counts; actual graph use and backend placement can reduce dispatch counts. Shapes are `K × N (count)`; a type absent from a table has zero tensors.

### Bolt E4B `Q4_0`

| Type | Count | Payload bytes | Aligned ≥8M | Dense ≥8M / all | Shapes |
| --- | ---: | ---: | ---: | ---: | --- |
| `BF16` | 1 | 55,050,240 | 1 | 1 / 1 | 2560×10752 (1) |
| `F32` | 339 | 2,263,208 | 0 | 0 / 0 | 1×1 (42), 256×1 (72), 512×1 (14), 2560×1 (211) |
| `Q4_0` | 352 | 2,111,569,920 | 134 | 134 / 310 | 256×2560 (42), 2048×2560 (35), 2560×256 (42), 2560×512 (70), 2560×1024 (14), 2560×2048 (15), 2560×4096 (6), 2560×10240 (84), 4096×2560 (7), 10240×2560 (37) |
| `Q4_1` | 5 | 81,920,000 | 5 | 5 / 5 | 10240×2560 (5) |
| `Q6_K` | 23 | 2,957,230,080 | 3 | 1 / 21 | 2560×2048 (20), 2560×4096 (1), 2560×262144 (1), 10752×262144 (1) |

### Bolt E4B `Q4_K_M`

| Type | Count | Payload bytes | Aligned ≥8M | Dense ≥8M / all | Shapes |
| --- | ---: | ---: | ---: | ---: | --- |
| `BF16` | 1 | 55,050,240 | 1 | 1 / 1 | 2560×10752 (1) |
| `F32` | 339 | 2,263,208 | 0 | 0 / 0 | 1×1 (42), 256×1 (72), 512×1 (14), 2560×1 (211) |
| `Q4_K` | 158 | 1,829,928,960 | 122 | 122 / 158 | 2560×512 (30), 2560×1024 (6), 2560×10240 (82), 10240×2560 (40) |
| `Q5_K` | 1 | 1,937,768,448 | 1 | 0 / 0 | 10752×262144 (1) |
| `Q6_K` | 7 | 627,916,800 | 7 | 6 / 6 | 2560×4096 (4), 2560×10240 (1), 2560×262144 (1), 10240×2560 (1) |
| `Q8_0` | 214 | 693,534,720 | 12 | 12 / 172 | 256×2560 (42), 2048×2560 (35), 2560×256 (42), 2560×512 (40), 2560×1024 (8), 2560×2048 (35), 2560×4096 (3), 2560×10240 (1), 4096×2560 (7), 10240×2560 (1) |

### Bolt E4B `UD-Q4_K_XL`

| Type | Count | Payload bytes | Aligned ≥8M | Dense ≥8M / all | Shapes |
| --- | ---: | ---: | ---: | ---: | --- |
| `BF16` | 1 | 55,050,240 | 1 | 1 / 1 | 2560×10752 (1) |
| `F32` | 339 | 2,263,208 | 0 | 0 / 0 | 1×1 (42), 256×1 (72), 512×1 (14), 2560×1 (211) |
| `IQ4_NL` | 1 | 1,585,446,912 | 1 | 0 / 0 | 10752×262144 (1) |
| `Q4_K` | 36 | 30,965,760 | 0 | 0 / 36 | 2560×512 (30), 2560×1024 (6) |
| `Q5_K` | 136 | 2,314,076,160 | 101 | 100 / 135 | 2560×2048 (35), 2560×4096 (7), 2560×10240 (62), 2560×262144 (1), 10240×2560 (31) |
| `Q6_K` | 75 | 920,371,200 | 40 | 40 / 75 | 2048×2560 (35), 2560×10240 (22), 4096×2560 (7), 10240×2560 (11) |
| `Q8_0` | 132 | 136,478,720 | 0 | 0 / 90 | 256×2560 (42), 2560×256 (42), 2560×512 (40), 2560×1024 (8) |

### Qwen3.8-27B `UD-Q4_K_M`

| Type | Count | Payload bytes | Aligned ≥8M | Dense ≥8M / all | Shapes |
| --- | ---: | ---: | ---: | ---: | --- |
| `F32` | 360 | 10,686,464 | 0 | 0 / 0 | 4×10240 (48), 48×1 (96), 128×1 (48), 256×1 (34), 5120×1 (134) |
| `IQ3_S` | 2 | 76,595,200 | 2 | 2 / 2 | 5120×17408 (1), 17408×5120 (1) |
| `IQ4_NL` | 9 | 430,571,520 | 9 | 9 / 9 | 5120×10240 (1), 5120×17408 (4), 17408×5120 (4) |
| `IQ4_XS` | 142 | 5,695,897,600 | 142 | 142 / 142 | 5120×6144 (15), 5120×10240 (11), 5120×12288 (10), 5120×17408 (72), 6144×5120 (7), 17408×5120 (27) |
| `Q3_K` | 2 | 76,595,200 | 2 | 2 / 2 | 5120×17408 (2) |
| `Q4_K` | 74 | 3,142,287,360 | 73 | 72 / 73 | 5120×1024 (1), 5120×6144 (18), 5120×10240 (20), 5120×12288 (4), 5120×17408 (17), 5120×248320 (1), 6144×5120 (4), 17408×5120 (9) |
| `Q5_K` | 142 | 5,230,100,480 | 130 | 130 / 142 | 5120×1024 (12), 5120×6144 (15), 5120×10240 (16), 5120×12288 (2), 5120×17408 (31), 6144×5120 (44), 17408×5120 (22) |
| `Q6_K` | 28 | 1,804,185,600 | 18 | 17 / 27 | 5120×1024 (10), 5120×12288 (1), 5120×17408 (3), 5120×248320 (1), 6144×5120 (10), 10240×5120 (1), 17408×5120 (2) |
| `Q8_0` | 107 | 86,343,680 | 0 | 0 / 11 | 5120×48 (96), 5120×1024 (11) |

### Projected weights and PRIME usage

Native `BFP16_XDNA2` needs 288 bytes per 256 weights. Relative to the complete GGUF blocks, the expansion is **5.88%** for `Q8_0`, **37.14%** for `Q6_K`, and **63.64%** for `Q5_K`. The table replaces eligible `Q4_0`/`Q4_K` payloads with 5 bpw and eligible `Q8_0`/`Q6_K`/`Q5_K` payloads with 9 bpw. Ordinary Vulkan allocations retain their original format.

| Model | Cutoff | Q4 packed bytes | BFP16 from `Q8_0` / `Q6_K` / `Q5_K` (bytes) | PRIME weight payload (bytes) | Full resident weight payload (bytes) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bolt E4B `Q4_0` | 8,388,608 | 2,067,660,800 | 0 / 11,796,480 / 0 | 2,079,457,280 | 5,417,994,408 |
| Bolt E4B `Q4_0` | 0 | 2,328,985,600 | 0 / 129,761,280 / 0 | 2,458,746,880 | 5,476,075,688 |
| Bolt E4B `Q4_K_M` | 8,388,608 | 1,998,848,000 | 176,947,200 / 106,168,320 / 0 | 2,281,963,520 | 5,384,931,496 |
| Bolt E4B `Q4_K_M` | 0 | 2,033,254,400 | 703,365,120 / 106,168,320 / 0 | 2,842,787,840 | 5,417,617,576 |
| Bolt E4B `UD-Q4_K_XL` | 8,388,608 | 0 | 0 / 1,055,784,960 / 2,825,256,960 | 3,881,041,920 | 6,429,305,000 |
| Bolt E4B `UD-Q4_K_XL` | 0 | 34,406,400 | 113,541,120 / 1,262,223,360 / 3,031,695,360 | 4,441,866,240 | 6,575,245,480 |
| Qwen3.8-27B `UD-Q4_K_M` | 8,388,608 | 2,693,529,600 | 0 / 985,006,080 / 8,487,567,360 | 12,166,103,040 | 20,390,109,184 |
| Qwen3.8-27B `UD-Q4_K_M` | 0 | 2,696,806,400 | 64,880,640 / 1,043,988,480 / 8,558,346,240 | 12,364,021,760 | 20,437,540,864 |

The projected PRIME weight payload is **11.331 GiB** for Qwen and **3.615 GiB** for Bolt XL at the default cutoff. Qwen’s full weight payload is **18.990 GiB**, including ordinary Vulkan weights. PRIME is a separate budget; actual usage including arena alignment, graph buffers and runtime reserves must be measured. If every higher-precision block were converted regardless of placement, the theoretical weight-only payloads would be 20,556,713,984 bytes for Qwen and 6,867,126,440 bytes for Bolt XL. With only `q8_0,q6_k` enabled at the default cutoff, Qwen would add just 17 BFP16 matrices and Bolt XL just 40: neither file has eligible `Q8_0` at that cutoff.

The existing Rust `Q4_0` repacker, placement hook, WP-08 kernel, and Vulkan decode path already handled `Q4_0`. The new Rust regression covers `K=192, N=512` through the direct repack entry point and requires byte-identical unpacking and zero error vs. FP32 dequantization (cosine 1.0). No kernel or shader changes were needed for `Q4_0`.

### Bolt E4B quality with the existing WP-08 catalog

All arms used the same binary, `-b 512 -ub 512`, a 512-token WikiText-2 prompt with two decode steps, and the 20-chunk WikiText-2 perplexity run (`-c 512 --no-warmup`). The three cosine values compare logits with identical token histories. Each path produced finite logits and the same greedy IDs (`691, 6984, 528`). The Q4_0 arms increased PPL by 0.370% and 0.062% respectively against their own stock quantization.

| Quant | Mode / cutoff | 20-chunk PPL | Stock-relative cosine: prefill / decode 1 / decode 2 | Repacked Q4 tensors | NPU commands: prompt / PPL | Peak PRIME with reserves (GiB) |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `Q4_0` | Stock | 193.3894 | — | 0 | 0 / 0 | 0 |
| `Q4_0` | Hybrid / 8,388,608 | 194.1042 | 0.999939053 / 0.999908747 / 0.999778152 | 134 | 71 / 2,540 | 2.524 |
| `Q4_0` | Hybrid / 0 | 193.5092 | 0.999910137 / 0.999744662 / 0.999788088 | 310 | 152 / 4,640 | 2.768 |
| `Q4_K_M` | Stock | 144.4836 | — | 0 | 0 / 0 | 0 |
| `Q4_K_M` | Hybrid / 8,388,608 | 144.0734 | 0.999981122 / 0.999982593 / 0.999948630 | 122 | 71 / 2,440 | 2.460 |
| `Q4_K_M` | Hybrid / 0 | 144.0734 | 0.999981122 / 0.999982593 / 0.999948630 | 158 | 71 / 2,440 | 2.492 |
| `UD-Q4_K_XL` | Stock | 154.4924 | — | 0 | 0 / 0 | 0 |
| `UD-Q4_K_XL` | Hybrid / 8,388,608 | 154.4924 | 1.000000000 / 1.000000000 / 1.000000000 | 0 | 0 / 0 | 0 |
| `UD-Q4_K_XL` | Hybrid / 0 | 154.4924 | 1.000000000 / 1.000000000 / 1.000000000 | 36 | 0 / 0 | 0 |

There were zero fallbacks and zero timeouts in these model runs. The guard recorded a minimum of 24,808,392 KiB `MemAvailable` and at most 4 KiB swap growth across the parity and PPL runs. Command counts come from the XDNA dispatch trace. The preload used for these arms did not capture configuration ioctls, so the zero-reload criterion was not independently verified. The UD arms measured the existing Q4 route; all BFP16 command counts were zero. The coverage, dequantization, parity, and PPL checks passed for G15A, with that reload-count gap.

## G15B — Standalone BFP16 prototype; hardware gate stopped

The Rust repacker emits native `bfp16ebs8` in 4,608-byte N-major/K-minor super-tiles. Each 16-row strip interleaves the two adjacent B operands in K order. The worker consumes the DMA buffer directly with `aie::mmul` and derives the operand size from `aie::block_vector<bfp16ebs8, 64>::memory_bytes()` (72 bytes). The existing `Q4_XDNA2` weight ABI v2 and `ACT_ABI_V3` activation layout are unchanged. The prototype is opt-in at IR generation (`weight_mode="bfp16"`, kernel compiled with `BFP16_XDNA2_NATIVE_WEIGHTS`) and has no model-loader registration.

| Rust round-trip source | Cosine vs. FP32 GGUF reference |
| --- | ---: |
| `Q8_0` | 0.999987767 |
| `Q6_K` | 0.999988601 |
| `Q5_K` | 0.999991835 |

| Standalone BFP16 compiler audit | Result |
| --- | ---: |
| Largest core L1 data address extent | 53,248 B |
| FIFO and staged-buffer payload per core | 34,816 B |
| Stack / static data per core | 8,192 / 0 B |
| `.text` per core / sum of `.text` and data extent | 3,040 / 56,288 B |
| Max MemTile address extent | 332,288 B |
| Accumulator spills in the `fp_update_strip<16>` assembly | 0 |
| Shim task-group depth / outstanding NPU commands | 1 / 1 |

The direct KMQ probe initialized and synchronized its output BO before dispatch; preliminary runs without this step returned inconsistent zeros in otherwise matching output. Timings below are the median of 20 warm timeline waits, excluding the first call per shape. TOPS uses `2 × M × K × N / wait`. The inputs were synthetic `Q8_0` weights repacked in Rust and sparse ACT_ABI_V3 activations; the CPU reference reads the packed BFP16 weights and uses the same activations.

| K × N | M | CPU cosine | Warm wait (ms) | Wait TOPS | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| 1536×1024 | 64 | 1.000000000 | 0.112432 | 1.791 | Passed |
| 1536×1024 | 192 | 1.000000000 | 0.164900 | 3.663 | Passed |
| 1536×1024 | 256 | 1.000000000 | 0.193479 | 4.162 | Passed |
| 1536×1024 | 512 | — | — | — | First wait timed out |
| 5120×5120, 5120×17408, Bolt E4B shapes | 64, 192, 256, 512 | — | — | — | Sweep stopped |

The run had one configuration, 64 submissions, and 63 successful waits. It stopped at the first `M=512` command with `xdna-ioctl: wait_error=62` after the probe's 10-second wait bound. The trace is `standalone-final/stderr.log`; `kernel.log` and `journal-tail.log` contain no matching NPU diagnostic, and `dmesg.log` records that direct access was denied. No hardware command was retried after the timeout. The exact worker IR, Peano ELF audit, standalone probe source, and probe-only driver diff are under `catalog/` in the evidence directory.

The unified sketch failed before PDI generation: separate activation, Q4, and BFP16 FIFOs requested three input DMA channels per worker, versus two available. Pinning the broadcast BFP16 FIFO to a core stream port also failed IR verification because that port requires a one-to-one FIFO. There is consequently no linked mixed-core byte breakdown, dense throughput ratio, alternating-quant median, or configuration/reload measurement for a unified PDI. The verified WP-08 fallback still matches all four published checksums.

## G15C — Vulkan decode and default

The hardware stop left the Vulkan BFP16 shader, shared-slab GEMV microbench, and quant-select override unimplemented. There is no measured M=1 latency or cosine for `Q8_0`, `Q6_K`, or `Q5_K` on either requested shape. No BFP16 source quant is enabled for inference.

## G15D — Full-model telemetry and promotion

The Bolt triad quality results above are for stock versus the existing Q4-only path. Unified `pp512`, `pp2048`, `tg128`, PPT J/token, PSS, command splits, and peak PRIME were not measured.

| Qwen3.8-27B `UD-Q4_K_M` | `pp512` tok/s / J/token | `pp2048` tok/s / J/token | `tg128` tok/s / J/token | Q4 / BFP16 commands (`pp2048`) | PRIME with reserves |
| --- | ---: | ---: | ---: | ---: | ---: |
| Banked WP-10 stock | 66.218 / 0.4173 | 68.805 / 0.4070 | 2.352 / 11.8241 | 0 / 0 | 0 GiB |
| Banked WP-10 hybrid | 62.273 / 0.4370 | 68.829 / 0.4060 | 2.305 / 12.0896 | 272 / 0 | 3.095 GiB |
| WP-15 unified candidate | — | — | — | — | — |

The banked values are from [WP-10](report-wp10.md) and are historical controls. WP-15 produced no same-build Qwen pair, memory extrema, or matched-input Qwen parity result. The promotion rule remains unmet.

## G15E — Closeout

| Check | Result |
| --- | --- |
| `just test-rust` | 37 passed, two ignored |
| `cargo fmt --all --check`; `cargo clippy --workspace --all-targets --locked -- -D warnings` | Passed |
| Vulkan `MUL_MAT` / `MUL_MAT_ID` | No WP-15 rerun after the hardware stop. WP-14 baseline: 3,013 / 3,013 and 1,728 / 1,728. |
| Gemma 4 E2B PPL and warm handoff; Phi-4 or Devstral throughput and energy | No WP-15 hardware rerun. The banked Gemma PPL is 185.8600 and the WP-10 warm handoff is 0.195 ms. |
| Patch series and diff hygiene | Both repos passed `git diff --check`. The eight existing numbered patches recreate the llama.cpp HEAD tree from its upstream merge base; no llama.cpp edits required export. |
| Read-only power check | `DRM_AMDXDNA_GET_POWER_MODE = 4` (`TURBO`) before and after. |
