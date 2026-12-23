# WP-20 Verification Report: Close the Vulkan Decode Regression (`Q4_XDNA2` v3 Compact 4.500 bpw Layout)

- **Date:** 2026-12-23
- **Host:** AMD Ryzen AI 7 PRO 350 (Krackan Point, 38 GiB unified RAM), Radeon 860M (RADV `KRACKAN1`, 8 CUs), XDNA 2 4×8 NPU (`/dev/accel/accel0`), power mode `TURBO (4)` (read-only).
- **Evidence directory:** `~/.cache/ggml-xdna/wp20-evidence/`

## Executive Summary

- **Stage 1 (G20A — Shader-only on `Q4_XDNA2` v2 `5.00 bpw`):** Rewriting `mul_mat_vec_q4_xdna2.comp` to a coalesced 64-row 4-wave Wave32 GEMV shader with `vec4` activations and `subgroupShuffleXor` reduction passed `3,013/3,013` `MUL_MAT` tests, but `tg128` remained **-6.33% to -8.28%** vs. stock Vulkan (`Phi-4 14B`: `-7.16%` to `-7.55%`, `Ornith-1.5-9B`: `-8.28%`, `Gemma 4 E2B`: `-6.33%`). This confirmed the LPDDR5X bandwidth floor imposed by `Q4_XDNA2` v2's `+11.1%` metadata bloat (`5.00 bpw` vs. GGUF `Q4_K`'s `4.50 bpw`) and triggered **Stage 2** per the G20A stop/pivot rule.
- **Stage 2 (G20B & G20C — Compact `Q4_XDNA2` v3 `Q4Xdna2SuperBlock`, exact `4.500 bpw`):**
  - Defined `Q4Xdna2SuperBlock` (`9,216 B` per `64×256` super-block, 256-byte aligned, **0% byte overhead vs. GGUF `Q4_K`**) in [`crates/q4-xdna2-abi/src/lib.rs`](../crates/q4-xdna2-abi/src/lib.rs) and exported `q4_xdna2_superblock_t` via `cbindgen`.
  - Implemented zero-duplication streaming repacker & byte-exact range unpacker in [`crates/xdna-repack/src/q4v3.rs`](../crates/xdna-repack/src/q4v3.rs) (`max_err = 0.0`, byte-exact GGUF `Q4_K` round-trip).
  - Compiled `q4v3-4x8-v4-m512` AIE2P kernel (`9 × 1,024 B` weight chunks per super-block, `HalfFactor` decoded once per 4 K-tiles, `.text = 8,672 B`, `depth = 4` weight FIFO). Standalone `5120×17408 M=512` reached **9.283 TOPS** (**99.44%** of WP-19 `q4` baseline, passing G20B `>= 99%`) with cosine `0.999996` and 0 TDRs.
  - Added coalesced 128-byte unit-stride Vulkan shaders `mul_mat_vec_q4v3_xdna2.comp` (`M=1`, 64 rows/WG, 2 `mb_n` blocks/wave) and 4-token-tiled `mul_mat_q4v3_xdna2.comp` (`M>1`).
  - **G20C Passed on all 4 models:** `tg128` within **`-0.79%` to `-2.66%`** of same-build stock Vulkan (clearing the `-3.0%` target), PRIME footprint reduced **-10.4% to -12.5%**, `pp2048` up to **+34.90%** over stock, Gemma 20-chunk PPL exact match (**`185.8600`**), `3,013/3,013` `MUL_MAT` and `1,728/1,728` `MUL_MAT_ID` passed.

## Stage 1 (G20A) Diagnostic Results (`Q4_XDNA2` v2, `5.00 bpw`)

| Model | Stock `tg128` | Stage 1 v2 `tg128` | Δ vs. Stock | Decision |
| :--- | ---: | ---: | ---: | :--- |
| Gemma 4 E2B `Q4_K_M` | 25.406 tok/s | 23.797 tok/s | -6.33% | Trigger Stage 2 |
| Ornith-1.5-9B `Q4_K_M` | 7.455 tok/s | 6.838 tok/s | -8.28% | Trigger Stage 2 |
| Phi-4 14B `Q4_K_M` | 4.491 tok/s | 4.152 tok/s | -7.55% (-7.16% on `tg64`) | Trigger Stage 2 |

## Compiler & Resource Audit (`q4v3-4x8-v4-m512`, 4×8 Array)

Audited from compiled 32-core ELFs (`elf-size.log`, `elf-disassembly.log`), placed tile memory map (`input_with_addresses.mlir`), and transaction binary (`q4_xdna2_gemm_runtime.insts.bin`) under `~/.cache/ggml-xdna/kernels/q4v3-4x8-v4-m512/`.

| Metric | `q4v3-4x8-v4-m512` | Hardware Limit / Gate |
| :--- | ---: | :--- |
| Activation ABI / slices | `v4` / `4 × 1,152 B` (`Tile(0,2,4,6,0)`) | 4 channels |
| `token_tiles` (`M_group`) | `8` (`512` tokens/weight pass) | 1 weight pass for `-ub 512` |
| Weight FIFO / super-block stream | `depth = 4` × `1,024 B` (`9 × 1,024 B` / `64×256`) | Fits DM & MemTile |
| DMA template size / ops | `3,952 B` / `120` ops | Shim task-group depth 1 |
| Core DM data extent (all 32 cores) | **`55,424 B`** (`54.13 KiB`; `2,048 B` stack + `50,048 B` buffers + `3,328 B` alignment gaps) | `<= 65,536 B` (64 KiB DM; **`10,112 B` / `9.88 KiB` headroom**) |
| Core `.text` (all 32 cores) | **`8,672 B`** (`0x21e0`, `8.47 KiB`, `52.9%` of PM) | `<= 16,384 B` (16 KiB PM) |
| MemTile extent (odd cols `1,3,5,7`) | **`459,776 B`** (`449.00 KiB`; `69,632 B` payload across 8 banks: `4 × 16,384 B` out + `4 × 1,024 B` wt) | `<= 524,288 B` (512 KiB; **`64,512 B` / `63.00 KiB` headroom**) |
| MemTile extent (even cols `0,2,4,6`) | **`394,368 B`** (`385.13 KiB`; `71,936 B` payload across 7 banks: `4 × 16,384 B` out + `4,096 B` wt + `2 × 1,152 B` act) | `<= 524,288 B` (512 KiB; **`129,920 B` / `126.88 KiB` headroom**) |
| Configured worker stack (`q4_xdna2_array.py:314`) | **`2,048 B`** (`0x00000..0x00800`, `sp = 0x70000`) | Tightened from `3,072 B` (`q4`) |
| Worst-case call-chain stack frame | **`768 B`** (`_main_init` `64 B` → `main` `128 B` → `q4v3_xdna2_decode_header` `576 B`; `704 B` from `main`) | **`1,280 B` (`62.5%`) headroom** (`37.5%` utilization) |
| Hot-loop (`q4_xdna2_gemm_stream_16x64`) stack/acc spills | **`0`** (`0` stack pointer accesses) | `0` spills |

Per-function static stack frames in `elfs_main_core_0_2.elf` (`elf-disassembly.log`; every function's max negative `[sp, #-off]` matches its `paddxm [sp]` allocation with `0` positive offsets):
- `_main_init`: **`64 B`** (`0x40`) → calls `main`
- `main`: **`128 B`** (`0x80`) → calls leaf kernels only
- `q4v3_xdna2_decode_header`: **`576 B`** (`0x240`, leaf — worst-case total **`768 B`**)
- `q4v3_xdna2_prepare_half`: **`64 B`** (`0x40`, leaf — total `256 B`)
- `q4_xdna2_gemm_{zero,stream,finalize,emit}_16x64`: **`0 B`** (leaf — total `192 B`)

## Stage 2 (G20B) Standalone 4×8 NPU Throughput (`q4v3-4x8-v4-m512`)

| Shape (`K×N`) | `M` | Cosine vs. BFP16 Ref | Wait ms | TOPS | vs. WP-19 `q4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `1536×1024` | 512 | `0.999998319` | 0.2883 | 5.586 | 99.8% |
| `2560×10240` | 512 | `0.999997594` | 3.3264 | 8.070 | 99.6% |
| `5120×5120` | 512 | `0.999995657` | 2.9463 | 9.111 | 99.2% |
| `5120×17408` | 512 | `0.999995663` | 9.8314 | **9.283** | **99.4%** |

- Alternating & tail dispatch probe (20 dispatches across `M=64, 192, 320, 512`): **PASS** (0 reloads, 0 TDRs).

## Stage 2 (G20C) Full-Model Decode & Prefill Results (`q4v3-4x8-v4-m512` vs. Same-Build Stock Vulkan)

| Model | Stock `tg128` | WP-20 v3 `tg128` | `tg128` Δ | Decode PPT (Stock → v3) | Decode J/tok Δ | Stock `pp512` → v3 (`Δ`) | Stock `pp2048` → v3 (`Δ`) | Peak PRIME (vs. WP-19 v2) | Warnings |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemma 4 E2B `Q4_K_M`** | 25.396 | **24.946** | **-1.77%** | 26.9W → 27.8W | +5.50% | 1922.1 → **1962.1** (**+2.08%**) | 1953.4 → **2000.4** (**+2.41%**) | **1.185 GiB** (-12.5%) | 0 |
| **Ornith-1.5-9B `Q4_K_M`** | 7.437 | **7.239** | **-2.66%** | 33.0W → 34.8W | +8.15% | 220.2 → **285.1** (**+29.47%**) | 217.7 → **286.2** (**+31.46%**) | **3.442 GiB** | 0 |
| **Phi-4 14B `Q4_K_M`** | 4.495 | **4.446** | **-1.09%** | 27.9W → 27.9W | **+1.16%** | 125.5 → **173.6** (**+38.32%**) | 124.5 → **167.9** (**+34.90%**) | **5.557 GiB** (-11.0%) | 0 |
| **Qwen3.8-27B `UD-Q4_K_M`** | 2.442 | **2.423** | **-0.79%** | 27.9W → 27.7W | **+0.40%** | 69.6 → 67.4 (-3.22%) | 69.9 → 67.8 (-2.94%) | **2.751 GiB** (-10.4%) | 0 |

## Conformance & Quality Gates

- **Rust Unit Tests (`q4-xdna2-abi` + `xdna-repack`):** Byte-exact GGUF `Q4_K` round-trip (full & arbitrary byte ranges) and `max_err == 0.0` FP32 dequantization.
- **`test-backend-ops -b Vulkan0 -o MUL_MAT` (`GGML_XDNA_REPACK_V3=1`):** **`3,013/3,013` passed**.
- **`test-backend-ops -b Vulkan0 -o MUL_MAT` (`GGML_XDNA_REPACK=1`, v2):** **`3,013/3,013` passed**.
- **`test-backend-ops -b Vulkan0 -o MUL_MAT_ID` (`GGML_XDNA_REPACK_V3=1`):** **`1,728/1,728` passed**.
- **Gemma 4 E2B 20-chunk WikiText-2 PPL (`q4v3-4x8-v4-m512`):** **`185.8600 +/- 13.94056`** (exact match to v0.8.0 and WP-19, `0` warnings).
