# WP-19: Multi-Channel Row-Sliced Activation DMA & AIE2P Throughput (Path A.1)

**Decision: G19A, G19B, and G19C PASSED.** Four-channel row-sliced activation DMA (`ACT_ABI_V4`, 1,152 B per 16-row slice) combined with `token_tiles = 8` (`M_group = 512`) and MemTile `depth = 4` output buffering lifted standalone 4×8 throughput from **6.715 → 12.179 TOPS** (`bfp16`, +81.4%) and **5.234 → 9.335 TOPS** (`q4`, +79.2%), with **0 accumulator spills**, **0 TDRs/reloads**, exact packed-BFP16 accuracy, and up to **+55.4% `pp2048`** (+31.4% on dense 14B `Q4_K_M`) and **+14.3% to +18.4% `pp512`** full-model wins on Krackan Point (Ryzen AI 7 PRO 350 / Radeon 860M).

Raw evidence: `~/.cache/ggml-xdna/wp19-evidence/`. Host power mode read-only preflight: `TURBO (4)`.

---

## Compiler & Resource Audit (`v4-m512`, 4×8 Array)

| Metric | `bfp16-4x8-v4-m512` | `q4-4x8-v4-m512` | Gate |
| :--- | ---: | ---: | :--- |
| Activation ABI / slices | v4 / 4 × 1,152 B (`Tile(0,2,4,6,0)`) | v4 / 4 × 1,152 B (`Tile(0,2,4,6,0)`) | 4 channels |
| `token_tiles` (`M_group`) | 8 (`512` tokens/weight pass) | 8 (`512` tokens/weight pass) | 1 weight pass for `-ub 512` |
| DMA template size / ops | 3,952 B / 120 ops (24 transfers) | 3,952 B / 120 ops (24 transfers) | Shim depth 1 |
| Core data extent | 54,400 B (53.13 KiB) | 56,960 B (55.63 KiB) | Fits 64 KiB DM |
| Core `.text` (16 KiB PM) | 4,320 B | 6,880 B | Fits 16 KiB PM |
| Core data + `.text` | 58,720 B (57.34 KiB) | 63,840 B (62.34 KiB; 59.59 KiB at `out_depth=1`) | `<= 60 KiB` (DM + PM) |
| Stack configured / max frame | 1,024 B / 128 B | 3,072 B / 2,176 B | Safe margin |
| Hot-loop accumulator spills | 0 | 0 | 0 spills |
| Shim task-group / NPU queue depth | 1 / 1 | 1 / 1 | Stable |

---

## G19A & G19B — Standalone 4×8 Shape-Grid Probes

Medians of 20 warm timeline waits after 1 cold dispatch per case, followed by 20 alternating/tail dispatches (`M ∈ {64, 192, 320, 512}`, 0 reloads, 0 TDRs).

### BFP16 Native Weights (`bfp16-4x8-v4-m512` vs. WP-16 v3 Control)

| K × N | M | WP-16 v3 ms / TOPS | WP-19 v4-m512 ms / TOPS | Gain | Act GB/s | Tot GB/s | CPU Cosine |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1536×1024 | 64 | 0.1108 / 1.817 | 0.1199 / 1.680 | −7.5% | 1.85 | 18.80 | 1.000000000 |
| 1536×1024 | 192 | 0.1690 / 3.574 | 0.1505 / 4.014 | +12.3% | 4.41 | 21.40 | 1.000000000 |
| 1536×1024 | 256 | 0.1916 / 4.203 | 0.1711 / 4.707 | +12.0% | 5.17 | 21.64 | 1.000000000 |
| 1536×1024 | 512 | 0.3533 / 4.558 | 0.2417 / 6.664 | +46.2% | 7.32 | 23.32 | 1.000000000 |
| 2560×10240 | 64 | 1.0530 / 3.187 | 1.0328 / 3.249 | +1.9% | 3.57 | 34.66 | 1.000000000 |
| 2560×10240 | 192 | 1.9243 / 5.231 | 1.5434 / 6.522 | +24.7% | 7.17 | 31.37 | 1.000000000 |
| 2560×10240 | 256 | 2.4111 / 5.567 | 1.8249 / 7.355 | +32.1% | 8.08 | 29.99 | 1.000000000 |
| 2560×10240 | 512 | 4.7781 / 5.618 | 3.0705 / 8.742 | +55.6% | 9.60 | 26.04 | 1.000000000 |
| **5120×5120** | **512** | **3.9975 / 6.715** | **2.2040 / 12.179** | **+81.4%** | **13.38** | **31.52** | **1.000000000** |
| **5120×17408** | **512** | **13.6370 / 6.693** | **7.5820 / 12.037** | **+79.8%** | **13.22** | **31.15** | **1.000000000** |

### Q4_XDNA2 Weights (`q4-4x8-v4-m512` vs. WP-08 v3 Control)

| K × N | M | WP-08 v3 ms / TOPS | WP-19 v4-m512 ms / TOPS | Gain | Act GB/s | Tot GB/s | CPU Cosine |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1536×1024 | 64 | 0.1533 / 1.313 | 0.1511 / 1.332 | +1.4% | 1.46 | 9.70 | 0.999996041 |
| 1536×1024 | 192 | 0.2042 / 2.957 | 0.1935 / 3.121 | +5.5% | 3.43 | 12.57 | 0.999995935 |
| 1536×1024 | 256 | 0.2371 / 3.397 | 0.2071 / 3.889 | +14.5% | 4.27 | 14.08 | 0.999995941 |
| 1536×1024 | 512 | 0.4228 / 3.809 | 0.2804 / 5.744 | +50.8% | 6.31 | 17.30 | 0.999995923 |
| 2560×10240 | 64 | 1.6874 / 1.989 | 1.5794 / 2.125 | +6.8% | 2.33 | 14.37 | 0.999996577 |
| 2560×10240 | 192 | 2.3765 / 4.236 | 1.9505 / 5.161 | +21.8% | 5.67 | 18.10 | 0.999996470 |
| 2560×10240 | 256 | 2.9152 / 4.604 | 2.1381 / 6.277 | +36.3% | 6.90 | 19.46 | 0.999996443 |
| 2560×10240 | 512 | 5.7657 / 4.656 | 3.2310 / 8.308 | +78.4% | 9.13 | 20.69 | 0.999996400 |
| **5120×5120** | **512** | **5.1288 / 5.234** | **2.9224 / 9.185** | **+75.5%** | **10.09** | **19.29** | **0.999996743** |
| **5120×17408** | **512** | **17.5241 / 5.208** | **9.7765 / 9.335** | **+79.2%** | **10.26** | **19.60** | **0.999996952** |

---

## G19C — Full-Model Crossover (`-b 512 -ub 512`, Guarded Same-Build Pairs)

| Model | Workload | Stock tok/s | WP-19 tok/s | Δ | Stock J/tok | WP-19 J/tok | Δ | PRIME+res (GiB) | Dispatches / Warns |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemma 4 E2B** (`Q4_K_M`) | `pp512` | 659.478 | 459.236 | −30.36% | 0.0283 | 0.0538 | +90.1% | 1.355 | 190 / 0 |
| | `pp2048` | 1800.541 | 1769.723 | −1.71% | 0.0167 | 0.0168 | +0.6% | | |
| | `tg128` | 25.084 | 23.308 | −7.08% | 1.3129 | 1.4278 | +8.8% | | |
| **Phi-4 14B** (`Q4_K_M`) | `pp512` | 127.377 | **145.522** | **+14.25%** | 0.3082 | 0.2411 | **−21.8%** | 6.246 | 495 / 0 |
| | `pp2048` | 132.033 | **173.439** | **+31.36%** | 0.3392 | 0.2076 | **−38.8%** | | |
| | `tg128` | 4.443 | 4.152 | −6.55% | 7.6644 | 8.3907 | +9.5% | | |
| **Qwen3-14B** (`Q8_0`) | `pp512` | 149.247 | **176.697** | **+18.39%** | 0.2418 | 0.1780 | **−26.4%** | 13.797 | 985 / 0 |
| | `pp2048` | 154.762 | **240.487** | **+55.39%** | 0.2472 | 0.1360 | **−45.0%** | | |
| | `tg128` | 2.607 | 2.520 | −3.34% | 12.7209 | 12.2528 | −3.7% | | |
| **Qwen3.8-27B** (`UD-Q4_K_M`)* | `pp512` | 70.564 | 65.620 | −7.01% | 0.4596 | 0.4257 | −7.4% | 3.095 | 340 / 0 |
| | `pp2048` | 71.556 | 71.219 | −0.47% | 0.4481 | 0.3937 | −12.1% | | |
| | `tg128` | 2.391 | 2.330 | −2.56% | 11.9314 | 11.9779 | +0.4% | | |

*\*Qwen3.8-27B-UD-Q4_K_M is a mixed-quantization hybrid model where only 3.095 GiB of projections are Q4_K.*

* **Gemma 4 E2B WikiText-2 (20 chunks, `c=512, b=512, ub=512`):** `185.8600` (exact match to v0.8.0 `185.8600`, 1,760 NPU dispatches, 0 warnings/fallbacks).
* **Prefill Wall-Time Profile (Remaining CPU Middleman Target for WP-21):**
  * Phi-4 14B `Q4_K_M`: `native = 7,526.5 ms` (`pack = 892.3 ms`, `flush = 527.9 ms`, `watchdog = 272.1 ms`, `sync/bind = 50.8 ms` → **23.2% CPU overhead**).
  * Qwen3-14B `Q8_0`: `native = 7,671.2 ms` (`pack = 1,330.4 ms`, `flush = 795.2 ms`, `watchdog = 840.2 ms`, `sync/bind = 92.1 ms` → **39.9% CPU overhead**).
