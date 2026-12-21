---
title: Dense crossover matrix
description: Same-build Vulkan versus hybrid results for 15 dense models.
---

AMD Ryzen AI 7 PRO 350 with Radeon 860M (RADV), using the same build for each pair at `-b 512 -ub 512`. Energy is estimated from AMDGPU hwmon PPT. Percent changes are relative to stock Vulkan. Select a model for the exact GGUF, workload results, dispatch and memory telemetry, and numerical checks.

| Model | Evidence | `pp2048` throughput Δ | `pp2048` PPT J/token Δ | `tg128` throughput Δ | Peak PRIME + reserves (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| [Gemma 4 E2B](../models/gemma-4-e2b-it/) | WP-10/11 | -13.58% | +4.91% | -7.31% | 1.358 |
| [Gemma 4 E4B](../models/gemma-4-e4b-it/) | WP-13 | -5.88% | +2.95% | -7.53% | 1.589 |
| [Llama 3.1 8B](../models/llama-3.1-8b-instruct/) | WP-13 | +3.97% | -8.95% | -8.74% | 3.713 |
| [Qwen3 8B](../models/qwen3-8b/) | WP-13 | +2.90% | -7.08% | -9.26% | 3.731 |
| [MiMo V2.6 Distill Qwen 9B](../models/mimo-v2.6-distill-qwen-9b/) | WP-13 | +2.03% | -3.83% | -8.47% | 3.767 |
| [Gemma 4 12B](../models/gemma-4-12b-it/) | WP-11 | -0.34% | -24.77% | -6.82% | 4.417 |
| [DeepSeek R1 Distill Qwen 14B](../models/deepseek-r1-distill-qwen-14b/) | WP-13 | +3.98% | -8.87% | -9.50% | 6.812 |
| [Phi-4 14B](../models/phi-4-14b/) | WP-12 | +3.60% | -35.19% | -6.66% | 6.246 |
| [Qwen3 14B](../models/qwen3-14b/) | WP-13 | +5.76% | -12.20% | -8.96% | 6.802 |
| [Devstral Small 2 24B](../models/devstral-small-2-24b-instruct-2512/) | WP-11 | +8.48% | -32.92% | -6.96% | 10.888 |
| [Mistral Small 3.2 24B](../models/mistral-small-3.2-24b-instruct-2506/) | WP-13 | +14.29% | -21.00% | -9.28% | 10.888 |
| [Qwen3.8-27B](../models/qwen3.8-27b/) | WP-10/11 | +0.03% | -0.25% | -2.00% | 3.095 |
| [Muse-Glimmer 30B](../models/muse-glimmer-1.5-30b/) | WP-10/11 | +14.95% | -20.30% | -5.82% | 12.573 |
| [Gemma 4 31B](../models/gemma-4-31b-it/) | WP-13 | -1.21% | -18.59% | -7.65% | 9.948 |
| [Qwen2.5-32B-Instruct](../models/qwen2.5-32b-instruct/) | WP-10/11 | +11.63% | -16.54% | -7.80% | 15.540 |

The tested GGUFs for these two Qwen models were `Qwen3.8-27B-UD-Q4_K_M.gguf` and `Qwen2.5-32B-Instruct-Q4_K_M.gguf`.

`pp2048` measures prompt processing; `tg128` measures generation. Each pair below is stock / hybrid, using the same runs as the percentage matrix.

| Model | `pp2048` tok/s | `pp2048` PPT J/token | `tg128` tok/s |
| --- | ---: | ---: | ---: |
| Gemma 4 E2B | 1,808.128 / 1,562.619 | 0.0163 / 0.0171 | 25.657 / 23.782 |
| Gemma 4 E4B | 589.176 / 554.547 | 0.0474 / 0.0488 | 12.748 / 11.788 |
| Llama 3.1 8B | 234.262 / 243.561 | 0.1196 / 0.1089 | 8.551 / 7.804 |
| Qwen3 8B | 230.559 / 237.246 | 0.1214 / 0.1128 | 8.426 / 7.646 |
| MiMo V2.6 Distill Qwen 9B | 218.830 / 223.264 | 0.1280 / 0.1231 | 7.011 / 6.417 |
| Gemma 4 12B | 154.147 / 153.616 | 0.3089 / 0.2324 | 5.369 / 5.003 |
| DeepSeek R1 Distill Qwen 14B | 128.049 / 133.141 | 0.2187 / 0.1993 | 4.615 / 4.177 |
| Phi-4 14B | 129.039 / 133.684 | 0.3606 / 0.2337 | 4.445 / 4.149 |
| Qwen3 14B | 131.468 / 139.047 | 0.2131 / 0.1871 | 4.637 / 4.222 |
| Devstral Small 2 24B | 80.353 / 87.168 | 0.5088 / 0.3413 | 2.728 / 2.538 |
| Mistral Small 3.2 24B | 75.996 / 86.857 | 0.3685 / 0.2911 | 2.838 / 2.575 |
| Qwen3.8-27B | 68.805 / 68.829 | 0.4070 / 0.4060 | 2.352 / 2.305 |
| Muse-Glimmer 30B | 72.334 / 83.151 | 0.3872 / 0.3086 | 2.129 / 2.005 |
| Gemma 4 31B | 59.544 / 58.821 | 0.6061 / 0.4934 | 2.016 / 1.862 |
| Qwen2.5-32B-Instruct | 54.809 / 61.186 | 0.5140 / 0.4290 | 1.974 / 1.820 |

Fine-grained MoE experts remain on Vulkan. WP-12 did not meet the indexed decode latency gate and full expert placement exceeded the physical-memory target. WP-13 bypasses dense attention offload by default on MoE models.

## Multi-Quant & Auto-PDI (`Q8_0`, `Q4_0`, `Q2_K`)

These are separate from the banked matrix above.

- **Qwen3-14B Q8_0, auto `bfp16-4x8` vs. stock:** **+15.92%** `pp2048` throughput (**164.529 vs. 141.936 tok/s**) and **14.65% less** PPT energy (**0.1684 vs. 0.1973 J/token**). Decode retained **92.11%** (**2.381 vs. 2.585 tok/s**). Peak PRIME plus reserves was **13.797 GiB**. [WP-17](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp17.md#g17d--load-time-selection-and-model-comparisons)
- **Nemotron-3.5-Bolt-E4B Q4_0, WP-08:** prefill cosine was **0.999939053** at the default cutoff; decode-step cosines were **0.999908747 / 0.999778152**. Greedy IDs matched exactly: `691, 6984, 528`. [WP-15](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp15.md#bolt-e4b-quality-with-the-existing-wp-08-catalog)
- **Standalone 4×8 NPU probes:** peak throughput in the measured shape grid was **6.738 TOPS** for BFP16, **5.234 TOPS** for WP-08 Q4, and **3.475 TOPS** for Q2. Q4 keeps its established path and standalone BFP16 passed the Q8_0 model promotion gate. Q2 is opt-in because neither measured model improved `pp2048` throughput or energy. [WP-16](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp16.md#g16a--standalone-m512-and-q4_1) · [WP-17](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp17.md#g17b--standalone-array)
