# WP-13 — Phi-4 rollback milestone, MoE bypass, and dense crossover

Raw logs, ioctl traces, memory samples, and logits are in `~/.cache/ggml-xdna/wp13-evidence/`.

## G13-Tag — Phi-4 baseline

| Repository | Commit tagged `v0.6-phi4-fix` |
| --- | --- |
| `ggml-xdna` | `1b0b4c96c65e75f9efe3e7ec09536e531c301c6f` |
| `third_party/llama.cpp` | `b6c1ac264a4ebbc1a133f20caa1bcb5e3e006069` |

The tags are local. The experimental indexed-reader patch `0008` was reverse-applied and removed. The existing Vulkan commit was already the clean `0001`–`0007` baseline; patch `0007` reverse-applied in check mode and the upstream diff was confined to `ggml/src/ggml-vulkan/`. The root tag includes the Rust-only Phi-4 reshape fix and the existing expert-slice repacker unit test. The pre-existing experimental 4×4 catalog source change is outside the tag and was left untouched.

Vulkan passed `3,013/3,013` `MUL_MAT` and `1,728/1,728` `MUL_MAT_ID`; Rust passed 24 tests (two ignored). In the guarded Phi-4 WikiText-2 run all 40 attention outputs reported `supports=1`, with 99 commands, one configuration, zero reloads/fallbacks/timeouts, and finite logits with greedy IDs `1461, 439, 330`.

## G13-MoE-Bypass — design and fixture

`GGML_XDNA_BYPASS_MOE` defaults to `1`; `0` allows the original dense-projection placement on MoE models. Before allocating Vulkan model slabs, the planner scans the complete tensor list for routed expert weights (`*_exps.weight` with `ne[2] > 1`) or the model's expert router (`*.ffn_gate_inp.weight`). Matching weight buffers use ordinary Vulkan storage without XDNA BO sharing or repacking. Vulkan skips native graph optimization and dispatch for graphs containing `MUL_MAT_ID`; the Rust backend also rejects direct indexed graphs before any submission.

KV and graph arenas use ordinary Vulkan storage when only bypassed models are live on the device. A coexisting native model retains shared arena allocation; the indexed-graph guard still prevents NPU submissions in graphs that contain `MUL_MAT_ID`. The verified configuration uses one Vulkan device; custom tensor placement that splits both expert and router weights away from a Vulkan allocation was not tested. The Vulkan hook is in [`0008-vk-bypass-xdna-for-moe-models.patch`](../patches/llama.cpp/0008-vk-bypass-xdna-for-moe-models.patch), commit `bc136226583caede6f2cb7affa355a5e17b5cb55`. The patch applies to the tag, reproduces the committed tree, and reverse-applies to the new tree. All changes are under `ggml/src/ggml-vulkan/`, with no shader edits.

The original MoE GGUFs were already removed by the user. WP-11 provides the historical reference below; WP-13 tests the replacement `OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf` (4,213,513,024 bytes, SHA-256 `3bd9ec48045f526508956ef663c5c11dbb3ef791a06f4e10a6be88379c40e1fe`). The replacement remains cached.

| Historical WP-11 fixture, `-b 512 -ub 512` | Mode | pp512 tok/s | pp2048 tok/s | tg128 tok/s | pp512 commands | PRIME + reserves (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-Coder 30B | Stock | 263.492 | 311.649 | 16.318 | 0 | 0.000 |
| Qwen3-Coder 30B | Dense hybrid, equivalent to opt-in | 192.544 | 283.717 | 17.704 | 48 | 0.860 |
| Gemma 4 26B | Stock | 249.611 | 296.297 | 11.863 | 0 | 0.000 |
| Gemma 4 26B | Dense hybrid, equivalent to opt-in | 204.334 | 298.533 | 12.195 | 16 | 0.707 |

Throughput / AMDGPU PPT J/token / `EXEC_CMD` per workload, `-b 512 -ub 512`. The 2048×2048 dense projections need the placement cutoff disabled for the opt-in control; the explicit `1` run uses the same cutoff to test that bypass takes precedence.

| Model / mode | `pp512` | `pp2048` | `tg128` | Configs / reloads / fallbacks / timeouts |
| --- | ---: | ---: | ---: | ---: |
| OLMoE / stock | 705.541 / 0.0356 / 0 | 1,020.152 / 0.0394 / 0 | 46.083 / 0.8096 / 0 | 0 / 0 / 0 / 0 |
| OLMoE / bypass unset | 709.591 / 0.0410 / 0 | 1,018.167 / 0.0399 / 0 | 45.052 / 0.8193 / 0 | 0 / 0 / 0 / 0 |
| OLMoE / bypass `1`, cutoff `0` | 708.185 / 0.0429 / 0 | 1,018.429 / 0.0372 / 0 | 45.900 / 0.7515 / 0 | 0 / 0 / 0 / 0 |
| OLMoE / opt-in `0`, cutoff `0` | 416.668 / 0.0683 / 56 | — | — | 1 / 0 / 0 / 0 |

| Model / mode | Peak PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | PRIME + reserves (GiB) |
| --- | ---: | ---: | ---: | ---: |
| OLMoE / stock | 173,886 | 33,722,212 | 0 | 0.000 |
| OLMoE / bypass unset | 173,939 | 33,751,164 | 0 | 0.000 |
| OLMoE / bypass `1`, cutoff `0` | 173,888 | 33,751,448 | 0 | 0.000 |
| OLMoE / opt-in `0`, cutoff `0` | 590,747 | 33,333,872 | 0 | 0.334 |

All runs passed the memory guards. Greedy IDs were `380, 7717, 285`; the unset and explicit `1` runs produced byte-identical finite logits to stock at prefill and both decode steps. The loaded Vulkan model had zero repacked weights in both cases. With default bypass, `pp2048` was within 0.20% and `tg128` within 2.24% of stock.

Rust passed 27 tests (two ignored); Vulkan passed `3,013/3,013` `MUL_MAT` and `1,728/1,728` `MUL_MAT_ID`.

## G13-Models — inventory

The two original MoE GGUFs were absent before WP-13; no deletion or freed-space measurement was performed here. The download started with 619,763,118,080 free bytes (578 GiB). All eight pinned artifacts passed both the published size and SHA-256 checks.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| [google_gemma-4-31B-it-Q4_K_M.gguf](https://huggingface.co/bartowski/google_gemma-4-31B-it-GGUF/blob/619aca7589c72be65dd968de8602ad23d68b5c14/google_gemma-4-31B-it-Q4_K_M.gguf) | 19,598,489,952 | `2959c1b0a4f792493bb0092846ea06aec54547e47be979c282634d938d501b75` |
| [mistralai_Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf](https://huggingface.co/bartowski/mistralai_Mistral-Small-3.2-24B-Instruct-2506-GGUF/blob/b3592d09be469bedab6be51f577824b3b6b76ba1/mistralai_Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf) | 14,333,915,264 | `80f5bda68f156f12650ca03a0a2dbfae06a215ac41caa773b8631a479f82415e` |
| [Qwen_Qwen3-14B-Q4_K_M.gguf](https://huggingface.co/bartowski/Qwen_Qwen3-14B-GGUF/blob/bd080f768a6401c2d5a7fa53a2e50cd8218a9ce2/Qwen_Qwen3-14B-Q4_K_M.gguf) | 9,001,753,632 | `915913e22399475dbe6c968ac014d9f1fbe08975e489279aede9d5c7b2c98eb6` |
| [DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf](https://huggingface.co/unsloth/DeepSeek-R1-Distill-Qwen-14B-GGUF/blob/7b05b58b41f623e66fc74cd27b35475267b2f3e3/DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf) | 8,988,109,984 | `67a7933cf2ad596a393c8e13b30bc4da2d50b283e250b78554aed18817eca31c` |
| [google_gemma-4-E4B-it-Q4_K_M.gguf](https://huggingface.co/bartowski/google_gemma-4-E4B-it-GGUF/blob/029e94146666900b08caf49a3b47b413dfa8ec66/google_gemma-4-E4B-it-Q4_K_M.gguf) | 5,405,170,144 | `d35a3aa7a6d47de237fd488bb6f7f3efd62908d828f85a63da0ee93acdbefe9f` |
| [MiMo-V2.6-Distill-Qwen-9B-Q4_K_M.gguf](https://huggingface.co/bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF/blob/4371da10c84fb26da3592d4cf312d24aa82b7b65/MiMo-V2.6-Distill-Qwen-9B-Q4_K_M.gguf) | 5,841,049,120 | `4bca6f18c73f72270c7a20c2ea2bea581de8246e318714277120369d34048c81` |
| [Qwen3-8B-Q4_K_M.gguf](https://huggingface.co/Qwen/Qwen3-8B-GGUF/blob/7c41481f57cb95916b40956ab2f0b139b296d974/Qwen3-8B-Q4_K_M.gguf) | 5,027,783,488 | `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785` |
| [Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf](https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/blob/bf5b95e96dac0462e2a09145ec66cae9a3f12067/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf) | 4,920,739,232 | `7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c` |

## G13-Bench — dense crossover

AMD Ryzen AI 7 PRO 350 with Radeon 860M (RADV), using the same build at `-b 512 -ub 512`, one measured repetition, no warmup. Stock disables shared storage; hybrid uses `auto`, the default MoE bypass and the default 8,388,608-element weight cutoff. Cells show tok/s / estimated AMDGPU PPT J/token / `EXEC_CMD` count.

| Model / mode | `pp512` | `pp2048` | `tg128` | Configs / reloads / fallbacks / timeouts |
| --- | ---: | ---: | ---: | ---: |
| Gemma 4 E4B / stock | 359.431 / 0.0709 / 0 | 589.176 / 0.0474 / 0 | 12.748 / 2.1937 / 0 | 0 / 0 / 0 / 0 |
| Gemma 4 E4B / hybrid | 280.707 / 0.0895 / 65 | 554.547 / 0.0488 / 260 | 11.788 / 2.3733 / 0 | 1 / 0 / 0 / 0 |
| Llama 3.1 8B / stock | 218.703 / 0.1232 / 0 | 234.262 / 0.1196 / 0 | 8.551 / 3.2666 / 0 | 0 / 0 / 0 / 0 |
| Llama 3.1 8B / hybrid | 182.874 / 0.1386 / 142 | 243.561 / 0.1089 / 568 | 7.804 / 3.5795 / 0 | 1 / 0 / 0 / 0 |
| Qwen3 8B / stock | 204.124 / 0.1331 / 0 | 230.559 / 0.1214 / 0 | 8.426 / 3.3132 / 0 | 0 / 0 / 0 / 0 |
| Qwen3 8B / hybrid | 181.416 / 0.1441 / 160 | 237.246 / 0.1128 / 640 | 7.646 / 3.6538 / 0 | 1 / 0 / 0 / 0 |
| MiMo V2.6 Distill Qwen 9B / stock | 195.575 / 0.1383 / 0 | 218.830 / 0.1280 / 0 | 7.011 / 3.9610 / 0 | 0 / 0 / 0 / 0 |
| MiMo V2.6 Distill Qwen 9B / hybrid | 168.207 / 0.1599 / 130 | 223.264 / 0.1231 / 520 | 6.417 / 4.3550 / 0 | 1 / 0 / 0 / 0 |
| DeepSeek R1 Distill Qwen 14B / stock | 126.297 / 0.2171 / 0 | 128.049 / 0.2187 / 0 | 4.615 / 6.0487 / 0 | 0 / 0 / 0 / 0 |
| DeepSeek R1 Distill Qwen 14B / hybrid | 114.297 / 0.2271 / 214 | 133.141 / 0.1993 / 856 | 4.177 / 6.6884 / 0 | 1 / 0 / 0 / 0 |
| Qwen3 14B / stock | 126.702 / 0.2167 / 0 | 131.468 / 0.2131 / 0 | 4.637 / 6.0222 / 0 | 0 / 0 / 0 / 0 |
| Qwen3 14B / hybrid | 117.998 / 0.2153 / 178 | 139.047 / 0.1871 / 712 | 4.222 / 6.6171 / 0 | 1 / 0 / 0 / 0 |
| Mistral Small 3.2 24B / stock | 75.111 / 0.3685 / 0 | 75.996 / 0.3685 / 0 | 2.838 / 9.8403 / 0 | 0 / 0 / 0 / 0 |
| Mistral Small 3.2 24B / hybrid | 76.106 / 0.3488 / 138 | 86.857 / 0.2911 / 552 | 2.575 / 10.8498 / 0 | 1 / 0 / 0 / 0 |
| Gemma 4 31B / stock | 59.982 / 0.6177 / 0 | 59.544 / 0.6061 / 0 | 2.016 / 16.2483 / 0 | 0 / 0 / 0 / 0 |
| Gemma 4 31B / hybrid | 56.371 / 0.5203 / 173 | 58.821 / 0.4934 / 692 | 1.862 / 15.1923 / 0 | 1 / 0 / 0 / 0 |

| Model / mode | Peak PSS (KiB) | Min MemAvailable (KiB) | Peak swap growth (KiB) | PRIME + reserves (GiB) | Guard |
| --- | ---: | ---: | ---: | ---: | --- |
| Gemma 4 E4B / stock | 4,235,190 | 34,426,192 | 0 | 0.000 | Pass |
| Gemma 4 E4B / hybrid | 5,438,147 | 31,979,812 | 0 | 1.589 | Pass |
| Llama 3.1 8B / stock | 4,793,484 | 35,208,812 | 0 | 0.000 | Pass |
| Llama 3.1 8B / hybrid | 4,990,411 | 30,967,240 | 0 | 3.713 | Pass |
| Qwen3 8B / stock | 3,925,921 | 32,451,024 | 0 | 0.000 | Pass |
| Qwen3 8B / hybrid | 5,099,395 | 31,022,128 | 0 | 3.731 | Pass |
| MiMo V2.6 Distill Qwen 9B / stock | 4,003,421 | 34,375,972 | 14,968 | 0.000 | Pass |
| MiMo V2.6 Distill Qwen 9B / hybrid | 5,865,368 | 30,580,388 | 0 | 3.767 | Pass |
| DeepSeek R1 Distill Qwen 14B / stock | 8,712,507 | 32,012,260 | 4,868 | 0.000 | Pass |
| DeepSeek R1 Distill Qwen 14B / hybrid | 8,809,358 | 26,868,772 | 948 | 6.812 | Pass |
| Qwen3 14B / stock | 8,890,601 | 31,734,164 | 0 | 0.000 | Pass |
| Qwen3 14B / hybrid | 8,890,898 | 26,653,344 | 0 | 6.802 | Pass |
| Mistral Small 3.2 24B / stock | 13,409,178 | 27,384,176 | 61,932 | 0.000 | Pass |
| Mistral Small 3.2 24B / hybrid | 14,868,665 | 22,531,468 | 47,396 | 10.888 | Pass |
| Gemma 4 31B / stock | 19,277,915 | 19,704,612 | 917,596 | 0.000 | Pass |
| Gemma 4 31B / hybrid | 19,455,122 | 19,054,344 | 700,008 | 9.948 | Pass |

Gemma 4 31B stayed inside all guards. MiMo's first hybrid attempt was stopped at 1,403,396 KiB swap growth and 32,263,584 KiB minimum `MemAvailable`; the partial timings are excluded. The guarded retry completed with zero swap growth.

### Q4_K placement and dispatch

| Model | Q4_K count | Q4_K payload (bytes) | Placed | Native `pp512` projections | MoE detected | Q4_K shapes (`K×N`: count) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Gemma 4 E4B | 231 | 1,678,786,560 | 111 | 65 | No | 256×2560: 42, 2560×256: 42, 2560×512: 15, 2560×1024: 6, 2560×2048: 15, 2560×4096: 6, 2560×10240: 84, 10240×2560: 21 |
| Llama 3.1 8B | 193 | 3,655,139,328 | 144 | 142 | No | 4096×1024: 48, 4096×4096: 64, 4096×14336: 64, 4096×128256: 1, 14336×4096: 16 |
| Qwen3 8B | 217 | 3,704,979,456 | 162 | 160 | No | 4096×1024: 54, 4096×4096: 72, 4096×12288: 72, 4096×151936: 1, 12288×4096: 18 |
| MiMo V2.6 Distill Qwen 9B | 131 | 3,648,651,264 | 130 | 130 | No | 4096×4096: 17, 4096×8192: 30, 4096×12288: 54, 4096×248320: 1, 12288×4096: 29 |
| DeepSeek R1 Distill Qwen 14B | 289 | 6,843,432,960 | 216 | 214 | No | 5120×1024: 72, 5120×5120: 96, 5120×13824: 96, 5120×152064: 1, 13824×5120: 24 |
| Qwen3 14B | 241 | 6,807,674,880 | 180 | 178 | No | 5120×1024: 60, 5120×5120: 80, 5120×17408: 80, 5120×151936: 1, 17408×5120: 20 |
| Mistral Small 3.2 24B | 241 | 10,935,336,960 | 180 | 138 | No | 4096×5120: 40, 5120×1024: 60, 5120×4096: 40, 5120×32768: 80, 5120×131072: 1, 32768×5120: 20 |
| Gemma 4 31B | 205 | 10,980,458,496 | 175 | 173 | No | 5376×4096: 25, 5376×8192: 23, 5376×16384: 7, 5376×21504: 120, 21504×5376: 30 |

Placed counts are observed Q4_K repacks after load; dispatched counts are successful native-projection trace entries in the timed `pp512`. The small two-weight differences on Llama 8B, Qwen3 8B/14B, DeepSeek 14B, and Gemma 31B are the last block's gate and up projections, which lack a full-width prefill call.

- **Gemma 4 E4B: 65/111.** The 512-row audit found no admitted call for 2 Q projections, 8 FFN down projections, 18 FFN gate and 18 FFN up projections. This is the largest placement-to-dispatch gap in the suite.
- **Mistral Small 3.2 24B: 138/180.** All 40 non-square `4096×5120` attention output weights have a reshaped Flash Attention input, outside Phi-4's square reshape admission; the other two are the final FFN gate and up.

### WikiText-2 finite logits and greedy parity

| Model | Stock greedy IDs | Hybrid greedy IDs | Matched-input logit cosine (prefill / 2 decode steps) | All greedy IDs match |
| --- | --- | --- | --- | --- |
| Gemma 4 E4B | 691, 6984, 528 | 691, 6984, 528 | 0.999961418, 0.999983336, 0.999907136 | Yes |
| Llama 3.1 8B | 11224, 430, 568 | 11224, 430, 568 | 0.999933925, 0.999891915, 0.999928255 | Yes |
| Qwen3 8B | 553, 21315, 75923 | 553, 21315, 75923 | 0.999943750, 0.999938321, 0.999971589 | Yes |
| MiMo V2.6 Distill Qwen 9B | 15, 16, 506 | 15, 16, 506 | 0.999439379, 0.999846477, 0.999890800 | Yes |
| DeepSeek R1 Distill Qwen 14B | 1154, 5326, 553 | 1154, 5326, 553 | 0.999913020, 0.999938672, 0.999954930 | Yes |
| Qwen3 14B | 553, 21315, 75923 | 553, 21315, 75923 | 0.999762189, 0.999980357, 0.999954935 | Yes |
| Mistral Small 3.2 24B | 2409, 1486, 7125 | 2409, 1486, 7125 | 0.999976829, 0.999916355, 0.999478794 | Yes |
| Gemma 4 31B | 691, 6984, 528 | 691, 6984, 528 | 0.999571703, 0.998120281, 0.998732425 | Yes |

## Unified 15-model dense crossover

Percent changes are relative to stock Vulkan from the same build. The WP-11 Devstral row has the complete three-workload pair; the later WP-12 `pp2048`-only regression run measured +6.07% throughput and −30.41% PPT J/token.

| Model | Evidence | `pp2048` throughput Δ | `pp2048` PPT J/token Δ | `tg128` throughput Δ | Peak PRIME + reserves (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Gemma 4 E2B | WP-10/11 | -13.58% | +4.91% | -7.31% | 1.358 |
| Gemma 4 E4B | WP-13 | -5.88% | +2.95% | -7.53% | 1.589 |
| Llama 3.1 8B | WP-13 | +3.97% | -8.95% | -8.74% | 3.713 |
| Qwen3 8B | WP-13 | +2.90% | -7.08% | -9.26% | 3.731 |
| MiMo V2.6 Distill Qwen 9B | WP-13 | +2.03% | -3.83% | -8.47% | 3.767 |
| Gemma 4 12B | WP-11 | -0.34% | -24.77% | -6.82% | 4.417 |
| DeepSeek R1 Distill Qwen 14B | WP-13 | +3.98% | -8.87% | -9.50% | 6.812 |
| Phi-4 14B | WP-12 | +3.60% | -35.19% | -6.66% | 6.246 |
| Qwen3 14B | WP-13 | +5.76% | -12.20% | -8.96% | 6.802 |
| Devstral Small 2 24B | WP-11 | +8.48% | -32.92% | -6.96% | 10.888 |
| Mistral Small 3.2 24B | WP-13 | +14.29% | -21.00% | -9.28% | 10.888 |
| Qwen3.8-27B | WP-10/11 | +0.03% | -0.25% | -2.00% | 3.095 |
| Muse-Glimmer 30B | WP-10/11 | +14.95% | -20.30% | -5.82% | 12.573 |
| Gemma 4 31B | WP-13 | -1.21% | -18.59% | -7.65% | 9.948 |
| Qwen2.5-32B-Instruct | WP-10/11 | +11.63% | -16.54% | -7.80% | 15.540 |

The tested GGUFs for these two Qwen models were `Qwen3.8-27B-UD-Q4_K_M.gguf` and `Qwen2.5-32B-Instruct-Q4_K_M.gguf`.

Each pair below is stock / hybrid, using the same runs as the percentage matrix.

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

## G13-Closeout

All eight new dense models completed the guarded pair with finite logits and exact greedy agreement. No model triggered MoE bypass, no native context reloaded, and there were no fallbacks or NPU timeouts. The largest WP-13 hybrid PRIME footprint was 10.888 GiB; the 31B Gemma used 9.948 GiB. All six banked WP-08 checksums matched before and after. Both repositories passed `git diff --check`; the new patch passed forward and reverse checks. The read-only NPU power query returned `4` (`TURBO`) at both ends. The driver profile was left as found: tuned `throughput-performance`, aggregate ACPI `custom` with one `performance` and one `balanced` platform-profile provider.
