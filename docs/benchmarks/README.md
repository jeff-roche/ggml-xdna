# Model benchmarks

These reports are the detailed records behind the [dense crossover matrix](https://jeff-roche.github.io/ggml-xdna/benchmarks/dense-matrix/) and the [MoE & MXFP4 benchmarks](https://jeff-roche.github.io/ggml-xdna/benchmarks/moe-and-mxfp4/). Each report identifies the tested GGUF, measurement build, throughput and energy, NPU dispatch, memory, and numerical validation. The work-package reports are historical sources.

## Dense models

- [Gemma 4 E2B IT](gemma-4-e2b-it.md)
- [Gemma 4 E4B IT](gemma-4-e4b-it.md)
- [Llama 3.1 8B Instruct](llama-3.1-8b-instruct.md)
- [Qwen3-8B](qwen3-8b.md)
- [MiMo-V2.6-Distill-Qwen-9B](mimo-v2.6-distill-qwen-9b.md)
- [Gemma 4 12B IT](gemma-4-12b-it.md)
- [DeepSeek-R1-Distill-Qwen-14B](deepseek-r1-distill-qwen-14b.md)
- [Phi-4 14B](phi-4-14b.md)
- [Qwen3-14B](qwen3-14b.md)
- [Devstral Small 2 24B Instruct (2512)](devstral-small-2-24b-instruct-2512.md)
- [Mistral Small 3.2 24B Instruct (2506)](mistral-small-3.2-24b-instruct-2506.md)
- [Qwen3.8-27B](qwen3.8-27b.md)
- [Muse-Glimmer-1.5-30B](muse-glimmer-1.5-30b.md)
- [Gemma 4 31B IT](gemma-4-31b-it.md)
- [Qwen2.5-32B-Instruct](qwen2.5-32b-instruct.md)

## MoE models (WP-24 & WP-25)

- [Qwen4-35B-A3B (`UD-Q4_K_XL`)](qwen4-35b-a3b.md)
- [Mistral 5 Nano 95B-A7B (`NemoChonk-Nano-95B-A7B-Preview`)](mistral-5-nano-95b-a7b.md)
- [Inkling-2-Mini (26.4B Physical / 48 Looped Layers)](inkling-2-mini.md)

## Crossover methodology

The banked 15-model baseline pairs use AMD Ryzen AI 7 PRO 350 with Radeon 860M (RADV), `Vulkan0`, eight threads, mmap, F16 KV cache, and `-b 512 -ub 512`. Each pair compares the same build with one measured repetition per workload and no warmup. Stock disables shared placement, repacking, and native dispatch. The original WP-10–13 baseline used the 4×8 M256 BFP16 runtime (`wp08-m256-runtime`); the v0.9.0 retest sections use the `v4-m512` catalogs (`q4v3-4x8-v4-m512`, `bfp16-4x8-v4-m512`, `mxfp4-4x8-v4-m512`, and Dual-`4×4` `*-dual4x4-v4-m512`) with GPU activation packing, unpinned compute staging + deferred GPU watchdog, and queue-depth-2 / Mode 2 spatial sibling co-dispatch. `pp512` and `pp2048` measure prompt processing; `tg128` measures generation on Vulkan, including in hybrid mode.

PPT J/token is estimated from AMDGPU hwmon samples over the timed workload. Percent changes are relative to stock; positive throughput and negative energy changes favor hybrid. Banked deltas retain their published precision and may differ slightly from calculations using the rounded absolute values.

The memory guard requires at least 5 GiB `MemAvailable`, at most 1 GiB swap growth, and at most 18 GiB mapped PRIME including runtime reserves. Report device timeouts, fallbacks, and numerical mismatches with the affected run. Raw log paths refer to the original benchmark host's local cache.

For quick local A/B comparisons on your own hardware, run `xdna-ctl bench <model> --compare --energy --trace --markdown` (see the [benchmarking guide](https://jeff-roche.github.io/ggml-xdna/guides/benchmarking/)). Use the [`benchmark-model` agent skill](../../.agents/skills/benchmark-model/SKILL.md) to add another model or record a guarded retest in this directory. Keep separate sections for different GGUFs, builds, or hardware in the same model file.
