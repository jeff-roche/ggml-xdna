---
title: Model selection
description: Choose a GGUF and understand dense, MXFP4, and MoE routing.
---

The loader counts eligible 2D dense weights and selects one NPU catalog for the model (auto-preferring `Dual-4×4` `*-dual4x4-v4-m512` catalogs when installed, falling back to bundled `4×8` `*-4x8-v4-m512` catalogs):

| GGUF format | Default behavior |
| --- | --- |
| Standard `Q4_K_M` | `q4v3-dual4x4-v4-m512` or `q4v3-4x8-v4-m512` (compact `4.500 bpw` `Q4_XDNA2` v3) for eligible `Q4_K` tensors, keeping `tg128` within `-0.79%`–`-2.66%` of stock Vulkan. |
| Standard `Q4_0` | `q4-dual4x4-v4-m512` or `q4-4x8-v4-m512` for eligible `Q4_0` tensors. |
| Dominant `Q8_0` | `bfp16-dual4x4-v4-m512` or `bfp16-4x8-v4-m512` for eligible `Q8_0` tensors (**+100.5% `pp2048`** on Qwen3-14B; coalesced 1-Wave32 `BFP16_XDNA2` decode matches or beats stock `Q8_0` per kernel). |
| Native `MXFP4` *(WP-23)* | `mxfp4-dual4x4-v4-m512` (`4.250 bpw`, `0%` overhead, **+84.9% `pp2048` / -50.8% `J/tok`** on Devstral 24B MXFP4), bundled in v0.9.0. |
| `Q6_K` or `Q5_K` | Vulkan for those tensors. In [WP-16](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp16.md#g16c--shared-slab-vulkan-decode), BFP16 expansion increased decode bandwidth demand: Q6_K lost **26.74%** at `tg128`, and Q5_K increased M=1 latency by **35.92%** and **56.67%** on the tested shapes. |
| `Q2_K` | Vulkan by default. The compact affine path reached **3.475 TOPS** in [WP-17](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp17.md#g17b--standalone-array), and many eligible weights in the tested Q2_K files were `Q3_K`, which remained on Vulkan. |
| Mixed Unsloth `UD-*` | Vulkan for other quants, with eligible `Q4_K` / `Q8_0` / `MXFP4` layers dispatched to the dominant catalog. Inspect the tensor mix and benchmark with [`xdna-ctl bench --compare`](../benchmarking/) rather than extrapolating from `Q4_K_M`. |

Dense models with at least **1.0B** eligible weight elements auto-route to the NPU when a `v4-m512` catalog and GPU packing are active (`2.5B` when falling back to legacy M256 catalogs or `GGML_XDNA_GPU_PACK=0`). Smaller models bypass to Vulkan unless `GGML_XDNA_FORCE=1` or `GGML_XDNA_MIN_MODEL_ELEMS` is set.

## MoE subspace routing (WP-24 & WP-25)

MoE models default to `GGML_XDNA_BYPASS_MOE=auto`:

- **Routed experts stay unpinned on Vulkan:** `*_exps*` (`MUL_MAT_ID`), routers (`*ffn_gate_inp*`), indexers (`*indexer*`), embeddings (`*token_embd*`, `*ple_*`), KV cache, SSM/DeltaNet recurrent states, and the `ggml_gallocr` compute arena never consume `AMDXDNA_BO_SHARE` PRIME budget.
- **Large hybrid-linear & looped MoEs auto-admit (`>= 1.2B` eligible 2D dense elements):** Models such as `Qwen4-35B-A3B` (`1.43 GiB` PRIME, `-27.5%` `EXEC_CMD` calls via Mode 2 spatial sibling co-dispatch), `Mistral 5 Nano 95B-A7B` (`3.90 GiB` PRIME, `0 MiB` swap growth at 64K context), and looped `Inkling-2-Mini` (`0.65 GiB` PRIME across 48 looped layers with `Dual-4×4` `n_align = 256`) automatically offload their 2D dense attention/SSM/shared-expert projections.
- **Small pure-routed MoEs auto-bypass:** Models below `1.2B` eligible 2D dense elements (such as `OLMoE-1B-7B`) stay 100% on Vulkan with **0.000 GiB** PRIME and byte-identical logits.
- **Calibrated MoE token threshold (`M >= 128`):** By default, MoE graphs route batches with `M >= 128` tokens to XDNA 2 (`+10.81%` tok/s, `-9.88%` `J/tok` at `M = 128` on `Qwen4`) while keeping `M = 64` speculative verification batches on Vulkan. Set `GGML_XDNA_MIN_TOKENS=64` to opt in to `M = 64` NPU dispatch, or `GGML_XDNA_BYPASS_MOE=1` / `0` to force bypass or admission.

Build optional `MXFP4` and `Dual-4×4` catalogs with `bash scripts/build-v4-catalogs.sh <dir> [catalog...]`, or experimental catalogs with `just build-kernels --weight-mode q2` / `--unified-weights`. See [configuration](../../reference/configuration/) and [MoE & MXFP4 benchmarks](../../benchmarks/moe-and-mxfp4/).
