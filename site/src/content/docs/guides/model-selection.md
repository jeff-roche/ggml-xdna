---
title: Model selection
description: Choose a GGUF and understand the dense-versus-MoE crossover.
---

The loader counts eligible dense weights and selects one NPU catalog for the model:

| GGUF format | Default behavior |
| --- | --- |
| Standard `Q4_K_M` or `Q4_0` | `wp08-m256-runtime` for eligible `Q4_K` and `Q4_0` tensors. |
| Dominant `Q8_0`, such as Qwen3-14B | `bfp16-4x8` for eligible `Q8_0` tensors. |
| `Q6_K` or `Q5_K` | Vulkan for those tensors. In [WP-16](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp16.md#g16c--shared-slab-vulkan-decode), BFP16 expansion increased decode bandwidth demand: Q6_K lost **26.74%** at `tg128`, and Q5_K increased M=1 latency by **35.92%** and **56.67%** on the tested shapes. |
| `Q2_K` | Vulkan by default. The compact affine path reached **3.475 TOPS** in [WP-17](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp17.md#g17b--standalone-array), and many eligible weights in the tested Q2_K files were `Q3_K`, which remained on Vulkan. Neither model improved `pp2048` throughput or energy. |
| Mixed Unsloth `UD-*` | Vulkan for other quants, with eligible `Q4_K`/`Q4_0` layers dispatched to WP-08 when Q4 dominates. Inspect the tensor mix rather than extrapolating from `Q4_K_M`. |

Build the optional catalogs with `just build-kernels --weight-mode q2` or `just build-kernels --unified-weights`. Set `GGML_XDNA_Q2=1` to try the installed Q2 catalog, or point `GGML_XDNA_KERNEL_DIR` at `unified-4x8` and set `GGML_XDNA_BFP16_QUANTS=q8_0,q6_k,q5_k,q4_1` to experiment with mixed formats. See [configuration](../../reference/configuration/).

Choose based on prompt length as well as model size. The [dense crossover matrix](../../benchmarks/dense-matrix/) shows long-prompt throughput and energy gains for several models, alongside decode penalties and smaller-model regressions. The 12B Gemma result improved long-prompt energy while its throughput was slightly below stock. Pick stock Vulkan when short-prefill or steady decode matters more than long-context prompt processing.

MoE models bypass native placement and dispatch by default (`GGML_XDNA_BYPASS_MOE=1`). In WP-13, OLMoE matched stock logits with **0.000 GiB** PRIME plus reserves. Set `GGML_XDNA_BYPASS_MOE=0` to experiment with dense attention offload on MoE models. Routed expert operations remain on Vulkan.
