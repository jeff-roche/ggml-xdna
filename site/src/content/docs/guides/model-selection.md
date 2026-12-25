---
title: Model selection
description: Choose a GGUF and understand the dense-versus-MoE crossover.
---

The loader counts eligible dense weights and selects one NPU catalog for the model:

| GGUF format | Default behavior |
| --- | --- |
| Standard `Q4_K_M` | `q4v3-4x8-v4-m512` (compact `4.500 bpw` `Q4_XDNA2` v3) for eligible `Q4_K` tensors, keeping `tg128` within `-0.79%`–`-2.66%` of stock Vulkan. |
| Standard `Q4_0` | `q4-4x8-v4-m512` for eligible `Q4_0` tensors. |
| Dominant `Q8_0`, such as Qwen3-14B | `bfp16-4x8-v4-m512` for eligible `Q8_0` tensors (**+100.5% `pp2048`** in WP-21). |
| `Q6_K` or `Q5_K` | Vulkan for those tensors. In [WP-16](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp16.md#g16c--shared-slab-vulkan-decode), BFP16 expansion increased decode bandwidth demand: Q6_K lost **26.74%** at `tg128`, and Q5_K increased M=1 latency by **35.92%** and **56.67%** on the tested shapes. |
| `Q2_K` | Vulkan by default. The compact affine path reached **3.475 TOPS** in [WP-17](https://github.com/jeff-roche/ggml-xdna/blob/main/test-results/report-wp17.md#g17b--standalone-array), and many eligible weights in the tested Q2_K files were `Q3_K`, which remained on Vulkan. Neither model improved `pp2048` throughput or energy. |
| Mixed Unsloth `UD-*` | Vulkan for other quants, with eligible `Q4_K` layers dispatched to `q4v3-4x8-v4-m512` when `Q4_K` dominates. Inspect the tensor mix and benchmark with [`xdna-ctl bench --compare`](../benchmarking/) rather than extrapolating from `Q4_K_M`. |

Dense models with at least **1.0B** eligible weight elements auto-route to the NPU when a `v4-m512` catalog and GPU packing are active (`2.5B` when falling back to legacy M256 catalogs or `GGML_XDNA_GPU_PACK=0`). Smaller models bypass to Vulkan unless `GGML_XDNA_FORCE=1` or `GGML_XDNA_MIN_MODEL_ELEMS` is set.

Build the optional catalogs with `just build-kernels --weight-mode q2` or `just build-kernels --unified-weights`. Set `GGML_XDNA_Q2=1` to try the installed Q2 catalog, or point `GGML_XDNA_KERNEL_DIR` at `unified-4x8` and set `GGML_XDNA_BFP16_QUANTS=q8_0,q6_k,q5_k,q4_1` to experiment with mixed formats. See [configuration](../../reference/configuration/).

Choose based on prompt length as well as model size. The [dense crossover matrix](../../benchmarks/dense-matrix/) shows both the v0.9.0 WP-20/21 retests (up to +105% `pp512` and +100% `pp2048` with <3% `tg128` delta) and the earlier 15-model v0.8.0 baseline.

MoE models bypass native placement and dispatch by default (`GGML_XDNA_BYPASS_MOE=1`). In WP-13, OLMoE matched stock logits with **0.000 GiB** PRIME plus reserves. Set `GGML_XDNA_BYPASS_MOE=0` to experiment with dense attention offload on MoE models. Routed expert operations remain on Vulkan.
