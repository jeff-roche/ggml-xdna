---
title: Model selection
description: Choose a GGUF and understand the dense-versus-MoE crossover.
---

Start with standard `Q4_K_M` GGUFs. Native placement applies to eligible `Q4_K` and `Q4_0` tensors; a mixed quantization file can contain tensors that remain in their original format on Vulkan. `UD-Q4_K_XL`, `UD-Q4_K_M` and `IQ4_*` can have substantially different tensor inventories, so standard `Q4_K_M` makes direct comparison easier.

Choose based on prompt length as well as model size. The [dense crossover matrix](../../benchmarks/dense-matrix/) shows long-prompt throughput and energy gains for several models, alongside decode penalties and smaller-model regressions. The 12B Gemma result improved long-prompt energy while its throughput was slightly below stock. Pick stock Vulkan when short-prefill or steady decode matters more than long-context prompt processing.

MoE models bypass native placement and dispatch by default (`GGML_XDNA_BYPASS_MOE=1`). In WP-13, OLMoE matched stock logits with **0.000 GiB** PRIME plus reserves. Set `GGML_XDNA_BYPASS_MOE=0` to experiment with dense attention offload on MoE models. Routed expert operations remain on Vulkan.
