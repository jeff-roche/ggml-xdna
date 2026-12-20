# Verification Plan

## Baseline checks

| Check | Acceptance |
| --- | --- |
| P3.3 — `tg128` decode parity | Compare stock Vulkan, tiled Vulkan and selective hybrid placement with the same model and batch settings. Record the accepted v0.1 result of `−2.450%` vs. tiled Vulkan. |
| P5.3 — model logits | Compare logits after 512 and 1,024 prompt tokens and the first decode call on the Gemma WikiText-2 fixture. Require finite values and cosine `>= 0.999` vs. Vulkan. For a cache-flush-only change, require bit-identical logits against the pinned hybrid baseline. |
| G5 — WikiText-2 perplexity | Compare the same 20 chunks with same-build stock Vulkan. Require relative degradation `(hybrid_ppl - stock_ppl) / stock_ppl <= 0.01` (at most `+1.0%`); lower PPL always passes. |
| P5.4 — backend handoff | Time the return of the final successful NPU timeline wait to the first dependent Vulkan submission. Require `< 5 ms`; v0.1 measured `0.351 ms`. Report prompt logits and decode completion timings separately. |
| P6.2 — `.q4x` cache | Use `GGML_XDNA_CACHE_WEIGHTS=0` for baseline runs. When testing the experimental opt-in cache, compare logits and cold-load I/O against cache-off. The original 50% cold-load speed target is retired. |

## WP-05 throughput

Record the standalone G5A and G5B intervals, effective operations per second, FP32-reference cosine, nonfinite outputs, hardware context loads and `EXEC_CMD` counts. WP-05e opens G5C with the verified WP-05d BFP16 4×8 artifact; its missed standalone latency and throughput targets are tracked separately. At G5C, compare `pp512`, `pp2048`, `pp8192` and `tg128` throughput and PPT J/token against stock Vulkan and the tagged hybrid baseline. Keep the WP-04 `pp8192` energy result open until a repeatable measurement demonstrates improvement.
