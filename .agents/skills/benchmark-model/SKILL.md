---
name: benchmark-model
description: Benchmark a local GGUF on ggml-xdna, compare same-build stock Vulkan and XDNA hybrid throughput and energy, and report a crossover-matrix result.
---

# Benchmark a new model

Run commands from the repository root. Read `AGENTS.md`, `docs/SPEC.md`, and the methodology in `docs/benchmarks/README.md`.

## Identify the artifact and build

1. Resolve the GGUF to an absolute path using `xdna-ctl model list` or the user-supplied path. For a split GGUF, pass the first shard and inventory every shard. Record the full model family/version and variant, quantization, exact filenames, sizes, and SHA-256. If downloading, pin the source revision, check disk space, and verify the published size and digest. Prefer standard `Q4_K_M` for comparison with the dense matrix. Keep models and raw evidence outside Git.
2. Use the same patched llama.cpp build, plugin, and Vulkan device for both modes. Run `just build-llama` and `just install-plugin` unless all the binaries are verified for the revisions being benchmarked. `just install-plugin` also builds `target/release/interop-bench` and `target/release/xdna-ctl`. The telemetry runner uses `build/llama.cpp/bin/llama-bench` and selects `Vulkan0`; verify that device is the intended RADV iGPU before running.
3. Record both repository revisions, dirty build state if applicable, GPU/driver/kernel, and the kernel catalog used. Check `xdna-ctl status` before and after for a read-only NPU power query. Do not invoke `set-power-mode`, issue `DRM_IOCTL_AMDXDNA_SET_STATE`, or change host power profiles. Use the verified `xdna2-m256-4x8-bfp16` catalog (`wp08-m256-runtime` is its developer-cache fallback); verify the selected files against `assets/kernels/xdna2-m256-4x8-bfp16/SHA256SUMS`. Keep Q4_XDNA2 v2, ACT_ABI_V3, and queue/shim task-group depth 1.

## Run the guarded pair

Run one arm at a time on an idle host, with other model processes out of the way. Check physical headroom for weights, KV, and runtime allocations before loading. The 18 GiB mapping limit does not bound total RAM use. The guard requires a readable kernel journal; if unavailable, obtain read-only log access before starting. It saves stdout, stderr, kernel logs, and memory samples, and stops on a device timeout, wall timeout, less than 5 GiB `MemAvailable`, or more than 1 GiB swap growth. Keep `GGML_XDNA_MAX_BO_GB=18` (including runtime reserves) for every arm.

Set `model` to the resolved GGUF path before running this Bash block:

```bash
set -euo pipefail
: "${model:?Set model to the absolute path of the GGUF}"
test -f "$model"
cache="$HOME/.cache/ggml-xdna/benchmarks"
mkdir -p "$cache"
evidence=$(mktemp -d "$cache/model.XXXXXX")
echo "Evidence: $evidence"

ctl=target/release/xdna-ctl
GGML_XDNA_KERNEL_DIR=auto "$ctl" status | tee "$evidence/status-before.log"
catalog=$(sed -n 's/^Kernel catalog: //p' "$evidence/status-before.log")
test -d "$catalog"
sums="$PWD/assets/kernels/xdna2-m256-4x8-bfp16/SHA256SUMS"
(cd "$catalog" && sha256sum --check "$sums") | tee "$evidence/catalog-check.log"

guard=(python3 .agents/skills/benchmark-model/scripts/guard.py --timeout 600)
sweep=(target/release/interop-bench --telemetry "$model" --large)

(
    unset GGML_XDNA_KERNEL_DIR GGML_XDNA_TRACE GGML_XDNA_PROFILE_PREFILL
    unset GGML_XDNA_DISABLE_SHARED GGML_XDNA_BYPASS_MOE GGML_XDNA_STRICT_ALLOWLIST
    unset GGML_XDNA_MIN_WEIGHT_ELEMS GGML_XDNA_MIN_TOKENS GGML_XDNA_WATCHDOG
    export GGML_XDNA_MAX_BO_GB=18 GGML_XDNA_CACHE_WEIGHTS=0 GGML_XDNA_BENCH_UBATCH=512

    "${guard[@]}" "$evidence/stock" -- env \
        GGML_XDNA_DISABLE_SHARED=1 GGML_XDNA_REPACK=0 "${sweep[@]}"
    "${guard[@]}" "$evidence/hybrid" -- env \
        GGML_XDNA_KERNEL_DIR=auto GGML_XDNA_REPACK=1 GGML_XDNA_TRACE=1 "${sweep[@]}"
)
GGML_XDNA_KERNEL_DIR=auto "$ctl" status | tee "$evidence/status-after.log"
```

`--large` selects exactly `pp512`, `pp2048`, and `tg128`; the explicit microbatch override gives `-b 512 -ub 512`. Both arms use one measured repetition, no warmup, and the same GPU offload and mmap settings. Inspect other inherited overrides (e.g. `GGML_VK_*` or `LD_PRELOAD`) before running and disclose any instrumentation. If the guard stops an arm, keep the logs, exclude its partial timings, and resolve the cause before another run. After a device timeout, stop the entire benchmark and report the kernel evidence; do not retry automatically.

## Validate and report

- Read throughput from `stdout.log` (`avg_ts` in the JSONL rows) and per-workload AMDGPU hwmon PPT estimates from `stderr.log`. If the intended GPU sensor or samples are unavailable, mark energy `N/A`. Treat close results from a single pair as inconclusive and repeat both arms under the same conditions if needed.
- Read the actual `kernel catalog:` path in the hybrid log and verify its checksums if it differs from the preflight path. Use the `llama-bench: benchmark N/3: starting` markers to group `[ggml-xdna] NPU prefill` dispatches by workload. Stock and `tg128` should submit no NPU work. A catalog load is not dispatch. MoE should bypass by default; report it as bypassed and keep it out of the dense matrix. Zero submissions on a dense model warrant checking quantization, Vulkan placement, and shape eligibility before interpreting the result as hybrid acceleration.
- Record dispatches by workload, configuration/reload counts if traced, fallbacks, timeouts, memory extrema, and peak PRIME plus reserves. `PRIME window: used of cap bytes mapped` reports the import window only; with the total budget set to 18 GiB, add `18 GiB - cap` to `used` for peak usage including reserves. Mark missing evidence as unavailable; do not infer zero from missing traces. A watchdog or runtime fallback is grounds to exclude that run from the native crossover.
- Compare finite logits and greedy token IDs on the same fixed 512-token WikiText-2 input and two decode steps. Use a guarded probe against the same llama.cpp library (`llama_get_logits_ith` for full-vocabulary FP32 logits); use identical token histories when comparing logits. Report mismatches and leave parity unverified if only throughput or generated text was checked.
- Compute `100 × (hybrid / stock − 1)` for throughput and PPT J/token. Positive throughput and negative energy deltas favor hybrid.

## Create or update the model report

1. Write `docs/benchmarks/<model-slug>.md` with Astro frontmatter (`title: <full model name>`). Use one file per model, independent of quantization, and use lowercase letters, digits, hyphens, and version dots in the slug. Add new reports to `docs/benchmarks/README.md`. The site builds the same Markdown as `/benchmarks/models/<model-slug>/`.
2. Record exact model artifacts and provenance, host and driver, power mode, build revisions, catalog, command and settings, workload results, dispatch and memory telemetry, numerical validation, failures or retries, and the raw evidence path. Follow an existing model report's workload and memory table formats, keeping the stock and hybrid inputs together. If a run is incomplete, record which checks or measurements are missing and why.
3. Keep the banked `Crossover baseline` section intact when appending a retest, new quantization, or different host. Only add or replace a dense matrix row when a complete, comparable pair is being promoted. Update both tables in `site/src/content/docs/benchmarks/dense-matrix.md`, with the model linked as `[Model name](../models/<model-slug>/)` in the percentage table. Keep MoE bypass and non-comparable results in the model report. The work-package reports are historical.
4. Run `npm --prefix site run build` to verify the report renders and any matrix link and summary values agree. In the final summary, link to the changed model report and give the main throughput/energy tradeoff, parity outcome, and evidence location.
