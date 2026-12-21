#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

bin=build/llama.cpp/bin
model="${GEMMA_MODEL:-"$HOME/.cache/ggml-xdna/models/gemma-4-E2B-it-Q4_K_M.gguf"}"
corpus=${WIKITEXT2_FILE:?Set WIKITEXT2_FILE to the WikiText-2 wiki.test.raw file}
[[ -f $corpus && -f $model ]]
catalog=xdna2-m256-4x8-bfp16
sums="$PWD/assets/kernels/$catalog/SHA256SUMS"
default_source="$HOME/.cache/ggml-xdna/kernels/$catalog"
if [[ ! -d $default_source ]]; then
    default_source="$HOME/.cache/ggml-xdna/kernels/wp08-m256-runtime"
fi
kernel_source=${XDNA_KERNEL_SOURCE:-"$default_source"}
test_rust=
logs=$(mktemp -d)
trap 'if [[ -n $test_rust ]]; then wait "$test_rust" || true; fi; echo "Logs: $logs"' EXIT
just test-rust > "$logs/rust.log" 2>&1 &
test_rust=$!

for spec in 'MUL_MAT 3013' 'MUL_MAT_ID 1728'; do
    read -r op expected <<< "$spec"
    GGML_XDNA_DISABLE_SHARED=1 "$bin/test-backend-ops" -b Vulkan0 -o "$op" > "$logs/$op.log" 2>&1
    grep -a "$expected/$expected tests passed" "$logs/$op.log"
done
since="@$(date +%s)"
if ! GGML_XDNA_KERNEL_DIR=auto GGML_XDNA_MAX_BO_GB=18 GGML_XDNA_TRACE=1 \
    timeout -k 5s 300s "$bin/llama-perplexity" -dev Vulkan0 -ngl 999 -lm mmap \
        -m "$model" -f "$corpus" -c 512 -b 512 -ub 512 --chunks 20 --no-warmup \
        > "$logs/ppl.log" 2>&1 ||
    grep -aiE 'wait_error=|timeout|watchdog triggered|\[ggml-xdna\].*(using Vulkan|fallback)' "$logs/ppl.log"; then
    journalctl -k --since "$since" --no-pager > "$logs/kernel.log" 2>&1 || true
    exit 1
fi
grep -aF '[20]185.8600,' "$logs/ppl.log"
grep -aqF '[ggml-xdna] NPU prefill' "$logs/ppl.log"
(cd "$kernel_source" && sha256sum --check "$sums")
git diff --check
git -C third_party/llama.cpp diff --check
wait "$test_rust"
test_rust=
grep -F 'test result:' "$logs/rust.log"
