#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
repo=$PWD
# shellcheck source=scripts/release/hardware-checks.sh
source scripts/release/hardware-checks.sh

model=${GEMMA_MODEL:-"$HOME/.cache/ggml-xdna/models/gemma-4-E2B-it-Q4_K_M.gguf"}
corpus=${WIKITEXT2_FILE:-"$HOME/.cache/ggml-xdna/wp06-evidence/dependencies/wiki.test.raw"}
[[ -f $corpus && -f $model ]] || { echo 'Set GEMMA_MODEL and WIKITEXT2_FILE to the validated local fixtures.' >&2; exit 2; }
build=$(realpath -m "${LLAMA_BUILD_DIR:-build/pre-release-llama}")
bin="$build/bin"
logs=$(mktemp -d "${TMPDIR:-/tmp}/ggml-xdna-pre-release.XXXXXX")
trap 'echo "Logs: $logs"' EXIT

bash scripts/check-patches.sh
just test-rust > "$logs/rust.log" 2>&1 &
rust=$!
cargo fmt --all --check > "$logs/fmt.log" 2>&1 &
fmt=$!
cargo clippy --workspace --all-targets --locked -- -D warnings > "$logs/clippy.log" 2>&1 &
clippy=$!
failed=0
for job in "$rust" "$fmt" "$clippy"; do wait "$job" || failed=1; done
(( failed == 0 )) || { cat "$logs/"{rust,fmt,clippy}.log >&2; exit 1; }
grep -F 'test result:' "$logs/rust.log"
echo "Formatting and workspace clippy passed."

LLAMA_BUILD_DIR="$build" bash scripts/build-release.sh > "$logs/build.log" 2>&1
install -m 755 target/release/libggml_xdna.so "$bin/libggml-xdna.so"
install -m 755 target/release/xdna-ctl "$bin/xdna-ctl"
for catalog in q4v3-4x8-v4-m512 q4-4x8-v4-m512 bfp16-4x8-v4-m512 q4v3-dual4x4-v4-m512 q4-dual4x4-v4-m512 bfp16-dual4x4-v4-m512 mxfp4-dual4x4-v4-m512; do
    dest="$build/share/ggml-xdna/kernels/$catalog"
    bash scripts/fetch-kernels.sh "$dest" "$catalog"
    (cd "$dest" && sha256sum --check "$repo/assets/kernels/$catalog/SHA256SUMS")
done

env -u GGML_XDNA_KERNEL_DIR "$bin/xdna-ctl" status | tee "$logs/status-before.log"
grep -qx 'Power mode: TURBO (4)' "$logs/status-before.log"
grep -qx 'Auto-PDI readiness: ready for Q4_K, Q4_0, Q8_0, and MXFP4' "$logs/status-before.log"
for spec in 'MUL_MAT 3013' 'MUL_MAT_ID 1728'; do
    read -r op expected <<< "$spec"
    GGML_XDNA_DISABLE_SHARED=1 "$bin/test-backend-ops" -b Vulkan0 -o "$op" > "$logs/$op.log" 2>&1
    grep -aF "$expected/$expected tests passed" "$logs/$op.log"
done

compile_dispatch_trace "$logs/trace.so"
native=(env -i PATH="$PATH" HOME="$HOME" GGML_XDNA_TRACE=1 LD_PRELOAD="$logs/trace.so")
guard_release_run "$logs/ppl" "${native[@]}" "$bin/llama-perplexity" -dev Vulkan0 -ngl 999 -lm mmap \
    -m "$model" -f "$corpus" -t 8 -c 512 -b 512 -ub 512 --chunks 20 --no-warmup
grep -aoF '[20]185.8600,' "$logs/ppl/stdout.log"
check_native_dispatch "$logs/ppl/stderr.log" q4v3-dual4x4-v4-m512

# llama-bench runs a warmup before the two measured prompt repetitions.
guard_release_run "$logs/handoff" "${native[@]}" "$bin/llama-bench" -dev Vulkan0 -ngl 999 -lm mmap \
    -m "$model" -t 8 -b 512 -ub 512 -p 1024 -n 0 -r 2
check_native_dispatch "$logs/handoff/stderr.log" q4v3-dual4x4-v4-m512
awk -F 'xdna-ioctl: handoff_ns=' 'NF == 2 { ns=$2 }
    END { if (!ns || ns >= 5000000) exit 1; printf "Final warm NPU-to-Vulkan handoff: %.6f ms\n", ns/1000000 }' \
    "$logs/handoff/stderr.log"

git diff --check
git -C third_party/llama.cpp diff --check
env -u GGML_XDNA_KERNEL_DIR "$bin/xdna-ctl" status | tee "$logs/status-after.log"
grep -qx 'Power mode: TURBO (4)' "$logs/status-after.log"
echo "Pre-release checks passed."
