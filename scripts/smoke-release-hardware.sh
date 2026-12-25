#!/usr/bin/env bash
set -euo pipefail
archive=$(realpath -e "${1:?Usage: bash scripts/smoke-release-hardware.sh ARCHIVE EXTRACT_DIR PREFIX}")
source_dir=$(realpath -ms "${2:?Missing extraction directory}")
prefix=$(realpath -ms "${3:?Missing install prefix}")
cd "$(dirname "$0")/.."
repo=$PWD
# shellcheck source=scripts/release/hardware-checks.sh
source scripts/release/hardware-checks.sh

models="$HOME/.cache/ggml-xdna/models"
q4=${GEMMA_MODEL:-"$models/gemma-4-E2B-it-Q4_K_M.gguf"}
q8=${QWEN_MODEL:-"$models/Qwen_Qwen3-14B-Q8_0.gguf"}
[[ -f $q4 && -f $q8 ]] || { echo 'Set GEMMA_MODEL and QWEN_MODEL to the local GGUF fixtures.' >&2; exit 2; }
logs=$(mktemp -d "${TMPDIR:-/tmp}/ggml-xdna-smoke.XXXXXX")
trap 'echo "Logs: $logs"' EXIT

# mkdir refuses existing files, directories and symlinks. Only clean up
# directories that this invocation created.
mkdir -- "$source_dir"
trap 'rm -rf -- "$source_dir"; echo "Logs: $logs"' EXIT
mkdir -- "$prefix"
trap 'rm -rf -- "$source_dir" "$prefix"; echo "Logs: $logs"' EXIT

tar -xzf "$archive" --strip-components=1 -C "$source_dir"
clean=(env -i PATH="$PATH" HOME="$HOME")
"${clean[@]}" PREFIX="$prefix" "$source_dir/install.sh"
"${clean[@]}" "$prefix/bin/xdna-ctl" status | tee "$logs/status-before.log"
grep -qx 'Power mode: TURBO (4)' "$logs/status-before.log"
"${clean[@]}" "$prefix/bin/xdna-ctl" doctor | tee "$logs/doctor.log"
grep -qx 'Auto-PDI readiness: ready for Q4_K, Q4_0, and Q8_0' "$logs/doctor.log"

compile_dispatch_trace "$logs/trace.so"

smoke_model() {
    local catalog=$1 model=$2 log="$logs/$1"
    local selected
    guard_release_run "$log" "${clean[@]}" LD_PRELOAD="$logs/trace.so" \
        "$prefix/bin/llama-bench" -dev Vulkan0 -ngl 999 -lm mmap -m "$model" -t 8 -b 512 -ub 512 \
        -p 0 -n 0 -pg 512,2 -r 1 --no-warmup -o json
    python3 - "$log/stdout.log" <<'PY'
import json
import sys

with open(sys.argv[1]) as result:
    [run] = json.load(result)
if (run["n_prompt"], run["n_gen"]) != (512, 2) or run["avg_ts"] <= 0:
    sys.exit("Missing successful 512-token prompt and two-token decode")
PY
    check_native_dispatch "$log/stderr.log" "$catalog"
    selected=$(sed -n 's/.*\[ggml-xdna\] kernel catalog: //p' "$log/stderr.log")
    [[ $(realpath -e -- "$selected") == "$prefix/share/ggml-xdna/kernels/$catalog" ]]
}

smoke_model q4v3-4x8-v4-m512 "$q4"
smoke_model bfp16-4x8-v4-m512 "$q8"
if [[ -n ${Q4_0_MODEL:-} ]]; then
    [[ -f $Q4_0_MODEL ]] || { echo "Q4_0_MODEL not found: $Q4_0_MODEL" >&2; exit 2; }
    smoke_model q4-4x8-v4-m512 "$Q4_0_MODEL"
fi
"${clean[@]}" "$prefix/bin/xdna-ctl" status | tee "$logs/status-after.log"
grep -qx 'Power mode: TURBO (4)' "$logs/status-after.log"
"$prefix/share/ggml-xdna/uninstall.sh"
test ! -e "$prefix/share/ggml-xdna/kernels"
