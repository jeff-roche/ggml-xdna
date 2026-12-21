# Shared helpers for guarded, sequential release hardware tests.
compile_dispatch_trace() {
    cc -std=c11 -O2 -fPIC -shared "$repo/scripts/release/trace-dispatch.c" -ldl -o "$1"
}

guard_release_run() {
    local directory=$1
    shift
    if ! python3 "$repo/.agents/skills/benchmark-model/scripts/guard.py" --timeout 300 "$directory" -- "$@"; then
        dmesg > "$directory/dmesg.log" 2>&1 || true
        journalctl -k -n 150 --no-pager > "$directory/journal-tail.log" 2>&1 || true
        return 1
    fi
}

check_native_dispatch() {
    local log=$1 catalog=$2
    local configs execs waits
    grep -aF 'kernel catalog:' "$log" | grep -F "/$catalog"
    # llama-perplexity can write a progress message without a trailing newline.
    configs=$(grep -ac 'xdna-ioctl: config$' "$log" || true)
    execs=$(grep -ac 'xdna-ioctl: exec$' "$log" || true)
    waits=$(grep -ac 'xdna-ioctl: wait_ns=[0-9][0-9]*$' "$log" || true)
    [[ $configs == 1 ]] || { echo "Expected one configuration; observed $configs." >&2; return 1; }
    (( execs > 0 && execs == waits )) || { echo "NPU commands/waits: $execs/$waits." >&2; return 1; }
    if grep -aiE 'wait_error=|watchdog triggered|\[ggml-xdna\].*(using Vulkan|fallback)' "$log"; then
        return 1
    fi
    printf 'NPU commands/waits: %s/%s; configurations/reloads/fallbacks/timeouts: %s/0/0/0\n' "$execs" "$waits" "$configs"
}
