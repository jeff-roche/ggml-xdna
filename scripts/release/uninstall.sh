#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd "$(dirname "$0")" && pwd)
if [[ -f "$script_dir/installed-files.sha256" ]]; then
    prefix=$(cd "$script_dir/../.." && pwd)
else
    prefix=${PREFIX:-/usr/local}
fi
manifest="$prefix/share/ggml-xdna/installed-files.sha256"
test -f "$manifest" || { echo "No installation manifest in $prefix" >&2; exit 1; }
cd "$prefix"
if [[ ! -w share/ggml-xdna ]]; then
    echo "Write access to $prefix/share/ggml-xdna is required. Use sudo for a system-wide installation." >&2
    exit 1
fi
lock=share/ggml-xdna/.install-lock
mkdir -- "$lock" || { echo "Another installation operation is active in $prefix" >&2; exit 1; }
trap 'rmdir -- "$lock"' EXIT

files=()
while read -r digest file; do
    [[ -n ${digest:-} && -n ${file:-} ]] || continue
    [[ -e $file || -L $file ]] || continue
    printf '%s  %s\n' "$digest" "$file" | sha256sum --check --status - || {
        echo "Installed file was modified: $prefix/$file. No files were removed." >&2
        exit 1
    }
    files+=("$file")
done < "$manifest"

# Collect unique parent directories under share/ggml-xdna from the manifest for bottom-up cleanup.
declare -A dir_set=()
while read -r _ file; do
    [[ -n ${file:-} ]] || continue
    [[ $file == share/ggml-xdna/* ]] || continue
    dir=$(dirname -- "$file")
    while [[ $dir == share/ggml-xdna/* && $dir != "share/ggml-xdna" ]]; do
        dir_set["$dir"]=1
        dir=$(dirname -- "$dir")
    done
done < "$manifest"

rm -f -- "${files[@]}" "$manifest" share/ggml-xdna/uninstall.sh
rmdir -- "$lock"
trap - EXIT

if (( ${#dir_set[@]} > 0 )); then
    while IFS= read -r dir; do
        rmdir -- "$dir" 2>/dev/null || true
    done < <(printf '%s\n' "${!dir_set[@]}" | awk '{ print length($0) "\t" $0 }' | sort -rn | cut -f2-)
fi
rmdir -- share/ggml-xdna/kernels share/ggml-xdna 2>/dev/null || true
echo "Removed ggml-xdna from $prefix."
