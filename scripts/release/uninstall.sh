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
    [[ -e $file || -L $file ]] || continue
    printf '%s  %s\n' "$digest" "$file" | sha256sum --check --status - || {
        echo "Installed file was modified: $prefix/$file. No files were removed." >&2
        exit 1
    }
    files+=("$file")
done < "$manifest"
rm -f -- "${files[@]}" "$manifest" share/ggml-xdna/uninstall.sh
rmdir -- "$lock"
trap - EXIT
rmdir -- share/ggml-xdna/kernels/{q4v3-4x8-v4-m512,q4-4x8-v4-m512,bfp16-4x8-v4-m512,q4v3-dual4x4-v4-m512,q4-dual4x4-v4-m512,bfp16-dual4x4-v4-m512,mxfp4-dual4x4-v4-m512,wp08-m256-runtime,bfp16-4x8,xdna2-m256-4x8-bfp16} \
    share/ggml-xdna/kernels share/ggml-xdna 2>/dev/null || true
echo "Removed ggml-xdna from $prefix."
