#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
destination=${1:?Usage: bash scripts/fetch-kernels.sh DESTINATION}
catalog=xdna2-m256-4x8-bfp16
sums="$repo/assets/kernels/$catalog/SHA256SUMS"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
if [[ -n ${XDNA_KERNEL_ARCHIVE:-} ]]; then
    cp -- "$XDNA_KERNEL_ARCHIVE" "$work/catalog.tar.gz"
else
    curl --fail --silent --show-error --location \
        "https://github.com/jeff-roche/ggml-xdna/releases/download/kernels-$catalog/$catalog.tar.gz" \
        -o "$work/catalog.tar.gz"
fi
mapfile -t files < <(awk '{print $2}' "$sums")
tar -xzf "$work/catalog.tar.gz" -C "$work" -- "${files[@]}"
(cd "$work" && sha256sum --check "$sums")
mkdir -p "$destination"
for file in "${files[@]}"; do
    install -m 644 "$work/$file" "$destination/$file"
done
install -m 644 "$sums" "$destination/SHA256SUMS"
