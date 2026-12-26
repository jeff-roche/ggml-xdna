#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
destination=${1:?Usage: bash scripts/fetch-kernels.sh DESTINATION [q4v3-4x8-v4-m512|q4-4x8-v4-m512|bfp16-4x8-v4-m512|q4v3-dual4x4-v4-m512|q4-dual4x4-v4-m512|bfp16-dual4x4-v4-m512|mxfp4-dual4x4-v4-m512|wp08-m256-runtime|bfp16-4x8]}
catalog=${2:-q4v3-dual4x4-v4-m512}
case "$catalog" in
    q4v3-4x8-v4-m512|q4-4x8-v4-m512|bfp16-4x8-v4-m512|q4v3-dual4x4-v4-m512|q4-dual4x4-v4-m512|bfp16-dual4x4-v4-m512|mxfp4-dual4x4-v4-m512) archived=$catalog ;;
    wp08-m256-runtime|xdna2-m256-4x8-bfp16) archived=xdna2-m256-4x8-bfp16 ;;
    bfp16-4x8) archived=bfp16-4x8 ;;
    *) echo "Unknown release catalog: $catalog" >&2; exit 2 ;;
esac
sums="$repo/assets/kernels/$catalog/SHA256SUMS"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mapfile -t files < <(awk '{print $2}' "$sums")
if [[ -n ${XDNA_KERNEL_ARCHIVE:-} ]]; then
    tar -xzf "$XDNA_KERNEL_ARCHIVE" -C "$work" -- "${files[@]}"
    source="$work"
elif [[ -f "$repo/assets/kernels/$catalog/catalog.json" ]]; then
    source="$repo/assets/kernels/$catalog"
elif [[ $catalog == *-v4-m512 ]]; then
    if [[ -z ${XDNA_BUILD_KERNELS:-} ]] && curl --fail --silent --location \
        "https://github.com/jeff-roche/ggml-xdna/releases/download/kernels-$archived/$archived.tar.gz" \
        -o "$work/catalog.tar.gz"; then
        tar -xzf "$work/catalog.tar.gz" -C "$work" -- "${files[@]}"
        source="$work"
    else
        bash "$repo/scripts/build-v4-catalogs.sh" "$work" "$catalog"
        source="$work/$catalog"
    fi
elif [[ $catalog == bfp16-4x8 ]]; then
    bash "$repo/scripts/build-bfp16-catalog.sh" "$work"
    source="$work/$catalog"
else
    curl --fail --silent --show-error --location \
        "https://github.com/jeff-roche/ggml-xdna/releases/download/kernels-$archived/$archived.tar.gz" \
        -o "$work/catalog.tar.gz"
    tar -xzf "$work/catalog.tar.gz" -C "$work" -- "${files[@]}"
    source="$work"
fi
(cd "$source" && sha256sum --check "$sums")
mkdir -p "$destination"
for file in "${files[@]}"; do
    install -m 644 "$source/$file" "$destination/$file"
done
install -m 644 "$sums" "$destination/SHA256SUMS"
