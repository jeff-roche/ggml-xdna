#!/usr/bin/env bash
# Reproduce the audited WP-19/20/21 v4-m512 catalogs (or bfp16-4x8) on Ubuntu 24.04
# with the pinned IRON/MLIR-AIE and LLVM-AIE compiler wheels.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
destination=$(realpath -m "${1:?Usage: bash scripts/build-v4-catalogs.sh OUTPUT_ROOT [CATALOG...]}")
shift
if (( $# == 0 )); then
    catalogs=(q4v3-4x8-v4-m512 q4-4x8-v4-m512 bfp16-4x8-v4-m512 mxfp4-4x8-v4-m512)
else
    catalogs=("$@")
fi

for catalog in "${catalogs[@]}"; do
    case "$catalog" in
        q4v3-4x8-v4-m512|q4-4x8-v4-m512|bfp16-4x8-v4-m512|mxfp4-4x8-v4-m512|bfp16-4x8|q4v3-dual4x4-v4-m512|q4-dual4x4-v4-m512|bfp16-dual4x4-v4-m512|mxfp4-dual4x4-v4-m512) ;;
        *) echo "Unsupported catalog for pinned build: $catalog" >&2; exit 2 ;;
    esac
done

work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

python3 -m venv "$work/venv"
export PATH="$work/venv/bin:$PATH"
python -m pip install --disable-pip-version-check \
    numpy==2.5.5 \
    'https://github.com/Xilinx/mlir-aie/releases/download/v1.5.0/mlir_aie-1.5.0-cp312-cp312-manylinux_2_35_x86_64.whl#sha256=90c463db04af70e625b368ae3c45b2d9594b69902fb594db8ee4f0e7937dfc0a' \
    'https://github.com/Xilinx/llvm-aie/releases/download/nightly/llvm_aie-23.0.0.2026121801%2B68b3a15d-py3-none-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl#sha256=543cbc8aa6ecd924e18a10ab7ac10ae0527a7adeedfc1b500dc2dd3ec64a3e0f'
llvm=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/llvm-aie/bin")')
export PATH="$llvm:$PATH"

revision=a08e3aba76a1232724acee81e4436e57110f695f
mkdir "$work/packager"
curl -fsSL "https://codeload.github.com/Xilinx/mlir-aie/tar.gz/$revision" |
    tar -xz --strip-components=2 -C "$work/packager" "mlir-aie-$revision/third_party/hrx-xclbinutil"
cmake -S "$work/packager/hrx-xclbinutil" -B "$work/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/build" --target hrx-xclbinutil --parallel 4
install -m 755 "$work/build/tools/hrx-xclbinutil" "$work/venv/bin/xclbinutil"

export NPU_CACHE_HOME="$work/iron-cache"
mkdir -p "$destination"

for catalog in "${catalogs[@]}"; do
    case "$catalog" in
        q4v3-4x8-v4-m512)
            flags=(--activation-slices 4 --token-tiles 8 --weight-mode q4v3)
            ;;
        q4-4x8-v4-m512)
            flags=(--activation-slices 4 --token-tiles 8 --weight-mode q4)
            ;;
        bfp16-4x8-v4-m512)
            flags=(--activation-slices 4 --token-tiles 8 --weight-mode bfp16)
            ;;
        mxfp4-4x8-v4-m512)
            flags=(--activation-slices 4 --token-tiles 8 --weight-mode mxfp4)
            ;;
        q4v3-dual4x4-v4-m512)
            flags=(--activation-slices 4 --token-tiles 8 --split-broadcast 2 --weight-mode q4v3)
            ;;
        q4-dual4x4-v4-m512)
            flags=(--activation-slices 4 --token-tiles 8 --split-broadcast 2 --weight-mode q4)
            ;;
        bfp16-dual4x4-v4-m512)
            flags=(--activation-slices 4 --token-tiles 8 --split-broadcast 2 --weight-mode bfp16)
            ;;
        mxfp4-dual4x4-v4-m512)
            flags=(--activation-slices 4 --token-tiles 8 --split-broadcast 2 --weight-mode mxfp4)
            ;;
        bfp16-4x8)
            flags=(--weight-mode bfp16)
            ;;
    esac
    python "$repo/kernels/aie2p/build_catalog.py" --out-dir "$destination" \
        --abi-include "$repo/crates/q4-xdna2-abi/include" "${flags[@]}"
    sums="$repo/assets/kernels/$catalog/SHA256SUMS"
    if [[ -f $sums ]]; then
        (cd "$destination/$catalog" && sha256sum --check "$sums")
    fi
done
