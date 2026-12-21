#!/usr/bin/env bash
# Reproduce the audited WP-17 catalog on Ubuntu 24.04 with its pinned compiler.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
destination=$(realpath -m "${1:?Usage: bash scripts/build-bfp16-catalog.sh OUTPUT_ROOT}")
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
python "$repo/kernels/aie2p/build_catalog.py" --out-dir "$destination" \
    --abi-include "$repo/crates/q4-xdna2-abi/include" --weight-mode bfp16
(cd "$destination/bfp16-4x8" && sha256sum --check "$repo/assets/kernels/bfp16-4x8/SHA256SUMS")
