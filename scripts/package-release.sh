#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

version=${1:-}
if [[ ! $version =~ ^v?[0-9]+\.[0-9]+\.[0-9]+([-+][a-zA-Z0-9][a-zA-Z0-9.+-]*)?$ ]]; then
    echo "Usage: bash scripts/package-release.sh vMAJOR.MINOR.PATCH" >&2
    exit 2
fi

name="ggml-xdna-$version-linux-x86_64"
build=${LLAMA_BUILD_DIR:-build/release-llama}
catalog=xdna2-m256-4x8-bfp16
default_source="$HOME/.cache/ggml-xdna/kernels/$catalog"
if [[ ! -d $default_source ]]; then
    default_source="$HOME/.cache/ggml-xdna/kernels/wp08-m256-runtime"
fi
source=${XDNA_KERNEL_SOURCE:-"$default_source"}
sums="$PWD/assets/kernels/$catalog/SHA256SUMS"
dist=${DIST_DIR:-dist}
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
stage="$work/$name"
kernels="$stage/share/ggml-xdna/kernels/$catalog"
mkdir -p "$dist" "$stage/bin" "$stage/lib" "$kernels"

(cd "$source" && sha256sum --check "$sums")
while read -r _ file; do
    install -m 644 "$source/$file" "$kernels/$file"
done < "$sums"
install -m 644 "$sums" "$kernels/SHA256SUMS"
(cd "$kernels" && sha256sum --check SHA256SUMS)

GGML_XDNA_RELEASE_VERSION="$version" cargo build --locked --release -p xdna-ctl
for tool in llama-cli llama-server llama-bench; do
    install -m 755 "$build/bin/$tool" "$stage/bin/$tool"
done
install -m 755 target/release/xdna-ctl "$stage/bin/xdna-ctl"
cp -a "$build"/bin/libggml*.so* "$build"/bin/libllama*.so* "$build"/bin/libmtmd*.so* "$stage/lib/"
install -m 755 target/release/libggml_xdna.so "$stage/lib/libggml-xdna.so"

for exe in "$stage"/bin/*; do
    patchelf --set-rpath '$ORIGIN/../lib' "$exe"
done
while IFS= read -r -d '' lib; do
    patchelf --set-rpath '$ORIGIN:$ORIGIN/../lib' "$lib"
done < <(find "$stage/lib" -type f -print0)
# The ggml dynamic loader searches for backend modules beside the executable.
for backend in ggml-cpu ggml-vulkan ggml-xdna; do
    test -f "$stage/lib/lib$backend.so"
    ln -s "../lib/lib$backend.so" "$stage/bin/lib$backend.so"
done

install -m 755 scripts/release/install.sh scripts/release/uninstall.sh "$stage/"
install -m 644 LICENSE scripts/release/README-RELEASE.txt "$stage/"
install -m 644 third_party/llama.cpp/LICENSE "$stage/share/ggml-xdna/llama.cpp-LICENSE"

(
    cd "$stage"
    find bin lib share -type f -o -type l | LC_ALL=C sort | xargs sha256sum > SHA256SUMS
    sha256sum --check --status SHA256SUMS
)
tar -C "$work" -czf "$work/$name.tar.gz" "$name"
mv -f "$work/$name.tar.gz" "$dist/$name.tar.gz"
(cd "$dist" && sha256sum "$name.tar.gz" > SHA256SUMS)
echo "$dist/$name.tar.gz"
