#!/usr/bin/env bash
set -euo pipefail
archive=${1:?Usage: bash scripts/smoke-install.sh ARCHIVE}
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
tar -tzf "$archive"
tar -xzf "$archive" -C "$work"
name=${archive##*/}
source="$work/${name%.tar.gz}"
prefix="$work/prefix"
PREFIX="$prefix" "$source/install.sh"
kernels="$prefix/share/ggml-xdna/kernels"
test "$(find "$kernels" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | LC_ALL=C sort)" = $'bfp16-4x8-v4-m512\nbfp16-dual4x4-v4-m512\nmxfp4-dual4x4-v4-m512\nq4-4x8-v4-m512\nq4-dual4x4-v4-m512\nq4v3-4x8-v4-m512\nq4v3-dual4x4-v4-m512'
for catalog in q4v3-4x8-v4-m512 q4-4x8-v4-m512 bfp16-4x8-v4-m512 q4v3-dual4x4-v4-m512 q4-dual4x4-v4-m512 bfp16-dual4x4-v4-m512 mxfp4-dual4x4-v4-m512; do
    (cd "$kernels/$catalog" && sha256sum --check SHA256SUMS)
done
for file in bin/llama-cli bin/llama-server bin/llama-bench bin/xdna-ctl lib/libggml-xdna.so; do
    readelf -d "$prefix/$file" | grep -F '$ORIGIN/../lib'
    deps=$(ldd "$prefix/$file")
    printf '%s\n' "$deps"
    if grep -q 'not found' <<< "$deps"; then exit 1; fi
    if grep -E 'lib(ggml|llama|mtmd).*=>' <<< "$deps" | grep -vF "$prefix/"; then exit 1; fi
done
"$prefix/bin/xdna-ctl" --help
version=${name#ggml-xdna-}
version=${version%-linux-x86_64.tar.gz}
test "$("$prefix/bin/xdna-ctl" --version)" = "xdna-ctl $version"
"$prefix/share/ggml-xdna/uninstall.sh"
test ! -e "$prefix/bin/llama-cli"
test ! -e "$prefix/lib/libggml-xdna.so"
for catalog in q4v3-4x8-v4-m512 q4-4x8-v4-m512 bfp16-4x8-v4-m512 q4v3-dual4x4-v4-m512 q4-dual4x4-v4-m512 bfp16-dual4x4-v4-m512 mxfp4-dual4x4-v4-m512; do
    test ! -e "$kernels/$catalog"
done
