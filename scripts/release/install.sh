#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

prefix=${PREFIX:-/usr/local}
[[ $prefix = /* ]] || { echo "PREFIX must be absolute" >&2; exit 2; }
sha256sum --check --status SHA256SUMS
for catalog in q4v3-4x8-v4-m512 q4-4x8-v4-m512 bfp16-4x8-v4-m512 q4v3-dual4x4-v4-m512 q4-dual4x4-v4-m512 bfp16-dual4x4-v4-m512 mxfp4-dual4x4-v4-m512; do
    (cd "share/ggml-xdna/kernels/$catalog" && sha256sum --check SHA256SUMS)
done

if [[ $prefix == /usr/local && ! -w $prefix && $EUID != 0 ]]; then
    echo 'For a system-wide install, run sudo -- ./install.sh from the extracted release.' >&2
    echo 'For a user-only install, run PREFIX="$HOME/.local" ./install.sh.' >&2
    exit 1
fi
manifest="$prefix/share/ggml-xdna/installed-files.sha256"
lock="$prefix/share/ggml-xdna/.install-lock"
mkdir -p -- "$(dirname "$manifest")"
mkdir -- "$lock" || { echo "Another installation operation is active in $prefix" >&2; exit 1; }
installed=()
cleanup() {
    if (( $? != 0 )); then rm -f -- "${installed[@]}"; fi
    rmdir -- "$lock"
}
trap cleanup EXIT
if [[ -e $manifest || -L $manifest || -e "$prefix/share/ggml-xdna/uninstall.sh" || -L "$prefix/share/ggml-xdna/uninstall.sh" ]]; then
    echo "An installation already exists under $prefix. Run its uninstall.sh first." >&2
    exit 1
fi

while read -r _ file; do
    if [[ -e "$prefix/$file" || -L "$prefix/$file" ]]; then
        echo "Refusing to overwrite $prefix/$file" >&2
        exit 1
    fi
done < SHA256SUMS

while read -r _ file; do
    mkdir -p -- "$prefix/$(dirname "$file")"
    installed+=("$prefix/$file")
    cp -a --no-preserve=ownership -- "$file" "$prefix/$file"
done < SHA256SUMS
installed+=("$prefix/share/ggml-xdna/uninstall.sh" "$manifest")
install -m 755 uninstall.sh "$prefix/share/ggml-xdna/uninstall.sh"
install -m 644 SHA256SUMS "$manifest"
echo "Installed into $prefix. Run $prefix/bin/xdna-ctl doctor."
