#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

upgrade=0
for arg in "$@"; do
    case "$arg" in
        --upgrade) upgrade=1 ;;
        -h|--help)
            echo "Usage: [PREFIX=/usr/local] ./install.sh [--upgrade]"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            echo "Usage: [PREFIX=/usr/local] ./install.sh [--upgrade]" >&2
            exit 2
            ;;
    esac
done

prefix=${PREFIX:-/usr/local}
[[ $prefix = /* ]] || { echo "PREFIX must be absolute" >&2; exit 2; }
sha256sum --check --status SHA256SUMS
for sums in share/ggml-xdna/kernels/*/SHA256SUMS; do
    [[ -f $sums ]] || continue
    (cd "$(dirname "$sums")" && sha256sum --check SHA256SUMS)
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
backup_dir=""
committed=0

cleanup() {
    local rc=$?
    if (( rc != 0 && committed == 0 )); then
        if [[ -n $backup_dir && -d $backup_dir ]]; then
            for f in "${installed[@]}"; do
                rm -f -- "$f"
            done
            (
                cd "$backup_dir"
                find . \( -type f -o -type l \) -print0 | while IFS= read -r -d '' rel; do
                    rel=${rel#./}
                    mkdir -p -- "$prefix/$(dirname "$rel")"
                    cp -a -- "$backup_dir/$rel" "$prefix/$rel"
                done
            )
            rm -rf -- "$backup_dir"
        else
            rm -f -- "${installed[@]}"
        fi
    elif [[ -n $backup_dir && -d $backup_dir ]]; then
        rm -rf -- "$backup_dir"
    fi
    rmdir -- "$lock" 2>/dev/null || true
    return "$rc"
}
trap cleanup EXIT

has_existing=0
if [[ -e $manifest || -L $manifest || -e "$prefix/share/ggml-xdna/uninstall.sh" || -L "$prefix/share/ggml-xdna/uninstall.sh" ]]; then
    has_existing=1
fi

if (( has_existing == 1 && upgrade == 0 )); then
    echo "An installation already exists under $prefix. Run ./install.sh --upgrade or run its uninstall.sh first." >&2
    exit 1
fi

declare -A old_files=()
if (( has_existing == 1 && upgrade == 1 )); then
    if [[ ! -f $manifest ]]; then
        echo "Existing installation under $prefix is missing $manifest; uninstall manually before upgrading." >&2
        exit 1
    fi
    while read -r digest file; do
        [[ -n ${digest:-} && -n ${file:-} ]] || continue
        old_files["$file"]=1
        if [[ -e "$prefix/$file" || -L "$prefix/$file" ]]; then
            (cd "$prefix" && printf '%s  %s\n' "$digest" "$file" | sha256sum --check --status -) || {
                echo "Installed file was modified: $prefix/$file. Aborting upgrade without changes." >&2
                exit 1
            }
        fi
    done < "$manifest"
fi

declare -A new_files=()
while read -r _ file; do
    [[ -n ${file:-} ]] || continue
    new_files["$file"]=1
    if [[ -e "$prefix/$file" || -L "$prefix/$file" ]]; then
        if (( upgrade == 0 )) || [[ -z ${old_files["$file"]+x} ]]; then
            echo "Refusing to overwrite $prefix/$file" >&2
            exit 1
        fi
    fi
done < SHA256SUMS

if (( has_existing == 1 && upgrade == 1 )); then
    backup_dir="$prefix/share/ggml-xdna/.upgrade-backup.$$"
    mkdir -p -- "$backup_dir"
    for file in "${!old_files[@]}"; do
        if [[ -e "$prefix/$file" || -L "$prefix/$file" ]]; then
            mkdir -p -- "$backup_dir/$(dirname "$file")"
            cp -a -- "$prefix/$file" "$backup_dir/$file"
        fi
    done
    for meta in share/ggml-xdna/uninstall.sh share/ggml-xdna/installed-files.sha256; do
        if [[ -e "$prefix/$meta" || -L "$prefix/$meta" ]]; then
            mkdir -p -- "$backup_dir/$(dirname "$meta")"
            cp -a -- "$prefix/$meta" "$backup_dir/$meta"
        fi
    done
fi

while read -r _ file; do
    [[ -n ${file:-} ]] || continue
    mkdir -p -- "$prefix/$(dirname "$file")"
    installed+=("$prefix/$file")
    tmp="$prefix/$file.xdna-tmp.$$"
    cp -a --no-preserve=ownership -- "$file" "$tmp"
    mv -fT -- "$tmp" "$prefix/$file"
done < SHA256SUMS

installed+=("$prefix/share/ggml-xdna/uninstall.sh" "$manifest")
install -m 755 uninstall.sh "$prefix/share/ggml-xdna/uninstall.sh.xdna-tmp.$$"
mv -fT -- "$prefix/share/ggml-xdna/uninstall.sh.xdna-tmp.$$" "$prefix/share/ggml-xdna/uninstall.sh"
install -m 644 SHA256SUMS "$manifest.xdna-tmp.$$"
mv -fT -- "$manifest.xdna-tmp.$$" "$manifest"
committed=1

# Remove obsolete managed files and empty parent directories bottom-up.
if (( has_existing == 1 && upgrade == 1 )); then
    declare -A obsolete_dirs=()
    for file in "${!old_files[@]}"; do
        if [[ -z ${new_files["$file"]+x} ]]; then
            rm -f -- "$prefix/$file"
            if [[ $file == share/ggml-xdna/* ]]; then
                dir=$(dirname -- "$file")
                while [[ $dir == share/ggml-xdna/* && $dir != "share/ggml-xdna" ]]; do
                    obsolete_dirs["$dir"]=1
                    dir=$(dirname -- "$dir")
                done
            fi
        fi
    done
    if (( ${#obsolete_dirs[@]} > 0 )); then
        while IFS= read -r dir; do
            rmdir -- "$prefix/$dir" 2>/dev/null || true
        done < <(printf '%s\n' "${!obsolete_dirs[@]}" | awk '{ print length($0) "\t" $0 }' | sort -rn | cut -f2-)
    fi
    echo "Upgraded $prefix. Run $prefix/bin/xdna-ctl doctor."
else
    echo "Installed into $prefix. Run $prefix/bin/xdna-ctl doctor."
fi
