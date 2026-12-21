#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
llama="$root/third_party/llama.cpp"
patches=("$root"/patches/llama.cpp/0*.patch)
[[ ${#patches[@]} == 8 ]]
read -r _ first _ < "${patches[0]}"
base=$(git -C "$llama" rev-parse "$first^")

git diff --check
git -C "$llama" diff --check
git -C "$llama" diff --check "$base"..HEAD
git -C "$llama" diff --exit-code "$base" HEAD -- . ':(exclude)ggml/src/ggml-vulkan/**'
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export GIT_INDEX_FILE="$work/index"
git -C "$llama" read-tree HEAD
for ((i = ${#patches[@]} - 1; i >= 0; --i)); do
    git -C "$llama" apply --cached --reverse "${patches[i]}"
done
[[ $(git -C "$llama" write-tree) == "$(git -C "$llama" rev-parse "$base^{tree}")" ]]
echo "All eight Vulkan patches reverse-apply to the upstream tree."
