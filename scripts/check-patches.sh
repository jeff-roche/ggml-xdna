#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
llama="$root/third_party/llama.cpp"
patches=("$root"/patches/llama.cpp/0*.patch)
[[ ${#patches[@]} == 15 ]]
for i in "${!patches[@]}"; do
    printf -v number '%04d' "$((i + 1))"
    [[ ${patches[i]##*/} == "$number"-*.patch ]]
done
read -r _ first _ < "${patches[0]}"
base=$(git -C "$llama" rev-parse "$first^")

git diff --check
git -C "$llama" diff --check
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export GIT_INDEX_FILE="$work/index"
git -C "$llama" read-tree "$base"
head=$(git -C "$llama" rev-parse 'HEAD^{tree}')
head_in_series=false
for patch in "${patches[@]}"; do
    git -C "$llama" apply --cached "$patch"
    tree=$(git -C "$llama" write-tree)
    if [[ $tree == "$head" ]]; then head_in_series=true; fi
done
$head_in_series || { echo "llama.cpp HEAD is not a verified prefix of the patch series." >&2; exit 1; }
git -C "$llama" diff --check "$base" "$tree"
git -C "$llama" diff --exit-code "$base" "$tree" -- . ':(exclude)ggml/src/ggml-vulkan/**'
for ((i = ${#patches[@]} - 1; i >= 0; --i)); do
    git -C "$llama" apply --cached --reverse "${patches[i]}"
done
[[ $(git -C "$llama" write-tree) == "$(git -C "$llama" rev-parse "$base^{tree}")" ]]
git -C "$llama" read-tree HEAD
git -C "$llama" add -A -- .
checkout=$(git -C "$llama" write-tree)
if [[ $checkout != "$head" && $checkout != "$tree" ]]; then
    echo "llama.cpp worktree differs from both HEAD and the verified patched tree." >&2
    exit 1
fi
echo "Vulkan patches 0001–0015 apply and reverse cleanly; all changes are confined to ggml/src/ggml-vulkan/." >&2
if [[ ${1:-} == --tree ]]; then printf '%s\n' "$tree"; fi
