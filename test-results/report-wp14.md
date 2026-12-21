# WP-14 — Release packaging, CI, and documentation

The local release archive, CI definitions, and Starlight site were verified without publishing. The published benchmark source is [WP-13](report-wp13.md). Runtime and build logs are in `~/.cache/ggml-xdna/wp14-evidence/`.

## G14A — Linux archive and installed inference

| Item | Local result |
| --- | --- |
| Archive | `dist/ggml-xdna-v0.7.0-local-linux-x86_64.tar.gz`, 17,125,594 bytes, 47 tar entries |
| SHA-256 | `0a8aee53a6562556072ce3a31fa2ff6dbd68cabcac666a279a10e30e9bb6ad80`, verified against `dist/SHA256SUMS` |
| Build environment | Ubuntu 24.04 container; bundled ELF symbols require at most `GLIBC_2.39`. The local snapshot did not include Git metadata, so the llama.cpp banner reports `b0-unknown`. |
| ELF layout | `llama-cli`, `llama-server`, `llama-bench`, and `xdna-ctl` use `$ORIGIN/../lib` RUNPATH. Libraries use `$ORIGIN:$ORIGIN/../lib`. `ldd` resolved bundled dependencies without missing libraries in the Ubuntu container and on the Fedora hardware host. |
| Install and uninstall | Archive and payload checks passed. Installation into a fresh temporary prefix succeeded; the manifest-based uninstall removed the payload, and the temporary prefixes were cleaned up. |
| `xdna-ctl` | `status` read `TURBO (4)` and both firmware clock values. `doctor` passed device permissions, `amdxdna`, the bundled catalog checksums, and RDNA RADV detection. |
| Gemma 4 E2B | The installed `llama-cli` used its own `share/ggml-xdna/kernels/xdna2-m256-4x8-bfp16` with no `GGML_XDNA_*` variables provided by the caller. A WikiText-2 prompt produced 76 commands and 76 successful waits, one configuration, zero reloads/fallbacks/timeouts, and no swap growth. |

The archive contains the four command-line tools in `bin/`, ggml, llama, mtmd, and XDNA shared libraries in `lib/`, Vulkan/CPU/XDNA backend discovery links, the banked catalog and its checksums under `share/ggml-xdna/kernels/`, `install.sh`, `uninstall.sh`, licenses, `README-RELEASE.txt`, and a SHA-256 manifest of the installable payload.

The CLI smoke used `--ctx-checkpoints 0` alongside `-b 512 -ub 512`. The initial default-checkpoint run loaded the bundled catalog but split its prompt into microbatches that did not qualify for the NPU. Disabling per-slot checkpoints let a full microbatch reach the native path. A release-only executable initializer enables `auto` without editing llama.cpp; explicit environment overrides retain precedence.

## G14B — Workflows and kernel catalog

- `ci.yml`, `release.yml`, and `pages.yml` passed `actionlint` and YAML parsing. Checkout, setup-node, deploy-pages, and the release action use Node 24; upload-pages-artifact is a composite action.
- The Rust checks passed `cargo fmt --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings`, and workspace tests. The existing Rust formatting and lint issues were fixed to make those checks enforceable.
- The Ubuntu release build compiled the bundled tools, Vulkan, the Rust plugin, and both hardware test executables. The release script verified the archive and ran the install smoke locally. GitHub-hosted workflow execution and deployment were outside the local verification.
- All four catalog files total **239,510 bytes**. Their hashes are pinned in [`assets/kernels/xdna2-m256-4x8-bfp16/SHA256SUMS`](../assets/kernels/xdna2-m256-4x8-bfp16/SHA256SUMS). The four files are byte-for-byte unchanged from the banked catalog; the six checksum checks across the active and banked developer copies also passed. Existing developer cache names remain supported.
- Repository policy excludes compiled kernels from Git. CI and release fetch `xdna2-m256-4x8-bfp16.tar.gz` from the pinned `kernels-xdna2-m256-4x8-bfp16` release and verify each file against the tracked checksums. The asset extraction and verification were tested using the local release seed at `~/.cache/ggml-xdna/releases/xdna2-m256-4x8-bfp16.tar.gz`. The asset does not yet exist on GitHub; seed it before the first CI or release run.

## G14C — Starlight site

`npm ci && npm run build` passed on Node `24.24.0`. Starlight built 10 HTML pages and a Pagefind search index. The postbuild checker verified 191 local links, both 15-model benchmark tables verbatim against WP-13, and the root README's benchmark subset. The dependency audit reported zero vulnerabilities.

Pages: landing, installation, quickstart, power modes, model selection, app and editor integrations, dense crossover matrix, configuration, troubleshooting, and 404.

## G14D — Regression and closeout

| Check | Result |
| --- | --- |
| `just pre-release-check` | Passed; Rust tests ran alongside the hardware gates |
| Rust workspace | 31 tests passed, two ignored |
| Vulkan `MUL_MAT` | 3,013/3,013 |
| Vulkan `MUL_MAT_ID` | 1,728/1,728 |
| Gemma 4 E2B WikiText-2 PPL | `185.8600` after 20 chunks |
| Patch hygiene | All eight numbered patches reverse-applied to the upstream tree. llama.cpp remains at the WP-13 commit `bc136226583caede6f2cb7affa355a5e17b5cb55`. |
| `git diff --check` | Clean in both repositories |
| Host state | Read-only power query returned `4` (`TURBO`); host profile and NPU mode were left as found |

## Publish when ready

Run these commands yourself after reviewing the local changes. If Pages is already configured for GitHub Actions, skip the `gh api` command. `kernels-xdna2-m256-4x8-bfp16` is a separate asset tag that does not match the binary release workflow's version pattern.

```sh
# Seed the pinned kernel asset before CI runs on main.
gh release create kernels-xdna2-m256-4x8-bfp16 \
  "$HOME/.cache/ggml-xdna/releases/xdna2-m256-4x8-bfp16.tar.gz" \
  --repo jeff-roche/ggml-xdna --target main --title 'XDNA 2 M256 4×8 BFP16 kernel catalog' \
  --notes 'Verified release catalog. File digests are pinned in assets/kernels/xdna2-m256-4x8-bfp16/SHA256SUMS.'

# Enable GitHub Actions as the Pages publishing source.
gh api --method POST repos/jeff-roche/ggml-xdna/pages -f build_type=workflow

# Publish the llama.cpp commit before publishing the root gitlink that references it.
git -C third_party/llama.cpp push --no-follow-tags origin HEAD:xdna-hybrid-v1
git push --no-follow-tags origin main

# After CI passes, create and publish the first binary release tag.
git tag -a v0.7.0 -m 'ggml-xdna Linux release'
git push origin refs/tags/v0.7.0
```
