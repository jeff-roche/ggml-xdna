# WP-14 — Release packaging, CI, and documentation

The local release archive, CI definitions, and Starlight site were verified without publishing. The published benchmark source is [WP-13](report-wp13.md). Runtime and build logs are in `~/.cache/ggml-xdna/wp14-evidence/`.

## G14A — Linux archive and installed inference

| Item | Local result |
| --- | --- |
| Archive | `dist/ggml-xdna-v0.7.0-local-linux-x86_64.tar.gz`, 17,126,536 bytes, 47 tar entries |
| SHA-256 | `444b83b8ea23c3ffc92cce6aa8c300364450294a78c4c51ebe7557e8af1be780`, verified against `dist/SHA256SUMS` |
| Build environment | Ubuntu 24.04 container; bundled ELF symbols require at most `GLIBC_2.39`. The local snapshot did not include Git metadata, so the llama.cpp banner reports `b0-unknown`. |
| ELF layout | `llama-cli`, `llama-server`, `llama-bench`, and `xdna-ctl` use `$ORIGIN/../lib` RUNPATH. Libraries use `$ORIGIN:$ORIGIN/../lib`. `ldd` resolved bundled dependencies without missing libraries in the Ubuntu container and on the Fedora hardware host. |
| Install and uninstall | Archive and payload checks passed. Installation into a fresh temporary prefix succeeded; the manifest-based uninstall removed the payload, and the temporary prefixes were cleaned up. |
| `xdna-ctl` | `status` read `TURBO (4)` and both firmware clock values. `doctor` passed device permissions, `amdxdna`, the bundled catalog checksums, and RDNA RADV detection. |
| Gemma 4 E2B | The installed `llama-cli` used its own `share/ggml-xdna/kernels/wp08-m256-runtime` with no `GGML_XDNA_*` variables provided by the caller. A WikiText-2 prompt produced 76 commands and 76 successful waits, one configuration, zero reloads/fallbacks/timeouts, and no swap growth. |

The archive contains the four command-line tools in `bin/`, ggml, llama, mtmd, and XDNA shared libraries in `lib/`, Vulkan/CPU/XDNA backend discovery links, the banked catalog and its checksums under `share/ggml-xdna/kernels/`, `install.sh`, `uninstall.sh`, licenses, `README-RELEASE.txt`, and a SHA-256 manifest of the installable payload.

The CLI smoke used `--ctx-checkpoints 0` alongside `-b 512 -ub 512`. The initial default-checkpoint run loaded the bundled catalog but split its prompt into microbatches that did not qualify for the NPU. Disabling per-slot checkpoints let a full microbatch reach the native path. A release-only executable initializer enables `auto` without editing llama.cpp; explicit environment overrides retain precedence.

## G14B — Workflows and kernel catalog

- `ci.yml`, `release.yml`, and `pages.yml` passed `actionlint` and YAML parsing. Checkout, setup-node, deploy-pages, and the release action use Node 24; upload-pages-artifact is a composite action.
- The Rust checks passed `cargo fmt --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings`, and workspace tests. The existing Rust formatting and lint issues were fixed to make those checks enforceable.
- The Ubuntu release build compiled the bundled tools, Vulkan, the Rust plugin, and both hardware test executables. The release script verified the archive and ran the install smoke locally. GitHub-hosted workflow execution and deployment were outside the local verification.
- All four WP-08 catalog files total **239,510 bytes**. Their hashes are pinned in [`assets/kernels/wp08-m256-runtime/SHA256SUMS`](../assets/kernels/wp08-m256-runtime/SHA256SUMS). The install and staging copies matched the developer cache and checksum manifest, and the six banked checksums across the active and banked WP-08 kernel paths remained unchanged.
- Repository policy excludes compiled kernels from Git. CI and release fetch the pinned `kernels-wp08` asset and verify each file against the tracked checksums. The asset extraction and verification were tested using the local release seed at `~/.cache/ggml-xdna/wp14-evidence/wp08-m256-runtime.tar.gz`. The asset does not yet exist on GitHub; seed it before the first CI or release run.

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

Run these commands yourself after reviewing the local changes. If Pages is already configured for GitHub Actions, skip the `gh api` command. `kernels-wp08` is a separate asset tag that does not match the binary release workflow's version pattern.

```sh
# Seed the pinned kernel asset before CI runs on main.
gh release create kernels-wp08 \
  "$HOME/.cache/ggml-xdna/wp14-evidence/wp08-m256-runtime.tar.gz" \
  --repo jeff-roche/ggml-xdna --target main --title 'Verified WP-08 kernel catalog' \
  --notes 'Banked WP-08 4×8 M256 build. File digests are pinned in assets/kernels/wp08-m256-runtime/SHA256SUMS.'

# Enable GitHub Actions as the Pages publishing source.
gh api --method POST repos/jeff-roche/ggml-xdna/pages -f build_type=workflow

# Publish the llama.cpp commit before publishing the root gitlink that references it.
git -C third_party/llama.cpp push --no-follow-tags origin HEAD:xdna-hybrid-v1
git push --no-follow-tags origin main

# After CI passes, create and publish the first binary release tag.
git tag -a v0.7.0 -m 'ggml-xdna Linux release'
git push origin refs/tags/v0.7.0
```
