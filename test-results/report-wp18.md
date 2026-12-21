# WP-18 — v0.8.0 dual-catalog release

The Linux x86-64 bundle contains the banked `wp08-m256-runtime` catalog for eligible dense Q4_K/Q4_0 weights and standalone `bfp16-4x8` for dominant Q8_0. Both are selected automatically at model load. MoE defaults to Vulkan. The `q2-4x8` and `unified-4x8` catalogs remain source-built opt-ins; the promotion decision and benchmark data are in [WP-17](report-wp17.md).

## Build and integrity

- Built on Ubuntu 24.04 (glibc 2.39). Archive: `dist/ggml-xdna-v0.8.0-linux-x86_64.tar.gz` (17,249,822 bytes). `dist/SHA256SUMS`: `efd10f27366e40c42f5ee29880b85425147614016bcabe9c22142d3d1d4a642b`. The outer archive checksum, the internal file list, and all four files in each kernel manifest passed verification.
- Fetched the public WP-08 archive and compared its four files with the staged payload. The new `wp08-m256-runtime/SHA256SUMS` is byte-identical to the legacy release manifest. Rebuilt `bfp16-4x8` in both the IRON image and the Ubuntu release environment using MLIR-AIE 1.5.0, LLVM-AIE `23.0.0.2026121801+68b3a15d`, NumPy 2.5.5, and HRX packager revision `a08e3aba76a1232724acee81e4436e57110f695f`. All four BFP16 files were byte-identical to the WP-17 payload. Packaging with the fetched and rebuilt catalogs produced the same internal checksums as the local release archive.
- Vulkan patches `0001`–`0010` applied and reversed cleanly in a temporary index. The final patched tree is `e364dcf8445ef97f0322e6b3939d1a8a60753a0c`; its diff is confined to `ggml/src/ggml-vulkan/`. The gitlink remains `bc136226583caede6f2cb7affa355a5e17b5cb55`. WP-18 built the patched tree separately and preserved the validated WP-15–17 implementation and patch payloads.
- Install smoke verified the exact catalog directory list, relative ELF RUNPATH, bundled ggml/llama/mtmd resolution, `xdna-ctl v0.8.0`, and manifest-driven uninstall. The highest required ELF glibc symbol version was `GLIBC_2.39`. Corrupting `catalog.json` in either catalog in a scratch extraction was rejected by the installer before it wrote to the prefix, even after updating the internal archive file list. `xdna-ctl` verifies both promoted catalogs within one root and accepts the earlier WP-08 directory name.

## Local checks

Host: Ryzen AI 7 PRO 350, Radeon 860M (RADV), Linux `7.3.9-300.fc45.x86_64`. Read-only `DRM_AMDXDNA_GET_POWER_MODE` queries before and after testing both returned `4` (`TURBO`). No host power settings were changed.

`just pre-release-check` passed: 45 Rust tests (2 ignored), `cargo fmt --all --check`, and workspace/all-targets clippy with `-D warnings`. Stock Vulkan conformance: `MUL_MAT` **3,013/3,013** and `MUL_MAT_ID` **1,728/1,728**. Gemma 4 E2B Q4_K_M reproduced WikiText-2 **185.8600** PPL (20 chunks, 1,760 NPU commands), and the final warm NPU-to-Vulkan handoff was **0.712248 ms** (target <5 ms). Both catalog manifests and the root/submodule whitespace checks passed.

The first installed `llama-cli` run used a text prompt extending past the 512-token microbatch. Gemma passed. Qwen3-14B selected BFP16 and completed 197 NPU commands, then RADV reported `ErrorDeviceLost`; the kernel logged an AMDGPU compute-ring timeout and successful ring reset. The NPU timeline waits did not time out. This result is retained in `smoke-q8/` under the evidence directory.

The final installed smoke used the bundled `llama-bench` with a 512-token prefill followed by two decode tokens (`-pg 512,2`, batch and microbatch 512, one repetition, no warmup). It inherited zero `GGML_XDNA_*` variables, and resolved both catalogs from the installed prefix. The guard recorded no device faults.

| Model | Installed catalog | NPU commands / waits | Configurations / reloads / fallbacks / timeouts |
| --- | --- | ---: | ---: |
| Gemma 4 E2B Q4_K_M | `wp08-m256-runtime` | 38 / 38 | 1 / 0 / 0 / 0 |
| Qwen3-14B Q8_0 | `bfp16-4x8` | 197 / 197 | 1 / 0 / 0 / 0 |

`xdna-ctl doctor` verified both installed manifests and reported auto-PDI ready. In a scratch extraction, it reported explicit and disabled selections correctly, and failed separately for a missing catalog and for a modified manifest. The smoke uninstalled the bundle and removed `/tmp/ggml-xdna-v080-src` and `/tmp/ggml-xdna-v080-prefix`.

CI, release, and Pages passed YAML parsing and `actionlint`. The configured JavaScript actions support Node 24; Starlight built with Node `v24.24.0` (`npm ci && npm run build`). Postbuild verified **538 local links**, the Pagefind index for **25 pages**, and all **15** existing per-model matrix rows.

Raw logs: `~/.cache/ggml-xdna/wp18-evidence.TBwECs/`, including `pre-release-final/` and `installed-hardware-final/`.
