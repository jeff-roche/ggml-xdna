# WP-05 — AIE2P throughput verification

Hardware: Ryzen AI 7 PRO 350 (Krackan 1 XDNA 2), Radeon 860M / RADV, Linux `amdxdna` KMQ. Kernel artifacts and raw logs are under `~/.cache/ggml-xdna/kernels/wp05-*` and `/tmp/opencode/ggml-xdna-wp05/`.

## Baseline and prep

| Repository | `v0.1-plumbing` commit |
| --- | --- |
| `ggml-xdna` | `f7f97ac7d7d226cd7a3b0b4c8ddaefad84b6e3b4` |
| `llama.cpp` fork | `d3d59b3eec5e9c8a2ba383c2f226db9e0332bdba` |

`just export-patches`, reverse application of `0004-vk-fix-Q4_XDNA2-fidelity-and-routing.patch` with `git apply --reverse --check`, `just test-rust`, `just build-rust`, and `just install-plugin` passed. Prep commit: `b870f0e`. The tags were created locally.

`cargo test --release -p ggml-xdna cache_flush_bandwidth -- --ignored --nocapture` measured median `0.142 ms` with `CLFLUSHOPT` and `0.135 ms` with `CLFLUSH` for 16 MiB. The `< 2 ms` target passed; this run showed no bandwidth gain from `CLFLUSHOPT`. The driver uses `SYNC_BO` on device-owned allocations and the plugin flushes only lines intersecting imported tensor ranges.

The 1,024-token Gemma prompt and 24 subsequent decode steps passed the prep smoke:

```bash
base=/tmp/opencode/ggml-xdna-wp05
old=/tmp/opencode/ggml-xdna-p5-perf-debug
env -u GGML_XDNA_DISABLE_SHARED -u GGML_VK_PREFER_HOST_MEMORY \
  GGML_XDNA_KERNEL_DIR="$HOME/.cache/ggml-xdna/kernels/wp04-runtime-vector" \
  GGML_XDNA_REPACK=1 GGML_XDNA_MIN_TOKENS=32 GGML_XDNA_CACHE_WEIGHTS=0 GGML_XDNA_TRACE=1 \
  XDNA_PROBE_WARM_DECODE=1 XDNA_PROBE_DUMP="$base/prep-handoff.bin" LD_PRELOAD="$old/preload.so" \
  timeout -k 5s 240s /usr/bin/time -v "$old/tokens" \
  "$HOME/.cache/ggml-xdna/models/gemma-4-E2B-it-Q4_K_M.gguf" \
  /tmp/opencode/ggml-xdna-wikitext-2/wiki.test.raw 1024 24
cmp /tmp/opencode/ggml-xdna-wp04/handoff-runtime.bin "$base/prep-handoff.bin"
```

`cmp` passed for all saved logits. The final NPU timeline wait to first dependent Vulkan submission took `0.320302 ms`. `prep-handoff.log` contains 24 instrumented handoffs overall, with a maximum of `10.885 ms`; the `< 5 ms` gate is for the final handoff.

## Standalone gates

```bash
just --set kernel_out_dir "$HOME/.cache/ggml-xdna/kernels/wp05-g5a-final" build-kernels --single-tile
for columns in 4 8; do
  just --set kernel_out_dir "$HOME/.cache/ggml-xdna/kernels/wp05-g5b-${columns}col" \
    build-kernels --array-columns "$columns"
done
sdk=/tmp/opencode/ggml-xdna-hrx-sdk/fastflow-sdk-linux-x86_64
verify() {
  out="$HOME/.cache/ggml-xdna/kernels/$1"
  timeout -k 5s 25s podman run --rm --security-opt label=disable \
    --device /dev/accel/accel0 --group-add keep-groups --ulimit memlock=-1:-1 \
    -v "$sdk:/opt/hrx:ro" -v "$out:/out:ro" -v "$PWD/kernels/aie2p:/workspace/kernels:ro" \
    -v "$PWD/crates/q4-xdna2-abi/include:/workspace/include:ro" \
    -e HRX_LIBHRX=/opt/hrx/lib/libhrx.so -e IRON_HRX_TIMEOUT=10 localhost/ggml-xdna-iron:latest \
    "OPENBLAS_NUM_THREADS=1 python3 /workspace/kernels/verify_catalog.py --catalog /out/benchmark.json --abi-include /workspace/include --runs $2 --min-cosine 0.9999"
}
verify wp05-g5a-final 7
verify wp05-g5b-4col 5
verify wp05-g5b-8col 5
```

`2 × M × K × N` counts a MAC as two operations. HRX dispatch includes queue submission, DMA and synchronization; the G5A tile counter covers the compute calls, including the affine epilogue.

| Gate / kernel | M × K × N | Warm dispatch | Dispatch rate | Worst cosine |
| --- | --- | ---: | ---: | ---: |
| G5A, prior scalar artifact (WP-04 report) | 64 × 2,048 × 64 | 135.511 ms | 0.124 GOPS | 0.99996981 |
| G5A, rebuilt tagged source | 64 × 2,048 × 64 | 78.614 ms | 0.213 GOPS | 0.99998724 |
| G5A, grouped INT8 `mmul` (unprofiled) | 64 × 2,048 × 64 | 3.163 ms | 5.305 GOPS | 0.99998724 |
| G5A, grouped INT8 `mmul` (profiled) | 64 × 2,048 × 64 | 3.145 ms | 5.334 GOPS | 0.99998724 |
| G5B, 4 rows × 4 columns | 512 × 2,048 × 2,048 | 76.091 ms | 0.05645 TOPS | 0.99998628 |
| G5B, 4 rows × 8 columns | 512 × 2,048 × 2,048 | 38.255 ms | 0.11227 TOPS | 0.99998628 |

**G5A throughput missed.** The profiled grouped kernel took 5,326,930 core cycles (`3.150` operations/cycle), at most `5.67 GOPS` using the `amdxdna` maximum NPU clock of 1,800 MHz. Peano assembly showed no accumulator spill/reload pairs in the grouped kernel; the tagged build spilled accumulator registers. All outputs were finite. A separate single-BF16 affine experiment returned cosine `0.99962996`, below `0.9999`; the kernel keeps the FP32 epilogue.

**G5B throughput missed.** The 32-worker HRX result reached `0.11227 TOPS` vs. the `10 TOPS` target. Both arrays passed the numerical checks with zero nonfinite values.

## Runtime-shaped dispatch and placement

```bash
for columns in 4 8; do
  just --set kernel_out_dir "$HOME/.cache/ggml-xdna/kernels/wp05-runtime-${columns}col" \
    build-kernels --runtime-array "$columns"
done
```

The four-column catalog has 25 allowed `(K,N)` pairs; the eight-column catalog has 23. The standard catalog remains compatible with native RMSNorm and SwiGLU. Runtime projection batches use up to 32 full token blocks (bounded by 32 MiB activation scratch); batches with a sub-64-token tail still use the existing Vulkan route.

```bash
base=/tmp/opencode/ggml-xdna-wp05
old=/tmp/opencode/ggml-xdna-wp04
sed -e 's/constexpr int m = 64;/constexpr int m = 512;/' \
  -e 's/run(backend, 1536, 256) : run(backend, 2048, 64)/run(backend, 2048, 2048) : run(backend, 5120, 1024)/' \
  -e '/double actual = output\[token \* n + row\];/a\            if (!std::isfinite(actual)) return false;' \
  "$old/shapes.cpp" > "$base/shapes-512.cpp"
c++ -std=c++17 -O3 -march=native -Ithird_party/llama.cpp/ggml/include "$base/shapes-512.cpp" \
  "$PWD/build/llama.cpp/bin/libggml.so.1.3.0" "$PWD/build/llama.cpp/bin/libggml-base.so.1.3.0" \
  -Wl,-rpath,"$PWD/build/llama.cpp/bin" -o "$base/shapes-512"
env -u GGML_XDNA_DISABLE_SHARED GGML_XDNA_KERNEL_DIR="$HOME/.cache/ggml-xdna/kernels/wp05-runtime-8col" \
  GGML_XDNA_REPACK=1 GGML_XDNA_MIN_TOKENS=32 GGML_XDNA_CACHE_WEIGHTS=0 GGML_XDNA_TRACE=1 \
  timeout -k 4s 35s strace --seccomp-bpf -f -qq -T -yy -e trace=ioctl,openat \
  -o "$base/array-batch.trace" "$base/shapes-512" 4
```

The Vulkan shared-buffer probe alternated `(K,N) = (2048,2048)` and `(5120,1024)` twice at `M=512`. The driver recorded one PDI open, one configuration, four successful `EXEC_CMD` calls, and zero reloads. Each full 512-token projection used **one** command. The respective FP32-reference cosines were `0.999984492` and `0.999923918`, with no nonfinite outputs or fallbacks. The first shape's two timeline waits were `50.281 ms` and `48.053 ms` (a wait-based rate of `0.08735 TOPS` across the two samples).

With the original single-worker PDI, the 128-token projection group used three `EXEC_CMD` calls instead of six. All 131,072 FP32 values, including the Vulkan consumer, were bit-identical to the pre-WP-05 group result (`batch-group.{log,trace,bin}` and `ggml-xdna-wp04/group-0.bin`).

The eight-column probe at `(K,N)=(1536,512)` used one `EXEC_CMD` for `M=2048` and two for `M=2112`, exercising the boundary at 32 blocks. The outputs were finite and cosines were `0.999980535` and `0.999980505`. Logs: `array-batch-{2048,2112}.{log,trace}`. These commands can be reproduced from the previous probe by replacing the `m` constant with `2048` or `2112`, using `run(backend, 1536, 512)` for both shapes, and passing `1` instead of `4`.

The load-only placement probe (`/tmp/opencode/ggml-xdna-wp05/placement.cc`) reads each loaded tensor from `llama_internal_get_tensor_map()` and checks flags from `ggml_vk_export_tensor_dmabuf`. The expected set is the intersection of catalog `(K,N)` pairs with two-dimensional Q4_0/Q4_K block weights in the original GGUF metadata.

```bash
base=/tmp/opencode/ggml-xdna-wp05
bin="$PWD/build/llama.cpp/bin"
c++ -std=c++17 -O2 -Ithird_party/llama.cpp/include -Ithird_party/llama.cpp/ggml/include \
  -Icrates/q4-xdna2-abi/include "$base/placement.cc" "$bin/libllama.so.1.2.0" \
  "$bin/libggml.so.1.3.0" "$bin/libggml-base.so.1.3.0" -Wl,-rpath,"$bin" -o "$base/placement"
env -u GGML_XDNA_DISABLE_SHARED GGML_XDNA_KERNEL_DIR="$HOME/.cache/ggml-xdna/kernels/wp05-runtime-4col" \
  GGML_XDNA_REPACK=1 GGML_XDNA_CACHE_WEIGHTS=0 \
  python3 /tmp/opencode/ggml-xdna-monitor-memory.py timeout -k 5s 100s \
  /usr/bin/time -v "$base/placement" "$model"
/tmp/opencode/ggml-xdna-handoff-tensors "$model" --q4
```

| Model | NPU-mappable Q4_XDNA2 weights / eligible | Peak loader RSS |
| --- | ---: | ---: |
| Gemma 4 E2B | 211 / 211 | 3,331,708 KiB |
| TinyLlama 1.1B | 154 / 154 | 747,580 KiB |
| Qwen3.8 27B | 73 / 73 | 16,324,308 KiB |
| Qwen2.5 32B | 384 / 384 | 20,693,632 KiB |

The guard stopped the initial Qwen3.8 placement enumeration and an earlier Qwen2.5 load probe after swap grew by over 1 GiB. The reported successful runs kept that guard enabled. Shared placement itself does not map those weights into an NPU context: the project still imports slabs through its bounded PRIME window at dispatch time.

The 32B model also completed a 64-token prompt and one Vulkan decode step on the four-column catalog:

```bash
env -u GGML_XDNA_DISABLE_SHARED -u GGML_VK_PREFER_HOST_MEMORY \
  GGML_XDNA_KERNEL_DIR="$HOME/.cache/ggml-xdna/kernels/wp05-runtime-4col" \
  GGML_XDNA_REPACK=1 GGML_XDNA_CACHE_WEIGHTS=0 GGML_XDNA_TRACE=1 \
  python3 /tmp/opencode/ggml-xdna-monitor-memory.py timeout -k 5s 100s /usr/bin/time -v \
  /tmp/opencode/ggml-xdna-p5-perf-debug/tokens \
  "$HOME/.cache/ggml-xdna/models/Qwen2.5-32B-Instruct-Q4_K_M.gguf" \
  /tmp/opencode/ggml-xdna-wikitext-2/wiki.test.raw 64 1
```

`qwen32-short.log` recorded 318 native projections, no reported runtime fallbacks, and a peak PRIME window of `16,899,899,392` bytes. Including the device heap, activation scratch and command reserve, the peak was `17,000,570,880` bytes (`15.83 GiB`), below the `18 GiB` BO limit. Peak process RSS was `33,360,644 KiB` (`31.82 GiB`), above the separate SPEC RSS target. This RSS measurement includes the process's multiple mappings of shared buffers and is not a physical-duplication measurement. The short run took about `77.7 s` for prefill.

The existing native RMSNorm + QKV path also passed a bitwise comparison against its WP-04 outputs, with eight commands for the fused 128-token group. The unfused control stayed bitwise identical and used three commands instead of six (`rms-group-{0,1}.{log,trace,bin}`).

`just test-rust` passed 15 tests. `env -u GGML_XDNA_KERNEL_DIR GGML_XDNA_MIN_TOKENS=999999 timeout -k 10s 180s ./build/llama.cpp/bin/test-backend-ops -o MUL_MAT` passed **3,013/3,013 Vulkan cases**.

## Full-model throughput and energy

G5C remains gated by G5A and G5B. The table records the last WP-04 Gemma run as a before reference; WP-05 throughput and PPT J/token remain unmeasured. The WP-04 `pp8192` energy improvement is still open.

| Workload | Stock Vulkan tok/s | Tagged hybrid tok/s | WP-05 tok/s | Stock Vulkan PPT J/token | Tagged hybrid PPT J/token | WP-05 PPT J/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pp512 | 679.336 | 10.742 | — | 0.0342 | 0.9050 | — |
| pp2048 | 1,856.103 | 10.907 | — | 0.0173 | 0.8288 | — |
| pp8192 | 1,683.865 | 10.901 | — | 0.0238 | 0.9081 | — |
| tg128 | 25.942 | 23.036 | — | 1.4017 | 1.3339 | — |
