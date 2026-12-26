---
title: App and editor integrations
description: Use XDNA locally through the OpenAI-compatible llama-server via xdna-ctl serve.
---

| Client | How to use XDNA acceleration |
| --- | --- |
| Bundled `xdna-ctl`, `llama-cli`, `llama-server`, `llama-bench` | Native backend and patched Vulkan runtime |
| Jan, Open WebUI, AnythingLLM | Add an OpenAI-compatible provider pointing to the bundled server |
| Continue, Cline, Roo Code, Zed | Configure an OpenAI-compatible provider with the server URL and model alias |
| Ollama, LM Studio | Their bundled runtimes do not load this backend as a drop-in plugin. Use the bundled server with a client that accepts a custom OpenAI-compatible endpoint. |

## Run the local server

Start the server with `xdna-ctl serve` — it automatically passes `-dev VulkanN` (for your integrated Mesa RADV device), `-ngl 99 -b 512 -ub 512 --ctx-checkpoints 0`, `--host 127.0.0.1`, and `--jinja`:

```sh
xdna-ctl serve /absolute/path/model-Q4_K_M.gguf -- --alias local-model --port 8080
# Or fetch directly from Hugging Face:
xdna-ctl serve -hf bartowski/Qwen_Qwen3-14B-GGUF:Q8_0 -- --alias local-model --port 8080
curl http://127.0.0.1:8080/v1/models
```

`--jinja` uses the model's chat template (enabled by default on `xdna-ctl serve`; pass `--no-jinja` to opt out). Tool calling also requires a compatible model/template. If you want the server to start with your user session, create `~/.config/systemd/user/llama-xdna.service`:

```ini
[Unit]
Description=Local llama.cpp XDNA server

[Service]
ExecStart=/usr/local/bin/xdna-ctl serve %h/models/model-Q4_K_M.gguf -- --alias local-model --port 8080
Restart=on-failure

[Install]
WantedBy=default.target
```

For a user-only install, use `%h/.local/bin/xdna-ctl` in `ExecStart`. Run `systemctl --user daemon-reload` and `systemctl --user enable --now llama-xdna.service`. For advanced setups (or invoking `llama-server` directly), pass `-dev VulkanN -ngl 99 -b 512 -ub 512 --jinja --host 127.0.0.1 --port 8080 -m <model.gguf>`. For on-demand model switching, use [llama-swap](https://github.com/mostlygeek/llama-swap) or the bundled `llama-server` router mode and configure the same executable for each model.

## Jan

1. In **Settings → Model Providers → Add Provider**, select **OpenAI-compatible**.
2. Set **Base URL** to `http://127.0.0.1:8080/v1`. Use the bundled server's port rather than Jan's port `1337`.
3. Enter a placeholder API key, such as `local`, if the form requires one. Enter `local-model` as the model ID.
4. Enable **Tools** under **Capabilities** when your model and template support tool calls.

## Open WebUI, AnythingLLM, and editor agents

Add an OpenAI-compatible connection with base URL `http://127.0.0.1:8080/v1`, API key `local` (or the real key if you require one on the server), and model ID `local-model`. In Continue, Cline, Roo Code, or Zed, use the provider's OpenAI-compatible/custom endpoint option. For a client running in a container or on a different host, use an address reachable from that client instead of its own loopback address.

## Why Ollama and LM Studio need a separate server

The plugin depends on patches `0001`–`0015` in `ggml-vulkan`, including the single-copy `AMDXDNA_BO_SHARE` allocation, `Q4_XDNA2` v3 / `BFP16_XDNA2` / `MXFP4_XDNA2` shared weight readers, GPU activation packing/watchdog shaders, and auto-catalog histogram selection. Ollama and LM Studio ship their own runtimes and do not acquire those hooks by loading `libggml-xdna.so`. The bundled `llama-server` (launched via `xdna-ctl serve`) provides the patched runtime behind an OpenAI-compatible API.
