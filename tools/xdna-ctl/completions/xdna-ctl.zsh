#compdef xdna-ctl

_xdna_ctl_models() {
    local -a models
    local line
    while IFS= read -r -d '' line; do
        models+=("$line")
    done < <(command xdna-ctl model list --print0 2>/dev/null)
    if (( ${#models[@]} > 0 )); then
        _describe -t models 'local GGUF model' models
    fi
    _files -g '*.gguf(-.)'
}

_xdna_ctl() {
    local -a top_cmds model_cmds power_modes shells bench_opts
    top_cmds=(
        'status:Show NPU status, firmware, and AIE topology'
        'doctor:Check driver, Vulkan, catalogs, TDR, and memlock'
        'set-power-mode:Change the NPU power mode'
        'model:List, inspect, benchmark, or launch local/HF GGUF models'
        'run:Run a model with llama-cli'
        'serve:Serve a model on localhost with llama-server (--jinja)'
        'bench:Benchmark a model or compare stock vs. hybrid'
        'completions:Print shell completion script'
        'update:Update the installed ggml-xdna bundle'
        '--help:Show help message'
        '--version:Show release version'
    )
    model_cmds=(
        'list:List GGUF files in the inventory'
        'show:Show a GGUF path and size'
        'run:Run a model with llama-cli'
        'serve:Serve a model on localhost with llama-server (--jinja)'
        'bench:Benchmark a model or compare stock vs. hybrid'
        '--help:Show model help'
    )
    power_modes=(default performance turbo)
    shells=(bash zsh fish)
    bench_opts=(
        '--compare:Run same-build stock Vulkan vs. XDNA hybrid'
        '--energy:Sample AMDGPU hwmon PPT power and report J/token'
        '--trace:Report catalog, dispatches, PRIME, and PSS'
        '--markdown:Format summary as a Markdown table'
        '--json:Format summary as JSON'
        '-hf:Load a Hugging Face GGUF spec (repo[:quant])'
        '--hf-repo:Load a Hugging Face GGUF spec (repo[:quant])'
        '--help:Show bench help'
    )

    if (( CURRENT == 2 )); then
        _describe -t commands 'xdna-ctl command' top_cmds
        return
    fi

    case "${words[2]}" in
        set-power-mode)
            (( CURRENT == 3 )) && compadd -a power_modes
            ;;
        completions)
            (( CURRENT == 3 )) && compadd -a shells
            ;;
        update)
            (( CURRENT == 3 )) && compadd -- --check
            ;;
        run|serve)
            if (( CURRENT == 3 )); then
                compadd -- -hf --hf-repo --help
                _xdna_ctl_models
            fi
            ;;
        bench)
            if [[ "${words[CURRENT]}" == -* ]]; then
                _describe -t options 'bench option' bench_opts
            else
                _xdna_ctl_models
            fi
            ;;
        model)
            if (( CURRENT == 3 )); then
                _describe -t commands 'model command' model_cmds
                return
            fi
            case "${words[3]}" in
                list)
                    (( CURRENT == 4 )) && compadd -- --print0
                    ;;
                show)
                    (( CURRENT == 4 )) && _xdna_ctl_models
                    ;;
                run|serve)
                    if (( CURRENT == 4 )); then
                        compadd -- -hf --hf-repo --help
                        _xdna_ctl_models
                    fi
                    ;;
                bench)
                    if [[ "${words[CURRENT]}" == -* ]]; then
                        _describe -t options 'bench option' bench_opts
                    else
                        _xdna_ctl_models
                    fi
                    ;;
            esac
            ;;
    esac
}

_xdna_ctl "$@"
