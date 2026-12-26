function __xdna_ctl_models
    command xdna-ctl model list --print0 2>/dev/null | string split0
end

function __xdna_ctl_needs_command
    set -l cmd (commandline -opc)
    test (count $cmd) -eq 1
end

function __xdna_ctl_using_command
    set -l cmd (commandline -opc)
    test (count $cmd) -ge 2; and test "$cmd[2]" = "$argv[1]"
end

function __xdna_ctl_using_model_subcommand
    set -l cmd (commandline -opc)
    test (count $cmd) -ge 3; and test "$cmd[2]" = model; and test "$cmd[3]" = "$argv[1]"
end

complete -c xdna-ctl -f

# Top-level commands
complete -c xdna-ctl -n __xdna_ctl_needs_command -a status -d 'Show NPU status, firmware, and AIE topology'
complete -c xdna-ctl -n __xdna_ctl_needs_command -a doctor -d 'Check driver, Vulkan, catalogs, TDR, and memlock'
complete -c xdna-ctl -n __xdna_ctl_needs_command -a set-power-mode -d 'Change the NPU power mode'
complete -c xdna-ctl -n __xdna_ctl_needs_command -a model -d 'List, inspect, benchmark, or launch local/HF GGUF models'
complete -c xdna-ctl -n __xdna_ctl_needs_command -a run -d 'Run a model with llama-cli'
complete -c xdna-ctl -n __xdna_ctl_needs_command -a serve -d 'Serve a model on localhost with llama-server (--jinja)'
complete -c xdna-ctl -n __xdna_ctl_needs_command -a bench -d 'Benchmark a model or compare stock vs. hybrid'
complete -c xdna-ctl -n __xdna_ctl_needs_command -a completions -d 'Print shell completion script'
complete -c xdna-ctl -n __xdna_ctl_needs_command -a update -d 'Update the installed ggml-xdna bundle'
complete -c xdna-ctl -n __xdna_ctl_needs_command -l help -d 'Show help message'
complete -c xdna-ctl -n __xdna_ctl_needs_command -l version -d 'Show release version'

# set-power-mode
complete -c xdna-ctl -n '__xdna_ctl_using_command set-power-mode' -a 'default performance turbo'

# completions
complete -c xdna-ctl -n '__xdna_ctl_using_command completions' -a 'bash zsh fish'

# update
complete -c xdna-ctl -n '__xdna_ctl_using_command update' -l check -d 'Check for a newer release without installing'

# Top-level run / serve
complete -c xdna-ctl -n '__xdna_ctl_using_command run; or __xdna_ctl_using_command serve' -a '(__xdna_ctl_models)'
complete -c xdna-ctl -n '__xdna_ctl_using_command run; or __xdna_ctl_using_command serve' -o hf -l hf-repo -d 'Hugging Face repo[:quant]'

# Top-level bench
complete -c xdna-ctl -n '__xdna_ctl_using_command bench' -a '(__xdna_ctl_models)'
complete -c xdna-ctl -n '__xdna_ctl_using_command bench' -l compare -d 'Compare stock Vulkan vs. XDNA hybrid'
complete -c xdna-ctl -n '__xdna_ctl_using_command bench' -l energy -d 'Sample AMDGPU hwmon PPT power'
complete -c xdna-ctl -n '__xdna_ctl_using_command bench' -l trace -d 'Report catalog, dispatches, PRIME, and PSS'
complete -c xdna-ctl -n '__xdna_ctl_using_command bench' -l markdown -d 'Format output as Markdown'
complete -c xdna-ctl -n '__xdna_ctl_using_command bench' -l json -d 'Format output as JSON'
complete -c xdna-ctl -n '__xdna_ctl_using_command bench' -o hf -l hf-repo -d 'Hugging Face repo[:quant]'

# model subcommands
complete -c xdna-ctl -n '__xdna_ctl_using_command model; and test (count (commandline -opc)) -eq 2' -a 'list show run serve bench --help'
complete -c xdna-ctl -n '__xdna_ctl_using_model_subcommand list' -l print0 -d 'NUL-separated output'
complete -c xdna-ctl -n '__xdna_ctl_using_model_subcommand show' -a '(__xdna_ctl_models)'
complete -c xdna-ctl -n '__xdna_ctl_using_model_subcommand run; or __xdna_ctl_using_model_subcommand serve' -a '(__xdna_ctl_models)'
complete -c xdna-ctl -n '__xdna_ctl_using_model_subcommand run; or __xdna_ctl_using_model_subcommand serve' -o hf -l hf-repo -d 'Hugging Face repo[:quant]'
complete -c xdna-ctl -n '__xdna_ctl_using_model_subcommand bench' -a '(__xdna_ctl_models)'
complete -c xdna-ctl -n '__xdna_ctl_using_model_subcommand bench' -l compare -d 'Compare stock Vulkan vs. XDNA hybrid'
complete -c xdna-ctl -n '__xdna_ctl_using_model_subcommand bench' -l energy -d 'Sample AMDGPU hwmon PPT power'
complete -c xdna-ctl -n '__xdna_ctl_using_model_subcommand bench' -l trace -d 'Report catalog, dispatches, PRIME, and PSS'
complete -c xdna-ctl -n '__xdna_ctl_using_model_subcommand bench' -l markdown -d 'Format output as Markdown'
complete -c xdna-ctl -n '__xdna_ctl_using_model_subcommand bench' -l json -d 'Format output as JSON'
complete -c xdna-ctl -n '__xdna_ctl_using_model_subcommand bench' -o hf -l hf-repo -d 'Hugging Face repo[:quant]'
