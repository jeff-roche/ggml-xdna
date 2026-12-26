_xdna_ctl_complete_models() {
    local cur=$1 model
    case "$cur" in
        ./*|../*|/*|'~'*)
            compopt -o default 2>/dev/null || true
            return
            ;;
    esac
    while IFS= read -r -d '' model; do
        if [[ $model == "$cur"* ]]; then
            COMPREPLY+=("$model")
        fi
    done < <(command "${COMP_WORDS[0]}" model list --print0 2>/dev/null)
    compopt -o filenames 2>/dev/null || true
}

_xdna_ctl() {
    local cur=${COMP_WORDS[COMP_CWORD]-} choices i
    COMPREPLY=()
    case "$COMP_CWORD:${COMP_WORDS[1]-}:${COMP_WORDS[2]-}" in
        1:*) choices='status doctor set-power-mode model run serve bench completions update --help --version' ;;
        2:set-power-mode:*) choices='default performance turbo' ;;
        2:model:*) choices='list show run serve bench --help' ;;
        2:run:*|2:serve:*)
            if [[ $cur == -* ]]; then
                choices='-hf --hf-repo --help'
            else
                _xdna_ctl_complete_models "$cur"
                return
            fi
            ;;
        2:bench:*)
            if [[ $cur == -* ]]; then
                choices='--compare --energy --trace --markdown --json -hf --hf-repo --help'
            else
                _xdna_ctl_complete_models "$cur"
                return
            fi
            ;;
        2:completions:*) choices='bash zsh fish' ;;
        2:update:*) choices='--check' ;;
        3:model:list) choices='--print0' ;;
        3:model:show)
            _xdna_ctl_complete_models "$cur"
            return
            ;;
        3:model:run|3:model:serve)
            if [[ $cur == -* ]]; then
                choices='-hf --hf-repo --help'
            else
                _xdna_ctl_complete_models "$cur"
                return
            fi
            ;;
        3:model:bench)
            if [[ $cur == -* ]]; then
                choices='--compare --energy --trace --markdown --json -hf --hf-repo --help'
            else
                _xdna_ctl_complete_models "$cur"
                return
            fi
            ;;
        *)
            if [[ ${COMP_WORDS[1]-} == bench || ( ${COMP_WORDS[1]-} == model && ${COMP_WORDS[2]-} == bench ) ]]; then
                for ((i = 1; i < COMP_CWORD; i++)); do
                    if [[ ${COMP_WORDS[i]} == -- ]]; then
                        return
                    fi
                done
                if [[ $cur == -* ]]; then
                    choices='--compare --energy --trace --markdown --json -hf --hf-repo --help'
                else
                    _xdna_ctl_complete_models "$cur"
                    return
                fi
            else
                return
            fi
            ;;
    esac
    mapfile -t COMPREPLY < <(compgen -W "$choices" -- "$cur")
}

complete -F _xdna_ctl xdna-ctl
