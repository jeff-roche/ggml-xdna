_xdna_ctl() {
    local cur=${COMP_WORDS[COMP_CWORD]-} choices model
    COMPREPLY=()
    case "$COMP_CWORD:${COMP_WORDS[1]-}:${COMP_WORDS[2]-}" in
        1:*) choices='status doctor set-power-mode model completions update --help --version' ;;
        2:set-power-mode:*) choices='default performance turbo' ;;
        2:model:*) choices='list show run serve --help' ;;
        2:completions:*) choices='bash' ;;
        2:update:*) choices='--check' ;;
        3:model:list) choices='--print0' ;;
        3:model:show|3:model:run|3:model:serve)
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
            return
            ;;
        *) return ;;
    esac
    mapfile -t COMPREPLY < <(compgen -W "$choices" -- "$cur")
}

complete -F _xdna_ctl xdna-ctl
