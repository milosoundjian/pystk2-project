#!/usr/bin/env bash
reward_scripts_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$reward_scripts_dir/common.sh"
source "${PYSTK_REWARD_CONFIG:-$reward_scripts_dir/reward_sweep_config.sh}"

validate_reward_config() {
    if [[ ${#reward_variants[@]} -ne ${#machines[@]} ]]; then
        echo "Error: reward sweep needs one machine, seed, rate and variant per job." >&2
        return 1
    fi
    validate_config || return 1
    [[ "$source_experiment_name" =~ ^[a-zA-Z0-9_-]+$ && "$branch_point" =~ ^[a-zA-Z0-9_-]+$ ]] || return 1
    [[ "$source_learning_rate" =~ ^0\.[0-9]*[1-9][0-9]*$ ]] || return 1
    [[ -z "$source_run_suffix" || "$source_run_suffix" =~ ^-[a-zA-Z0-9_-]+$ ]] || return 1
    [[ -z "$checkpoint_steps" || "$checkpoint_steps" =~ ^[1-9][0-9]*$ ]] || return 1
    local i variant reference_rate="${learning_rates[0]}"
    for i in "${!machines[@]}"; do
        variant="${reward_variants[$i]}"
        if [[ "$variant" != control && "$variant" != mild && "$variant" != strong ]]; then
            echo "Error: reward variant must be control, mild or strong." >&2
            return 1
        fi
        if [[ "${learning_rates[$i]}" != "$reference_rate" ]]; then
            echo "Error: hold the learning rate fixed in the reward sweep." >&2
            return 1
        fi
    done
}
reward_job_name() {
    printf '%s-%s-lr%s-seed%s' "$experiment_name" "${reward_variants[$1]}" "${learning_rates[$1]//./p}" "${seeds[$1]}"
}
reward_source_name() {
    printf '%s-lr%s-seed%s%s' "$source_experiment_name" "${source_learning_rate//./p}" "${seeds[$1]}" "$source_run_suffix"
}
reward_config_file() {
    case "$1" in
        control) printf '%s' 'configs/ppo-all-tracks.toml' ;;
        mild) printf '%s' 'configs/ppo-all-tracks-position-cost-mild.toml' ;;
        strong) printf '%s' 'configs/ppo-all-tracks-position-cost.toml' ;;
    esac
}
