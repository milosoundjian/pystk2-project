#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/common.sh"
validate_config
if [[ $# -lt 1 || ! "$1" =~ ^[1-9][0-9]*$ ]]; then
	echo "Usage: $0 <additional-steps> [--branch control|position-cost] [--checkpoint-steps N] [--branch-point NAME] [--existing-branch] [--dry-run]" >&2
	exit 1
fi
additional_steps="$1"; shift
dry_run=false
branch=""
existing_branch=false
branch_point="position-cost-v1"
checkpoint_steps=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) dry_run=true; shift ;;
        --existing-branch) existing_branch=true; shift ;;
        --branch|--branch-point|--checkpoint-steps)
            if [[ $# -lt 2 ]]; then echo "Missing value for $1" >&2; exit 1; fi
            case "$1" in
                --branch) branch="$2" ;;
                --branch-point) branch_point="$2" ;;
                --checkpoint-steps) checkpoint_steps="$2" ;;
            esac
            shift 2 ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
 done
if [[ -n "$branch" && "$branch" != control && "$branch" != position-cost ]]; then
    echo "Error: --branch must be control or position-cost." >&2; exit 1
fi
if [[ -z "$branch" ]] && { "$existing_branch" || [[ -n "$checkpoint_steps" ]]; }; then
    echo "Error: these options require --branch." >&2; exit 1
fi
if [[ -n "$checkpoint_steps" && ! "$checkpoint_steps" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: checkpoint steps must be positive." >&2; exit 1
fi
if "$existing_branch" && [[ -n "$checkpoint_steps" ]]; then
    echo "Error: --checkpoint-steps is only for creating a branch." >&2; exit 1
fi
if [[ ! "$branch_point" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo "Error: invalid branch point name." >&2; exit 1
fi
status=0
for i in "${!machines[@]}"; do
	machine="${machines[$i]}"
	name="$(run_name "${seeds[$i]}" "${learning_rates[$i]}")"
    target="$name"
    selected_config="$config_file"
    mode=(--continue)
    if [[ -n "$branch" ]]; then
        target="$name-$branch"
        if [[ "$branch" == position-cost ]]; then selected_config="configs/ppo-all-tracks-position-cost.toml"; fi
        if ! "$existing_branch"; then
            mode=(--fork-from "$name" --branch-point "$branch_point")
            if [[ -n "$checkpoint_steps" ]]; then mode+=(--checkpoint-steps "$checkpoint_steps"); fi
        fi
    fi
    command=(bash remote_scripts/run_experiment.sh "${seeds[$i]}" "${learning_rates[$i]}"
        "${mode[@]}" --name "$target" --config "$selected_config"
        --timesteps "$additional_steps" --n-envs "$n_envs")
	if [[ -n "$remote_python" ]]; then command+=(--python "$remote_python"); fi
	remote_command="cd $(shell_quote "$remote_project_dir") && $(quote_command "${command[@]}")"
	echo "$machine: continue $target for $additional_steps additional steps"
	if "$dry_run"; then
		printf 'ssh %s %s\n' "$(shell_quote "$machine")" "$(shell_quote "$remote_command")"
	elif ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$machine" "$remote_command"; then
		echo "Failed to continue $name on $machine" >&2
		status=1
	fi
done
exit "$status"
