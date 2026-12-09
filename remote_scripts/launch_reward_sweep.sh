#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/reward_common.sh"
validate_reward_config

dry_run=false
continuing=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) dry_run=true; shift ;;
        --continue) continuing=true; shift ;;
        --timesteps|--checkpoint-steps)
            if [[ $# -lt 2 || ! "$2" =~ ^[1-9][0-9]*$ ]]; then echo "Expected a positive value for $1" >&2; exit 1; fi
            if [[ "$1" == --timesteps ]]; then total_timesteps="$2"; else checkpoint_steps="$2"; fi
            shift 2 ;;
        *) echo "Usage: $0 [--dry-run] [--continue] [--timesteps N] [--checkpoint-steps N]" >&2; exit 1 ;;
    esac
 done

if [[ "$reward_start_mode" == fresh && -n "$checkpoint_steps" ]]; then
    echo "Error: --checkpoint-steps is not applicable to a fresh-start sweep." >&2
    exit 1
fi

# All sources share NFS storage. Check every source host before any snapshot or
# launch: the destination host may differ from the host that trained the source.
if ! "$dry_run"; then
    status=0
    for machine in "${source_machines[@]}"; do
        checks=("$source_experiment_name" "$experiment_name" "${previous_reward_experiment:-$experiment_name}")
        command="cd $(shell_quote "$remote_project_dir") && $(quote_command bash remote_scripts/run_experiment.sh --check-stopped "${checks[@]}")"
        if ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$machine" "$command"; then status=1; fi
    done
    if [[ "$status" -ne 0 ]]; then
        echo "Error: a host is unreachable or source/reward jobs are still active; no new jobs launched." >&2
        exit 1
    fi
fi
# Freeze all four source policies before starting any destination job. This also
# catches a wrong source experiment name or missing checkpoint without launching
# a partial sweep. All machines see the same shared snapshots.
if ! "$dry_run" && ! "$continuing" && [[ "$reward_start_mode" == fork ]]; then
    python="${remote_python:-$remote_project_dir/.venv/bin/python}"
    frozen=" "
    for i in "${!machines[@]}"; do
        source="$(reward_source_name "$i")"
        if [[ "$frozen" == *" $source "* ]]; then continue; fi
        snapshot=("$python" -m pystk2_project.training.branch
            --source "$remote_project_dir/runs/$source" --point "$branch_point")
        if [[ -n "$checkpoint_steps" ]]; then snapshot+=(--steps "$checkpoint_steps"); fi
        remote_command="cd $(shell_quote "$remote_project_dir") && $(quote_command "${snapshot[@]}")"
        if ! ssh -o BatchMode=yes -o ConnectTimeout=10 "${machines[0]}" "$remote_command"; then
            echo "Error: could not freeze $source; no new jobs launched." >&2
            exit 1
        fi
        frozen+="$source "
    done
fi
status=0
for i in "${!machines[@]}"; do
    machine="${machines[$i]}"
    name="$(reward_job_name "$i")"
    mode=(--fresh)
    if [[ "$reward_start_mode" == fork ]]; then
        mode=(--fork-from "$(reward_source_name "$i")" --branch-point "$branch_point")
    fi
    if "$continuing"; then
        mode=(--continue)
    elif [[ -n "$checkpoint_steps" && "$reward_start_mode" == fork ]]; then
        mode+=(--checkpoint-steps "$checkpoint_steps")
    fi
    command=(bash remote_scripts/run_experiment.sh "${seeds[$i]}" "${learning_rates[$i]}"
        --name "$name" --config "$(reward_config_file "${reward_variants[$i]}")"
        "${mode[@]}" --timesteps "$total_timesteps" --n-envs "$n_envs")
    if [[ -n "$remote_python" ]]; then command+=(--python "$remote_python"); fi
    remote_command="cd $(shell_quote "$remote_project_dir") && $(quote_command "${command[@]}")"
    if "$continuing"; then origin="$name latest part"; elif [[ "$reward_start_mode" == fresh ]]; then origin="fresh random policy"; else origin="$(reward_source_name "$i")"; fi
    echo "$machine: $name ($total_timesteps additional steps; source $origin)"
    if "$dry_run"; then
        printf 'ssh %s %s\n' "$(shell_quote "$machine")" "$(shell_quote "$remote_command")"
    elif ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$machine" "$remote_command"; then
        echo "Failed to launch $name on $machine" >&2
        status=1
    fi
 done
exit "$status"
