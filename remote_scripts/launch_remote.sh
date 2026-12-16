#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/common.sh"
validate_config

dry_run=false
if [[ ${1:-} == --dry-run ]]; then
	dry_run=true
	shift
fi
if [[ $# -ne 0 ]]; then
	echo "Usage: $0 [--dry-run]. Edit configs/ppo.sh for sweep settings." >&2
	exit 1
fi

status=0
for i in "${!machines[@]}"; do
	machine="${machines[$i]}"
	seed="${seeds[$i]}"
	rate="${learning_rates[$i]}"
	name="$(run_name "$seed" "$rate")"
	command=(bash remote_scripts/run_experiment.sh "$seed" "$rate"
		--name "$name" --config "$config_file"
		--timesteps "$total_timesteps" --n-envs "$n_envs")
	if [[ -n "$bootstrap_checkpoint" ]]; then
		command+=(--resume "$bootstrap_checkpoint")
	else
		command+=(--fresh)
	fi
	if [[ -n "$remote_python" ]]; then
		command+=(--python "$remote_python")
	fi
	remote_command="cd $(shell_quote "$remote_project_dir") && $(quote_command "${command[@]}")"
	echo "$machine: $name ($total_timesteps additional steps, all tracks)"
	if "$dry_run"; then
		printf 'ssh %s %s\n' "$(shell_quote "$machine")" "$(shell_quote "$remote_command")"
	elif ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$machine" "$remote_command"; then
		echo "Failed to launch $name on $machine" >&2
		status=1
	fi
done
exit "$status"
