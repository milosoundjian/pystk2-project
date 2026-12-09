#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/common.sh"
validate_config
if [[ $# -lt 1 || ! "$1" =~ ^[1-9][0-9]*$ ]]; then
	echo "Usage: $0 <additional-steps> [--dry-run]" >&2
	exit 1
fi
additional_steps="$1"; shift
dry_run=false
if [[ ${1:-} == --dry-run ]]; then
	dry_run=true; shift
fi
if [[ $# -ne 0 ]]; then
	echo "Usage: $0 <additional-steps> [--dry-run]" >&2; exit 1
fi
status=0
for i in "${!machines[@]}"; do
	machine="${machines[$i]}"
	name="$(run_name "${seeds[$i]}" "${learning_rates[$i]}")"
	command=(bash remote_scripts/run_experiment.sh "${seeds[$i]}" "${learning_rates[$i]}"
		--continue --name "$name" --config "$config_file"
		--timesteps "$additional_steps" --n-envs "$n_envs")
	if [[ -n "$remote_python" ]]; then command+=(--python "$remote_python"); fi
	remote_command="cd $(shell_quote "$remote_project_dir") && $(quote_command "${command[@]}")"
	echo "$machine: continue $name for $additional_steps additional steps"
	if "$dry_run"; then
		printf 'ssh %s %s\n' "$(shell_quote "$machine")" "$(shell_quote "$remote_command")"
	elif ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$machine" "$remote_command"; then
		echo "Failed to continue $name on $machine" >&2
		status=1
	fi
done
exit "$status"
