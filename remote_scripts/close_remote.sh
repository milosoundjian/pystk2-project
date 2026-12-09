#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/common.sh"
validate_config

dry_run=false
if [[ ${1:-} == --dry-run ]]; then
	dry_run=true; shift
fi
if [[ $# -ne 0 ]]; then
	echo "Usage: $0 [--dry-run]" >&2; exit 1
fi
status=0
for i in "${!machines[@]}"; do
	machine="${machines[$i]}"
	name="$(run_name "${seeds[$i]}" "${learning_rates[$i]}")"
	# Interrupt the process rather than removing unrelated tmux sessions.
	remote_command="cd $(shell_quote "$remote_project_dir") && $(quote_command bash remote_scripts/run_experiment.sh --stop "$name")"
	echo "$machine: interrupt $name (periodic checkpoints remain available)"
	if "$dry_run"; then
		printf 'ssh %s %s\n' "$(shell_quote "$machine")" "$(shell_quote "$remote_command")"
	elif ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$machine" "$remote_command"; then
		status=1
	fi
done
exit "$status"
