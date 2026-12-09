#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/reward_common.sh"
validate_reward_config

dry_run=false
if [[ ${1:-} == --dry-run ]]; then dry_run=true; shift; fi
[[ $# -eq 0 ]] || { echo "Usage: $0 [--dry-run]" >&2; exit 1; }
status=0
for i in "${!machines[@]}"; do
    machine="${machines[$i]}"
    name="$(reward_job_name "$i")"
    command="cd $(shell_quote "$remote_project_dir") && $(quote_command bash remote_scripts/run_experiment.sh --stop "$name")"
    echo "$machine: interrupt $name"
    if "$dry_run"; then
        printf 'ssh %s %s\n' "$(shell_quote "$machine")" "$(shell_quote "$command")"
    elif ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$machine" "$command"; then status=1; fi
 done
exit "$status"
