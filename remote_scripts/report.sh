#!/usr/bin/env bash
set -euo pipefail
dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-}" in
    launch|close) action="$1"; shift ;;
    *) echo "Usage: bash remote_scripts/report.sh launch|close [--dry-run]" >&2; exit 2 ;;
esac
if (( $# > 1 )) || [[ $# == 1 && $1 != --dry-run ]]; then exit 2; fi
# Use distinct run names even when a legacy sweep override is exported.
unset PYSTK_EXPERIMENT_NAME
declare -a hosts=()
for config in report-ppo sac; do
    export PYSTK_REMOTE_CONFIG="$dir/configs/$config.sh"
    source "$dir/common.sh"
    validate_config
    [[ ${#machines[@]} == 5 && "${seeds[*]}" == "1 2 3 4 5" && -z "$bootstrap_checkpoint" ]] || {
        echo "Expected five fresh runs per algorithm with seeds 1–5" >&2
        exit 1
    }
    hosts+=("${machines[@]}")
done
if [[ $(printf '%s\n' "${hosts[@]}" | sort -u | wc -l) -ne 10 ]]; then
    echo "Expected ten distinct hosts" >&2
    exit 1
fi
status=0
for config in report-ppo sac; do
    PYSTK_REMOTE_CONFIG="$dir/configs/$config.sh" bash "$dir/${action}_remote.sh" "$@" || status=1
done
exit "$status"
