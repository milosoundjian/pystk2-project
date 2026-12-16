#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYSTK_REMOTE_CONFIG="${PYSTK_SAC_REMOTE_CONFIG:-$script_dir/configs/sac.sh}"
# Reward-branch modes are specific to the older PPO sweeps.
for argument in "$@"; do
    case "$argument" in
        --branch|--branch-point|--checkpoint-steps|--existing-branch)
            echo "SAC continuation accepts an additional step budget and --dry-run; PPO reward branches are unsupported." >&2
            exit 1 ;;
    esac
done
exec bash "$script_dir/continue_remote.sh" "$@"
