#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYSTK_REWARD_CONFIG="$script_dir/continuous_sweep_config.sh"
exec bash "$script_dir/launch_reward_sweep.sh" "$@"
