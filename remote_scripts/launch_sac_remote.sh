#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYSTK_REMOTE_CONFIG="${PYSTK_SAC_REMOTE_CONFIG:-$script_dir/configs/sac.sh}"
exec bash "$script_dir/launch_remote.sh" "$@"
