#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/common.sh"
project_dir="$(cd "$script_dir/.." && pwd)"

# Internal tmux entry point: retain the exit status even when tmux closes.
if [[ ${1:-} == --execute ]]; then
	log_file="$2"
	status_file="$3"
	shift 3
    # Show output in the attached pane as well as the persistent log.
    set +e
    (
        echo "Started $(date -u '+%Y-%m-%dT%H:%M:%SZ') on $(hostname)"
        printf 'Command: '; printf '%q ' "$@"; printf '\n'
        "$@"
        result=$?
        echo "Finished $(date -u '+%Y-%m-%dT%H:%M:%SZ'), exit status $result"
        exit "$result"
    ) 2>&1 | tee -a "$log_file"
    result=${PIPESTATUS[0]}
    printf '%s\n' "$result" > "$status_file"
    exit "$result"
fi

# Read-only preflight for a sweep whose sources may live on other NFS hosts.
if [[ ${1:-} == --check-stopped ]]; then
    command -v tmux >/dev/null || { echo "tmux unavailable" >&2; exit 1; }
    shift
    for prefix in "$@"; do
        [[ "$prefix" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 1
        while IFS= read -r session; do
            if [[ "$session" == "$prefix"-* ]]; then
                echo "Error: $session is still active on $(hostname)" >&2
                exit 1
            fi
        done < <(tmux list-sessions -F '#S' 2>/dev/null || true)
    done
    exit 0
fi

# Internal stop entry point used by close_remote.sh.
if [[ ${1:-} == --stop ]]; then
	base="$2"
	[[ "$base" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 1
	while IFS= read -r session; do
		if [[ "$session" == "$base"-part* || "$session" == "$base"-control-part* || "$session" == "$base"-position-cost-part* ]]; then
            # send-keys expects a pane target, not an exact session target.
            # Resolve stable %pane IDs first (session names may contain dots).
            panes="$(tmux list-panes -s -t "=$session" -F '#{pane_id}')"
            while IFS= read -r pane; do
                [[ -n "$pane" ]] || continue
                tmux send-keys -t "$pane" C-c
                echo "Interrupted $session pane $pane"
            done <<< "$panes"
		fi
	done < <(tmux list-sessions -F '#S' 2>/dev/null || true)
	exit 0
fi

if [[ $# -lt 2 ]]; then
	echo "Usage: $0 <seed> <learning-rate> [--fresh] [--continue] [--fork-from RUN_NAME] [--branch-point NAME] [--checkpoint-steps N] [--name NAME] [--config FILE] [--resume MODEL] [--replay-buffer FILE] [--timesteps N] [--n-envs N] [--python PATH] [--dry-run]" >&2
	exit 1
fi
seed="$1"
rate="$2"; shift 2
name="$(run_name "$seed" "$rate")"
python="${remote_python:-$project_dir/.venv/bin/python}"
dry_run=false
continuing=false
fork_from=""
branch_point="position-cost-v1"
checkpoint_steps=""
replay_buffer=""
while [[ $# -gt 0 ]]; do
	case "$1" in
    --fresh)
        bootstrap_checkpoint=""; shift
        ;;
	--dry-run)
		dry_run=true; shift
		;;
	--continue)
		continuing=true; shift
		;;
	--name | --config | --resume | --timesteps | --n-envs | --python | --fork-from | --branch-point | --checkpoint-steps | --replay-buffer)
		if [[ $# -lt 2 ]]; then
			echo "Missing value for $1" >&2; exit 1
		fi
		case "$1" in
		--fork-from) fork_from="$2" ;; --branch-point) branch_point="$2" ;; --checkpoint-steps) checkpoint_steps="$2" ;;
		--name) name="$2" ;; --config) config_file="$2" ;;
		--resume) bootstrap_checkpoint="$2" ;; --timesteps) total_timesteps="$2" ;;
		--replay-buffer) replay_buffer="$2" ;;
		--n-envs) n_envs="$2" ;; --python) python="$2" ;;
		esac
		shift 2
		;;
	*)
		echo "Unknown argument: $1" >&2; exit 1
		;;
	esac
done
if [[ ! "$seed" =~ ^[0-9]+$ || ! "$rate" =~ ^0\.[0-9]*[1-9][0-9]*$ || ! "$name" =~ ^[a-zA-Z0-9_-]+$ || ! "$total_timesteps" =~ ^[1-9][0-9]*$ || ! "$n_envs" =~ ^[1-9][0-9]*$ ]]; then
	echo "Error: invalid seed, rate, name, timestep budget or worker count." >&2
	exit 1
fi
cd "$project_dir"
if [[ -n "$fork_from" ]]; then
    if "$continuing" || [[ ! "$fork_from" =~ ^[a-zA-Z0-9_-]+$ || ! "$branch_point" =~ ^[a-zA-Z0-9_-]+$ ]]; then
        echo "Error: invalid fork source/point or incompatible --continue." >&2; exit 1
    fi
    if [[ -n "$checkpoint_steps" && ! "$checkpoint_steps" =~ ^[1-9][0-9]*$ ]]; then
        echo "Error: checkpoint steps must be positive." >&2; exit 1
    fi
    if "$dry_run"; then
        bootstrap_checkpoint="$project_dir/runs/$fork_from/branch-points/$branch_point/model.zip"
    else
        # Never snapshot a policy while its source job is still training.
        while IFS= read -r session; do
            if [[ "$session" == "$fork_from"-part* || "$session" == "$fork_from"-control-part* || "$session" == "$fork_from"-position-cost-part* ]]; then
                echo "Error: source $session is still running; stop it before branching." >&2; exit 1
            fi
        done < <(tmux list-sessions -F '#S' 2>/dev/null || true)
        snapshot=("$python" -m pystk2_project.training.branch --source "$project_dir/runs/$fork_from" --point "$branch_point")
        if [[ -n "$checkpoint_steps" ]]; then snapshot+=(--steps "$checkpoint_steps"); fi
        bootstrap_checkpoint="$("${snapshot[@]}")"
    fi
elif [[ -n "$checkpoint_steps" ]]; then
    echo "Error: --checkpoint-steps requires --fork-from." >&2; exit 1
fi
base_name="$name"
base_dir="$project_dir/runs/$base_name"
part=1
if "$continuing"; then
	latest=0
	for folder in "$base_dir"/part-*; do
		[[ -d "$folder" ]] || continue
		number="${folder##*/part-}"
		if [[ "$number" =~ ^[1-9][0-9]*$ ]] && ((number > latest)); then latest="$number"; fi
	done
	if ((latest == 0)); then
		echo "Error: no previous parts for $base_name." >&2; exit 1
	fi
	previous="$base_dir/part-$latest"
	bootstrap_checkpoint="$previous/final_model.zip"
	if [[ ! -f "$bootstrap_checkpoint" ]]; then
		best_steps=-1
		bootstrap_checkpoint=""
		for checkpoint in "$previous"/checkpoints/{ppo,sac}_*_steps.zip; do
			[[ -f "$checkpoint" ]] || continue
			number="${checkpoint##*/}"
			number="${number#*_}"
			number="${number%_steps.zip}"
			if [[ "$number" =~ ^[0-9]+$ ]] && ((number > best_steps)); then
				best_steps="$number"
				bootstrap_checkpoint="$checkpoint"
			fi
		done
		if [[ -z "$bootstrap_checkpoint" ]]; then
			echo "Error: $previous has no final or periodic checkpoint to resume." >&2; exit 1
		fi
	fi
	if [[ -f "$previous/final_model.zip" && -f "$previous/replay_buffer.pkl" && -z "$replay_buffer" ]]; then
		replay_buffer="$previous/replay_buffer.pkl"
	fi
	part=$((latest + 1))
fi
name="$base_name-part$part"
run_dir="$base_dir/part-$part"
log_dir="$project_dir/runs/remote_logs"
log_file="$log_dir/$name.log"
status_file="$log_dir/$name.exit"
command=("$python" -u -m pystk2_project.training --config "$config_file"
	--seed "$seed" --learning-rate "$rate"
	--n-envs "$n_envs" --timesteps "$total_timesteps" --run-dir "$run_dir")
if [[ -n "$bootstrap_checkpoint" ]]; then command+=(--resume "$bootstrap_checkpoint"); fi
if [[ -n "$replay_buffer" ]]; then command+=(--replay-buffer "$replay_buffer"); fi
if "$dry_run"; then
	echo "Session: $name"
	echo "Log: $log_file"
	printf 'Command: '
	printf '%q ' "${command[@]}"
	printf '\n'
	exit 0
fi
command -v tmux >/dev/null || {
	echo "Error: tmux is not installed." >&2; exit 1
}
[[ -x "$python" ]] || {
	echo "Error: no Python at $python; run uv sync --locked first or configure remote_python." >&2; exit 1
}
[[ ! -e "$run_dir" && ! -e "$log_file" ]] || {
	echo "Error: existing run/log for $name; choose a new experiment_name or use continue_remote.sh." >&2; exit 1
}
while IFS= read -r session; do
	if [[ "$session" == "$base_name"-part* ]]; then
		echo "Error: $session is still running; wait or stop it before continuing." >&2; exit 1
	fi
done < <(tmux list-sessions -F '#S' 2>/dev/null || true)
# Validate the all-track config and optional checkpoint before detaching.
"$python" - "$config_file" "$bootstrap_checkpoint" <<'PYCODE'
import sys
from pathlib import Path
from pystk2_project.actors import load_sb3_model
from pystk2_project.training.config import load_config
from pystk2_project.training.normalization import stats_path
if sys.version_info < (3, 12):
    raise SystemExit("Python >=3.12 is required")
config = load_config(sys.argv[1])
if config["environment"].get("tracks") != "all":
    raise SystemExit("Remote sweep requires environment.tracks = 'all'")
if config.get("evaluation", {}).get("tracks") != "all":
    raise SystemExit("Remote sweep requires evaluation.tracks = 'all'")
if sys.argv[2]:
    checkpoint = Path(sys.argv[2])
    model = load_sb3_model(checkpoint, device="cpu")
    if getattr(model, "_pystk_algorithm", "ppo") != config.get("algorithm", "ppo"):
        raise SystemExit("Checkpoint/config algorithm mismatch")
    previous = getattr(model, "_pystk_settings", {"normalize": False, "driving_only": False})
    previous.setdefault("action_mode", "multidiscrete")
    for key in ("normalize", "driving_only", "action_mode"):
        if previous[key] != config["training"][key]:
            raise SystemExit(f"Checkpoint/config {key} mismatch")
    if previous.get("history_steps", 0) != config["training"].get("history_steps", 0):
        raise SystemExit("Checkpoint/config history mismatch")
    if previous.get("safeguards") != config["training"].get("safeguards"):
        raise SystemExit("Checkpoint/config safeguards mismatch; use a fresh experiment name")
    if sorted(previous.get("exclude_observation_fields", [])) != sorted(config["training"].get("exclude_observation_fields", [])):
        raise SystemExit("Checkpoint/config observation fields mismatch; use a fresh experiment name")
    if previous["normalize"] and not stats_path(checkpoint).is_file():
        raise SystemExit(f"Missing normalization companion: {stats_path(checkpoint)}")
PYCODE
mkdir -p "$log_dir"
# Reserve the part atomically, including on a shared filesystem.
reservation="$log_dir/$name.reserved"
mkdir "$reservation" || {
	echo "Error: $name has already been launched." >&2; exit 1
}
execution=(bash "$script_dir/run_experiment.sh" --execute "$log_file" "$status_file" "${command[@]}")
if ! tmux new-session -d -s "$name" -c "$project_dir" "$(quote_command "${execution[@]}")"; then
	rmdir "$reservation"
	exit 1
fi
echo "Started session: $name"
echo "Run directory: $run_dir"
echo "Log: $log_file"
echo "Exit status file (created on completion): $status_file"
echo "Attach: tmux attach -t $name"
