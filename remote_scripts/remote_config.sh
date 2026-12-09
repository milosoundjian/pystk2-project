#!/usr/bin/env bash

# Shared project directory on the PPTI machines. Prepare it before launching.
remote_project_dir="${PYSTK_REMOTE_PROJECT_DIR:-/Vrac/21500050/pystk2-project}"

# Change this for a new sweep; existing run directories are never overwritten.
experiment_name="${PYSTK_EXPERIMENT_NAME:-all-tracks-v1}"
config_file="configs/ppo-all-tracks.toml"
bootstrap_checkpoint="${PYSTK_BOOTSTRAP_CHECKPOINT:-}" # Empty starts from scratch
total_timesteps=1500000
n_envs=1

# Empty means <project>/.venv/bin/python, prepared once with uv sync --locked.
# Alternatively set an absolute path to the Python in a preinstalled environment.
remote_python="${PYSTK_REMOTE_PYTHON:-}"

machines=(
	"ppti-14-302-01" # "ppti-14-302-02" "ppti-14-302-03"
	# "ppti-14-302-04" "ppti-14-302-05" "ppti-14-302-06"
	# "ppti-14-302-07" "ppti-14-302-08" "ppti-14-302-09"
	# "ppti-14-302-10" "ppti-14-302-11" "ppti-14-302-12"
)
seeds=(1) # 2 3 4 5 6 1 2 3 4 5 6)
learning_rates=(
	0.0001 # 0.0001 0.0001 0.0001 0.0001 0.0001
	# 0.0002 0.0002 0.0002 0.0002 0.0002 0.0002
)
