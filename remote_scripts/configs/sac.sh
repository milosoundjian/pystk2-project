#!/usr/bin/env bash
remote_project_dir="${PYSTK_REMOTE_PROJECT_DIR:-/Vrac/21500050/pystk2-project}"
experiment_name="${PYSTK_EXPERIMENT_NAME:-report-sac-v2}"
config_file="configs/sac/racing-original-reward.toml"
bootstrap_checkpoint=""
remote_python="${PYSTK_REMOTE_PYTHON:-}"
total_timesteps=500000
n_envs=1
machines=(ppti-14-302-12 ppti-14-302-13 ppti-14-302-14 ppti-14-302-15 ppti-14-302-16)
seeds=(1 2 3 4 5)
learning_rates=(0.0001 0.0001 0.0001 0.0001 0.0001)
