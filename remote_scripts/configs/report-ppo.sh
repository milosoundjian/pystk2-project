#!/usr/bin/env bash
remote_project_dir="${PYSTK_REMOTE_PROJECT_DIR:-/Vrac/21500050/pystk2-project}"
experiment_name="${PYSTK_EXPERIMENT_NAME:-report-ppo-v2}"
config_file="configs/ppo/racing-original-reward.toml"
bootstrap_checkpoint=""
remote_python="${PYSTK_REMOTE_PYTHON:-}"
total_timesteps=500000
n_envs=1
machines=(ppti-14-302-06 ppti-14-302-07 ppti-14-302-09 ppti-14-302-10 ppti-14-302-11)
seeds=(1 2 3 4 5)
learning_rates=(0.0001 0.0001 0.0001 0.0001 0.0001)
