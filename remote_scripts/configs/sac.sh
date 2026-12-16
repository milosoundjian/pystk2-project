#!/usr/bin/env bash
remote_project_dir="${PYSTK_REMOTE_PROJECT_DIR:-/Vrac/21500050/pystk2-project}"
experiment_name="${PYSTK_EXPERIMENT_NAME:-report-sac-v1}"
config_file="configs/sac/all-tracks.toml"
bootstrap_checkpoint=""
remote_python="${PYSTK_REMOTE_PYTHON:-}"
total_timesteps=500000
n_envs=1
machines=(ppti-14-302-13 ppti-14-302-02 ppti-14-302-03 ppti-14-302-04 ppti-14-302-05)
seeds=(1 2 3 4 5)
learning_rates=(0.0001 0.0001 0.0001 0.0001 0.0001)
