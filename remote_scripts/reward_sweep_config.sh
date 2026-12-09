#!/usr/bin/env bash
# Loaded after remote_config.sh. The original sweep config remains unchanged,
# so close_remote.sh can still stop the current learning-rate/seed sweep.
source_experiment_name="${PYSTK_SOURCE_EXPERIMENT_NAME:-$experiment_name}"
source_learning_rate="${PYSTK_SOURCE_LEARNING_RATE:-0.0002}"
source_run_suffix="${PYSTK_SOURCE_RUN_SUFFIX:-}"
source_machines=("${machines[@]}")
experiment_name="${PYSTK_REWARD_EXPERIMENT_NAME:-reward-ablation-v1}"
branch_point="${PYSTK_REWARD_BRANCH_POINT:-reward-ablation-v1}"
checkpoint_steps="${PYSTK_REWARD_SOURCE_STEPS:-}" # Empty freezes latest available per seed.
total_timesteps=500000
n_envs=1

# Four matched seeds per reward. All variants use the same fixed learning rate.
seeds=(1 2 3 4 1 2 3 4 1 2 3 4)
learning_rates=(
    0.0002 0.0002 0.0002 0.0002
    0.0002 0.0002 0.0002 0.0002
    0.0002 0.0002 0.0002 0.0002
)
reward_variants=(control control control control mild mild mild mild strong strong strong strong)
