#!/usr/bin/env bash
# Independent continuous-control sweep. Old sweep configuration is preserved.
source_experiment_name="${PYSTK_SOURCE_EXPERIMENT_NAME:-$experiment_name}"
previous_reward_experiment="${PYSTK_REWARD_EXPERIMENT_NAME:-reward-ablation-v1}"
source_learning_rate=0.0002 # Unused for fresh starts; kept for common validation.
source_run_suffix=""
source_machines=("${machines[@]}")
experiment_name="${PYSTK_CONTINUOUS_EXPERIMENT_NAME:-continuous-rewards-v1}"
branch_point=continuous-unused
checkpoint_steps=""
reward_start_mode=fresh
reward_config_family=continuous
total_timesteps=1500000
n_envs=1

# Four matched seeds per reward; same initialization seed in each reward group.
seeds=(1 2 3 4 1 2 3 4 1 2 3 4)
learning_rates=(
    0.0002 0.0002 0.0002 0.0002
    0.0002 0.0002 0.0002 0.0002
    0.0002 0.0002 0.0002 0.0002
)
reward_variants=(original original original original control control control control position position position position)
