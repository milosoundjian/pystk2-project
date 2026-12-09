"""Environment configuration and inference entry points shared with ML-Arena."""

from .actors import make_ppo_actor
from .observations import (
    ContinuousDriving,
    DisableRescue,
    DrivingActions,
    NumericObservations,
    GatedRecovery,
)

env_name = "supertuxkart/flattened_multidiscrete-v0"
action_mode = "multidiscrete"
player_name = "PPO"
driving_only = False
disable_rescue = True
recovery = None


def get_wrappers():
    from functools import partial

    wrappers = [NumericObservations]
    if recovery and recovery.get("enabled", False):
        options = {k: v for k, v in recovery.items() if k != "enabled"}
        wrappers.append(partial(GatedRecovery, automatic=driving_only, **options))
    elif disable_rescue and action_mode != "continuous":
        wrappers.append(DisableRescue)
    if action_mode == "continuous":
        wrappers.append(ContinuousDriving)
    elif driving_only:
        wrappers.append(DrivingActions)
    return wrappers


def create_state():
    return None


def get_actor(module_dir, observation_space, action_space):
    return make_ppo_actor(module_dir, observation_space, action_space)
