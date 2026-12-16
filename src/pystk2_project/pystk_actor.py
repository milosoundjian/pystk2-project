"""Environment configuration and inference entry points shared with ML-Arena."""

from .actors import make_sb3_actor
from .observations import (
    ContinuousDriving,
    ContinuousRacing,
    RacingHistory,
    PolicyObservationFilter,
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
history_steps = 0
safeguards = None
exclude_observation_fields = ()


def get_wrappers():
    from functools import partial

    wrappers = [NumericObservations]
    guarded = safeguards and safeguards.get("enabled", False)
    if guarded:
        from .safeguards import DrivingSafeguards
        wrappers.append(partial(DrivingSafeguards, **{k: v for k, v in safeguards.items() if k != "enabled"}))
    elif recovery and recovery.get("enabled", False):
        options = {k: v for k, v in recovery.items() if k != "enabled"}
        wrappers.append(partial(GatedRecovery, automatic=driving_only, **options))
    elif disable_rescue and action_mode not in ("continuous", "continuous_racing"):
        wrappers.append(DisableRescue)
    if guarded:
        pass
    elif action_mode == "continuous_racing":
        wrappers.append(ContinuousRacing)
    elif action_mode == "continuous":
        wrappers.append(ContinuousDriving)
    elif driving_only:
        wrappers.append(DrivingActions)
    if exclude_observation_fields:
        wrappers.append(partial(PolicyObservationFilter, exclude=exclude_observation_fields))
    if history_steps:
        wrappers.append(partial(RacingHistory, steps=history_steps))
    return wrappers


def create_state():
    return None


def get_actor(module_dir, observation_space, action_space):
    return make_sb3_actor(module_dir, observation_space, action_space)
