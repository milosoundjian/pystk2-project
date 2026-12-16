"""Each worker owns one race; the other three karts use built-in AI."""

from functools import partial

import gymnasium as gym
import pystk2_gymnasium  # noqa: F401: register environments
from pystk2_gymnasium import AgentSpec
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from ..pystk_actor import env_name, player_name
from ..observations import (
    ContinuousDriving,
    ContinuousRacing,
    RacingHistory,
    PolicyObservationFilter,
    DisableRescue,
    DrivingActions,
    NumericObservations,
    GatedRecovery,
)
from .metrics import RaceMetrics
from .rewards import RacingReward
from .tracks import TrackSampler
from ..safeguards import DrivingSafeguards


def make_env(
    settings,
    driving_only=False,
    disable_rescue=True,
    recovery=None,
    render_mode=None,
    reward=None,
    action_mode="multidiscrete",
    history_steps=0,
    safeguards=None,
    exclude_observation_fields=(),
):
    settings = dict(settings)
    tracks = settings.pop("tracks", None)
    kart = settings.pop("kart", "")
    env = gym.make(
        "supertuxkart/flattened-v0" if action_mode in ("continuous", "continuous_racing") else env_name,
        agent=AgentSpec(name=player_name, use_ai=False, rank_start=None, kart=kart),
        render_mode=render_mode,
        use_subprocess=False,
        **settings,
    )
    selected = (
        tracks
        if tracks is not None
        else ([settings["track"]] if settings.get("track") else "all")
    )
    env = TrackSampler(env, selected)
    env = NumericObservations(env)
    if reward and reward.get("enabled", False):
        options = {k: v for k, v in reward.items() if k != "enabled"}
        env = RacingReward(env, num_kart=settings["num_kart"], **options)
    env = RaceMetrics(env)
    guarded = safeguards and safeguards.get("enabled", False)
    if guarded:
        if action_mode != "continuous_racing":
            raise ValueError("Driving safeguards require continuous_racing controls")
        env = DrivingSafeguards(env, **{k: v for k, v in safeguards.items() if k != "enabled"})
    elif recovery and recovery.get("enabled", False):
        options = {k: v for k, v in recovery.items() if k != "enabled"}
        env = GatedRecovery(env, automatic=driving_only, **options)
    elif disable_rescue and action_mode not in ("continuous", "continuous_racing"):
        env = DisableRescue(env)
    if guarded:
        pass  # The safeguard wrapper already maps all four racing controls.
    elif action_mode == "continuous_racing":
        env = ContinuousRacing(env)
    elif action_mode == "continuous":
        env = ContinuousDriving(env)
    elif driving_only:
        env = DrivingActions(env)
    if exclude_observation_fields:
        env = PolicyObservationFilter(env, exclude_observation_fields)
    if history_steps:
        env = RacingHistory(env, history_steps)
    return Monitor(env)


def make_vec_env(
    settings,
    n_envs,
    seed,
    driving_only=False,
    disable_rescue=True,
    recovery=None,
    render_mode=None,
    reward=None,
    action_mode="multidiscrete",
    history_steps=0,
    safeguards=None,
    exclude_observation_fields=(),
):
    # Separate workers also keep training and evaluation races isolated.
    env = SubprocVecEnv(
        [
            partial(
                make_env,
                settings,
                driving_only,
                disable_rescue,
                recovery,
                render_mode,
                reward,
                action_mode,
                history_steps,
                safeguards,
                exclude_observation_fields,
            )
            for _ in range(n_envs)
        ],
        start_method="spawn",
    )
    env.seed(seed)
    return env
