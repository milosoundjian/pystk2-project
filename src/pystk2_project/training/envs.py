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
    DisableRescue,
    DrivingActions,
    NumericObservations,
    GatedRecovery,
)
from .metrics import RaceMetrics
from .rewards import RacingReward
from .tracks import TrackSampler


def make_env(
    settings,
    driving_only=False,
    disable_rescue=True,
    recovery=None,
    render_mode=None,
    reward=None,
    action_mode="multidiscrete",
):
    settings = dict(settings)
    tracks = settings.pop("tracks", None)
    kart = settings.pop("kart", "")
    env = gym.make(
        "supertuxkart/flattened-v0" if action_mode == "continuous" else env_name,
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
    if recovery and recovery.get("enabled", False):
        options = {k: v for k, v in recovery.items() if k != "enabled"}
        env = GatedRecovery(env, automatic=driving_only, **options)
    elif disable_rescue and action_mode != "continuous":
        env = DisableRescue(env)
    if action_mode == "continuous":
        env = ContinuousDriving(env)
    elif driving_only:
        env = DrivingActions(env)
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
            )
            for _ in range(n_envs)
        ],
        start_method="spawn",
    )
    env.seed(seed)
    return env
