"""Portable continuous-observation statistics paired with each checkpoint."""

from pathlib import Path

import numpy as np
from stable_baselines3.common.vec_env import VecNormalize


def stats_path(model_path):
    return Path(model_path).with_suffix(".normalization.npz")


def save_stats(env, model_path):
    if isinstance(env, VecNormalize):
        rms = env.obs_rms["continuous"]
        np.savez(
            stats_path(model_path),
            mean=rms.mean,
            var=rms.var,
            count=rms.count,
            clip=env.clip_obs,
            epsilon=env.epsilon,
        )


def normalize_env(env, model=None, model_path=None, training=True):
    enabled = (
        True
        if model is None
        else getattr(model, "_pystk_settings", {}).get("normalize", False)
    )
    if not enabled:
        return env
    wrapped = VecNormalize(
        env,
        norm_obs=True,
        norm_reward=False,
        norm_obs_keys=["continuous"],
        training=training,
    )
    if model_path is not None:
        path = stats_path(model_path)
        if not path.is_file():
            env.close()
            raise FileNotFoundError(
                f"Missing checkpoint normalization statistics: {path}"
            )
        with np.load(path, allow_pickle=False) as data:
            rms = wrapped.obs_rms["continuous"]
            if data["mean"].shape != rms.mean.shape:
                env.close()
                raise ValueError("Normalization shape does not match the environment")
            rms.mean = data["mean"].copy()
            rms.var = data["var"].copy()
            rms.count = float(data["count"])
            wrapped.clip_obs = float(data["clip"])
            wrapped.epsilon = float(data["epsilon"])
    return wrapped
