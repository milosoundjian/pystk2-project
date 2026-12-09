"""Load a trained SB3 policy for deterministic race-time inference."""

from pathlib import Path

import numpy as np


def make_ppo_actor(module_dir, observation_space, action_space):
    from stable_baselines3 import PPO

    path = Path(module_dir) / "pystk_actor.pth"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Train PPO and export a checkpoint first."
        )
    with path.open("rb") as stream:
        model = PPO.load(stream, device="cpu")
    if (
        model.observation_space != observation_space
        or model.action_space != action_space
    ):
        raise ValueError("Checkpoint spaces do not match the race environment")

    statistics = None
    if getattr(model, "_pystk_settings", {}).get("normalize", False):
        with np.load(
            Path(module_dir) / "normalization.npz", allow_pickle=False
        ) as data:
            statistics = {key: data[key].copy() for key in data.files}

    def actor(state, obs):
        if statistics is not None:
            obs = dict(obs)
            obs["continuous"] = np.clip(
                (obs["continuous"] - statistics["mean"])
                / np.sqrt(statistics["var"] + statistics["epsilon"]),
                -statistics["clip"],
                statistics["clip"],
            ).astype(np.float32)
        action, _ = model.predict(obs, deterministic=True)
        return action

    return actor
