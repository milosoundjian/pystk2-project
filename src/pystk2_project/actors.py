"""Load a trained SB3 policy for deterministic race-time inference."""

from pathlib import Path

import numpy as np


def load_sb3_model(path, **kwargs):
    """Detect our saved algorithm; historical checkpoints default to PPO."""
    import json
    import zipfile
    from stable_baselines3 import PPO, SAC

    with zipfile.ZipFile(path) as archive:
        algorithm = json.loads(archive.read('data')).get('_pystk_algorithm', 'ppo')
    if algorithm not in ('ppo', 'sac'):
        raise ValueError(f'Unsupported SB3 checkpoint algorithm: {algorithm}')
    return {'ppo': PPO, 'sac': SAC}[algorithm].load(path, **kwargs)


def make_sb3_actor(module_dir, observation_space, action_space):

    path = Path(module_dir) / "pystk_actor.pth"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Train and export an SB3 checkpoint first."
        )
    model = load_sb3_model(path, device="cpu")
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


def make_ppo_actor(module_dir, observation_space, action_space):
    """Compatibility alias for existing PPO callers."""
    return make_sb3_actor(module_dir, observation_space, action_space)
