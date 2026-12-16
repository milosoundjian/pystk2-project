"""Evaluate one policy on a common, track-balanced benchmark."""

import argparse
import hashlib
import json
from pathlib import Path
from importlib.metadata import version

import torch
from ..actors import load_sb3_model

from .benchmark import evaluate_tracks
from .config import load_config
from .envs import make_vec_env
from .normalization import normalize_env, stats_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/ppo/lighthouse.toml"))
    parser.add_argument("--episodes", type=int, help="Episodes per track")
    parser.add_argument(
        "--split", choices=["selection", "validation", "test"], default="validation"
    )
    parser.add_argument("--seed", type=int, help="Override the split's benchmark seed")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--track", help="Evaluate only this track")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    torch.set_num_threads(config["run"].get("torch_threads", 1))
    evaluation = config.get("evaluation", {})
    seed_keys = {
        "selection": "eval_seed",
        "validation": "validation_seed",
        "test": "test_seed",
    }
    seed_defaults = {"selection": 10042, "validation": 20042, "test": 30042}
    seed = (
        args.seed
        if args.seed is not None
        else config["run"].get(seed_keys[args.split], seed_defaults[args.split])
    )
    count = (
        args.episodes
        if args.episodes is not None
        else evaluation.get("episodes_per_track", config["run"]["eval_episodes"])
    )
    if count < 1:
        parser.error("--episodes must be positive")
    env_settings = dict(config["environment"])
    tracks = (
        [args.track]
        if args.track
        else evaluation.get(
            f"{args.split}_tracks", evaluation.get("tracks", env_settings.get("tracks"))
        )
    )
    if tracks is not None:
        env_settings.pop("track", None)
        env_settings["tracks"] = tracks
    model = load_sb3_model(args.model, device="cpu")
    settings = getattr(model, "_pystk_settings", {})
    env = make_vec_env(
        env_settings,
        1,
        seed,
        settings.get("driving_only", False),
        settings.get("disable_rescue", False),
        settings.get("recovery"),
        render_mode="human" if args.render else None,
        reward=config.get("reward"),
        action_mode=settings.get("action_mode", "multidiscrete"),
        history_steps=settings.get("history_steps", 0),
        safeguards=settings.get("safeguards"),
        exclude_observation_fields=settings.get("exclude_observation_fields", ()),
    )
    env = normalize_env(env, model=model, model_path=args.model, training=False)
    try:
        tracks = env.env_method("available_tracks")[0]
        model.set_env(env)
        result = evaluate_tracks(model, env, tracks, count, seed, progress=True)
    finally:
        env.close()
    protocol = {
        "pipeline_sha256": hashlib.sha256(
            b"".join(
                path.read_bytes()
                for path in sorted(Path(__file__).parents[1].rglob("*.py"))
            )
        ).hexdigest(),
        "pystk2_gymnasium": version("pystk2-gymnasium"),
        "stable_baselines3": version("stable-baselines3"),
        "tracks": tracks,
        "episodes_per_track": count,
        "seed": seed,
        "split": args.split,
        "environment": {
            k: v for k, v in env_settings.items() if k not in ("track", "tracks")
        },
        "reward": config.get("reward"),
        "recovery": settings.get("recovery"),
        "safeguards": settings.get("safeguards"),
        "exclude_observation_fields": settings.get("exclude_observation_fields", []),
        "disable_rescue": settings.get("disable_rescue", False),
    }
    result.update(
        {
            "protocol": protocol,
            "protocol_sha256": hashlib.sha256(
                json.dumps(protocol, sort_keys=True).encode()
            ).hexdigest(),
            "model": str(args.model),
            "model_timesteps": model.num_timesteps,
            "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
            "normalization_sha256": hashlib.sha256(
                stats_path(args.model).read_bytes()
            ).hexdigest()
            if settings.get("normalize", False)
            else None,
        }
    )
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
