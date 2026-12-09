"""Load experiment settings."""

import tomllib
import math
from pathlib import Path


def load_config(path):
    with Path(path).open("rb") as stream:
        config = tomllib.load(stream)
    run = config["run"]
    if run["n_envs"] < 1 or run["total_timesteps"] < 1:
        raise ValueError("n_envs and total_timesteps must be positive")
    if config["environment"]["num_kart"] != 4:
        raise ValueError("This setup expects four karts: one learner and three AIs")
    if config["ppo"]["batch_size"] > run["n_envs"] * config["ppo"]["n_steps"]:
        raise ValueError("batch_size must not exceed the rollout size")
    training = config.setdefault("training", {})
    training.setdefault("normalize", True)
    training.setdefault("driving_only", False)
    training.setdefault("disable_rescue", True)
    for key in ("normalize", "driving_only", "disable_rescue"):
        if not isinstance(training[key], bool):
            raise ValueError(f"training.{key} must be a boolean")
    training.setdefault("action_mode", "multidiscrete")
    if training["action_mode"] not in ("multidiscrete", "continuous"):
        raise ValueError("training.action_mode must be multidiscrete or continuous")
    if training["action_mode"] == "continuous" and not training["driving_only"]:
        raise ValueError("Continuous mode currently requires driving_only = true")
    recovery = training.get("recovery")
    if recovery is not None:
        allowed = {"enabled", "stuck_steps", "cooldown_steps", "min_progress"}
        if set(recovery) - allowed:
            raise ValueError("Unknown recovery settings")
        if not isinstance(recovery.get("enabled", False), bool):
            raise ValueError("recovery.enabled must be a boolean")
        for key in ("stuck_steps", "cooldown_steps"):
            if key in recovery and (
                type(recovery[key]) is not int or recovery[key] < 1
            ):
                raise ValueError(f"recovery.{key} must be a positive integer")
        if recovery.get("min_progress", 1.0) <= 0:
            raise ValueError("recovery.min_progress must be positive")
    reward = config.get("reward", {})
    if set(reward) - {
        "enabled",
        "progress_scale",
        "time_penalty",
        "finish_bonus",
        "placement_bonus",
        "position_time_costs",
    }:
        raise ValueError("Unknown reward settings")
    if not isinstance(reward.get("enabled", False), bool):
        raise ValueError("reward.enabled must be a boolean")
    costs = reward.get("position_time_costs")
    if costs is not None and (
        not isinstance(costs, list) or len(costs) != config["environment"]["num_kart"]
        or any(not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0 for x in costs)
    ):
        raise ValueError("reward.position_time_costs must contain one positive finite cost per kart")
    for key, value in reward.items():
        if key not in ("enabled", "position_time_costs") and (not math.isfinite(value) or value < 0):
            raise ValueError(f"reward.{key} must be finite and nonnegative")
    for key in ("eval_episodes", "eval_freq", "checkpoint_freq"):
        if run[key] < 1:
            raise ValueError(f"run.{key} must be positive")
    environment = config["environment"]
    if "track" in environment and "tracks" in environment:
        raise ValueError("Set environment.track or environment.tracks, not both")

    def check_tracks(value):
        if value == "all":
            return
        if (
            not isinstance(value, list)
            or not value
            or any(not isinstance(x, str) or not x for x in value)
            or len(set(value)) != len(value)
        ):
            raise ValueError(
                "tracks must be 'all' or a nonempty list of unique track names"
            )

    if "tracks" in environment:
        check_tracks(environment["tracks"])
    evaluation = config.get("evaluation", {})
    for key in ("tracks", "selection_tracks", "validation_tracks", "test_tracks"):
        if key in evaluation:
            check_tracks(evaluation[key])
    if evaluation.get("episodes_per_track", 1) < 1:
        raise ValueError("evaluation.episodes_per_track must be positive")
    if evaluation.get("selection_tracks") is not None:
        evaluation["tracks"] = evaluation["selection_tracks"]
    return config
