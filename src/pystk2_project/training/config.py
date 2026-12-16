"""Load experiment settings."""

import tomllib
import math
from pathlib import Path
from ..safeguards import validate_safeguards
from ..observations import validate_policy_exclusions


def load_config(path):
    with Path(path).open("rb") as stream:
        config = tomllib.load(stream)
    run = config["run"]
    freeze_steps = run.get("warm_start_actor_freeze_steps", 5000)
    if type(freeze_steps) is not int or freeze_steps < 0:
        raise ValueError("run.warm_start_actor_freeze_steps must be a nonnegative integer")
    algorithm = config.get("algorithm", "ppo")
    if algorithm not in ("ppo", "sac"):
        raise ValueError("algorithm must be ppo or sac")
    if run["n_envs"] < 1 or run["total_timesteps"] < 1:
        raise ValueError("n_envs and total_timesteps must be positive")
    if config["environment"]["num_kart"] != 4:
        raise ValueError("This setup expects four karts: one learner and three AIs")
    if algorithm == "ppo" and config["ppo"]["batch_size"] > run["n_envs"] * config["ppo"]["n_steps"]:
        raise ValueError("batch_size must not exceed the rollout size")
    training = config.setdefault("training", {})
    if "exclude_observation_fields" in training:
        validate_policy_exclusions(training["exclude_observation_fields"])
    training.setdefault("normalize", True)
    training.setdefault("driving_only", False)
    training.setdefault("disable_rescue", True)
    for key in ("normalize", "driving_only", "disable_rescue"):
        if not isinstance(training[key], bool):
            raise ValueError(f"training.{key} must be a boolean")
    training.setdefault("action_mode", "multidiscrete")
    if training["action_mode"] not in ("multidiscrete", "continuous", "continuous_racing"):
        raise ValueError("Unknown training.action_mode")
    if training["action_mode"] == "continuous" and not training["driving_only"]:
        raise ValueError("Continuous mode currently requires driving_only = true")
    if algorithm == "sac":
        if training["action_mode"] != "continuous_racing":
            raise ValueError("SAC expects action_mode = continuous_racing")
        history = training.get("history_steps", 3)
        if type(history) is not int or history < 1:
            raise ValueError("training.history_steps must be a positive integer")
        training["history_steps"] = history
        if not math.isclose(config["environment"].get("step_size", 0.1), 0.1, abs_tol=1e-9):
            raise ValueError("The SB3 SAC baseline expects 10-Hz steps (step_size = 0.1)")
        options = config["sac"]
        for key in ("batch_size", "buffer_size", "train_freq", "gradient_steps"):
            if type(options[key]) is not int or options[key] < 1:
                raise ValueError(f"sac.{key} must be a positive integer")
        if options["buffer_size"] < options["batch_size"]:
            raise ValueError("SAC buffer must fit at least one batch")
        if type(options["learning_starts"]) is not int or options["learning_starts"] < 0:
            raise ValueError("sac.learning_starts must be nonnegative")
        for key in ("learning_rate", "tau", "gamma"):
            if not math.isfinite(options[key]) or options[key] <= 0:
                raise ValueError(f"sac.{key} must be positive and finite")
        if options["gamma"] > 1 or options["tau"] > 1:
            raise ValueError("SAC gamma and tau must not exceed one")
    recovery = training.get("recovery")
    safeguards = training.get("safeguards")
    if safeguards is not None:
        validate_safeguards(safeguards)
        if safeguards.get("enabled", False):
            if training["action_mode"] != "continuous_racing":
                raise ValueError("Safeguards require continuous_racing controls")
            if recovery and recovery.get("enabled", False):
                raise ValueError("Disable the legacy recovery gate when safeguards are enabled")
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
        not isinstance(costs, list)
        or len(costs) != config["environment"]["num_kart"]
        or any(
            not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0
            for x in costs
        )
    ):
        raise ValueError(
            "reward.position_time_costs must contain one positive finite cost per kart"
        )
    for key, value in reward.items():
        if key not in ("enabled", "position_time_costs") and (
            not math.isfinite(value) or value < 0
        ):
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
