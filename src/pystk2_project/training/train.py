"""Train or resume PPO against three built-in AI opponents."""

import argparse
import json
import platform
import socket
import hashlib
import math
import sys
from importlib.metadata import version
from datetime import datetime
from pathlib import Path

import torch
import stable_baselines3
from stable_baselines3 import PPO

from .config import load_config
from .envs import make_vec_env
from .normalization import normalize_env, save_stats
from .metrics import PairedCheckpoint, LogRaceMetrics, RaceEvalCallback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/ppo.toml"))
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume", type=Path, help="PPO checkpoint to continue")
    parser.add_argument(
        "--seed", type=int, help="Training seed; evaluation seeds stay fixed"
    )
    parser.add_argument(
        "--learning-rate", type=float, help="Override PPO learning rate"
    )
    parser.add_argument(
        "--n-envs", type=int, help="Independent race workers on this machine"
    )
    parser.add_argument("--timesteps", type=int, help="Override the training budget")
    args = parser.parse_args()
    config = load_config(args.config)
    run = config["run"]
    threads = run.get("torch_threads", 1)
    if type(threads) is not int or threads < 1:
        parser.error("run.torch_threads must be a positive integer")
    torch.set_num_threads(threads)
    run["torch_threads"] = threads
    print(f"[setup] PyTorch threads={threads}; preparing training", flush=True)
    if args.seed is not None:
        run["seed"] = args.seed
    if args.learning_rate is not None:
        if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
            parser.error("--learning-rate must be positive")
        config["ppo"]["learning_rate"] = args.learning_rate
    if args.n_envs is not None:
        if args.n_envs < 1:
            parser.error("--n-envs must be positive")
        run["n_envs"] = args.n_envs
    if args.timesteps is not None:
        if args.timesteps < 1:
            parser.error("--timesteps must be positive")
        run["total_timesteps"] = args.timesteps
    if config["ppo"]["batch_size"] > run["n_envs"] * config["ppo"]["n_steps"]:
        parser.error("batch_size must not exceed the rollout size after overrides")
    output = args.run_dir or Path("runs") / datetime.now().strftime("ppo-%Y%m%d-%H%M%S")
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.toml").write_bytes(args.config.read_bytes())
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (output / "metadata.json").write_text(
        json.dumps(
            {
                "stable_baselines3": stable_baselines3.__version__,
                "pystk2_gymnasium": version("pystk2-gymnasium"),
                "python": sys.version,
                "platform": platform.platform(),
                "hostname": socket.gethostname(),
                "source_sha256": hashlib.sha256(
                    b"".join(
                        path.read_bytes()
                        for path in sorted(Path(__file__).parents[1].rglob("*.py"))
                    )
                ).hexdigest(),
                "resume_sha256": hashlib.sha256(args.resume.read_bytes()).hexdigest()
                if args.resume
                else None,
                "resume_normalization_sha256": hashlib.sha256(
                    args.resume.with_suffix(".normalization.npz").read_bytes()
                ).hexdigest()
                if args.resume
                and args.resume.with_suffix(".normalization.npz").is_file()
                else None,
                "resume": str(args.resume) if args.resume else None,
            },
            indent=2,
        )
        + "\n"
    )
    settings = config.get("training", {"normalize": True, "driving_only": False})
    resumed = PPO.load(args.resume, device=run["device"]) if args.resume else None
    if resumed is not None:
        previous = getattr(
            resumed, "_pystk_settings", {"normalize": False, "driving_only": False}
        )
        previous = {**previous, "disable_rescue": previous.get("disable_rescue", False), "action_mode": previous.get("action_mode", "multidiscrete")}
        if any(settings[key] != previous[key] for key in ("normalize", "driving_only", "action_mode")):
            raise ValueError(
                "Resume preprocessing/action settings differ; start a fresh run or use the original settings"
            )
    print(f"[setup] Creating {run['n_envs']} training race worker(s)", flush=True)
    env = make_vec_env(
        config["environment"],
        run["n_envs"],
        run["seed"],
        settings["driving_only"],
        settings["disable_rescue"],
        settings.get("recovery"),
        reward=config.get("reward"),
        action_mode=settings.get("action_mode", "multidiscrete"),
    )
    (output / "train_tracks.json").write_text(
        json.dumps(env.env_method("available_tracks")[0], indent=2) + "\n"
    )
    if settings["normalize"]:
        env = normalize_env(env, model=resumed, model_path=args.resume)
    evaluation = None
    try:
        eval_settings = dict(config["environment"])
        eval_options = config.get("evaluation", {})
        if "tracks" in eval_options:
            eval_settings.pop("track", None)
            eval_settings["tracks"] = eval_options["tracks"]
        print("[setup] Creating evaluation race worker", flush=True)
        evaluation = make_vec_env(
            eval_settings,
            1,
            run.get("eval_seed", 10042),
            settings["driving_only"],
            settings["disable_rescue"],
            settings.get("recovery"),
            reward=config.get("reward"),
            action_mode=settings.get("action_mode", "multidiscrete"),
        )
        (output / "eval_tracks.json").write_text(
            json.dumps(evaluation.env_method("available_tracks")[0], indent=2) + "\n"
        )
        if settings["normalize"]:
            evaluation = normalize_env(evaluation, training=False)
        callbacks = [
            LogRaceMetrics(),
            PairedCheckpoint(
                save_freq=max(run["checkpoint_freq"] // run["n_envs"], 1),
                save_path=str(output / "checkpoints"),
                name_prefix="ppo",
            ),
            RaceEvalCallback(
                evaluation,
                best_model_save_path=str(output / "best"),
                log_path=str(output / "evaluations"),
                eval_freq=max(run["eval_freq"] // run["n_envs"], 1),
                n_eval_episodes=run["eval_episodes"],
                deterministic=True,
                evaluation_seed=run.get("eval_seed", 10042),
                tracks=eval_options.get("tracks"),
                episodes_per_track=eval_options.get("episodes_per_track"),
                evaluate_at_start=args.resume is not None,
            ),
        ]
        print(
            "[setup] Loading checkpoint"
            if args.resume
            else "[setup] Creating fresh PPO policy",
            flush=True,
        )
        if args.resume:
            model = PPO.load(
                args.resume,
                env=env,
                device=run["device"],
                seed=run["seed"],
                **config["ppo"],
            )
            model.tensorboard_log = str(output / "tensorboard")
            # Old returns use a different reward; do not mix them into new logs.
            model.ep_info_buffer = None
            model.ep_success_buffer = None
        else:
            model = PPO(
                "MultiInputPolicy",
                env,
                seed=run["seed"],
                device=run["device"],
                tensorboard_log=str(output / "tensorboard"),
                verbose=1,
                **config["ppo"],
            )
        model._pystk_settings = settings
        print(
            f"[training] Starting {run['total_timesteps']} additional steps; evaluation every {run['eval_freq']} steps",
            flush=True,
        )
        model.learn(
            total_timesteps=run["total_timesteps"],
            callback=callbacks,
            reset_num_timesteps=args.resume is None,
        )
        model.save(output / "final_model.zip")
        save_stats(env, output / "final_model.zip")
    finally:
        env.close()
        if evaluation is not None:
            evaluation.close()


if __name__ == "__main__":
    main()
