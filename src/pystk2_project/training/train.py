"""Train or resume SB3 PPO/SAC against three built-in AI opponents."""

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
from stable_baselines3 import PPO, SAC

from ..actors import load_sb3_model

from .config import load_config
from .envs import make_vec_env
from .normalization import normalize_env, save_stats
from .metrics import PairedCheckpoint, LogRaceMetrics, RaceEvalCallback
from .warm_start import FreezeSACActor, transfer_actor
from .logging import append_tensorboard_run


def resume_options(model, options):
    """Keep SB3's saved policy kwargs, including its injected defaults."""
    result = dict(options)
    requested = result.pop('policy_kwargs', {})
    if any(model.policy_kwargs.get(key) != value for key, value in requested.items()):
        raise ValueError('Resume policy architecture differs from the checkpoint')
    return result


def main(default_config="configs/ppo/lighthouse.toml"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(default_config))
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume", type=Path, help="SB3 checkpoint to continue")
    parser.add_argument("--warm-start", type=Path, help="SAC actor-only transfer with fresh critics/replay for a new reward")
    parser.add_argument("--tensorboard-run", type=Path, help="Append to an existing exact TensorBoard run folder (requires --resume)")
    parser.add_argument("--replay-buffer", type=Path, help="Optional saved SAC replay buffer when resuming")
    parser.add_argument("--track", help="Restrict training and evaluation to one eligible track")
    parser.add_argument(
        "--seed", type=int, help="Training seed; evaluation seeds stay fixed"
    )
    parser.add_argument(
        "--learning-rate", type=float, help="Override the learning rate"
    )
    parser.add_argument(
        "--n-envs", type=int, help="Independent race workers on this machine"
    )
    parser.add_argument("--timesteps", type=int, help="Override the training budget")
    args = parser.parse_args()
    config = load_config(args.config)
    algorithm = config.get("algorithm", "ppo")
    model_class = {"ppo": PPO, "sac": SAC}[algorithm]
    algorithm_options = config[algorithm]
    if args.warm_start and (algorithm != "sac" or args.resume is not None):
        parser.error("--warm-start requires SAC and cannot be combined with --resume")
    if args.tensorboard_run and not args.resume:
        parser.error("--tensorboard-run requires --resume")
    source_path = args.resume or args.warm_start
    if args.warm_start:
        algorithm_options["learning_starts"] = 0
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
        algorithm_options["learning_rate"] = args.learning_rate
    if args.n_envs is not None:
        if args.n_envs < 1:
            parser.error("--n-envs must be positive")
        run["n_envs"] = args.n_envs
    if args.timesteps is not None:
        if args.timesteps < 1:
            parser.error("--timesteps must be positive")
        run["total_timesteps"] = args.timesteps
    if algorithm == "ppo" and config["ppo"]["batch_size"] > run["n_envs"] * config["ppo"]["n_steps"]:
        parser.error("batch_size must not exceed the rollout size after overrides")
    if args.replay_buffer and (algorithm != "sac" or args.resume is None):
        parser.error("--replay-buffer requires SAC and --resume")
    if args.track:
        config["environment"].pop("track", None)
        config["environment"]["tracks"] = [args.track]
        config.setdefault("evaluation", {})["tracks"] = [args.track]
    output = args.run_dir or Path("runs") / datetime.now().strftime(f"{algorithm}-%Y%m%d-%H%M%S")
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.toml").write_bytes(args.config.read_bytes())
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (output / "metadata.json").write_text(
        json.dumps(
            {
                "algorithm": algorithm,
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
                "tensorboard_run": str(args.tensorboard_run.resolve()) if args.tensorboard_run else None,
                "warm_start": str(args.warm_start) if args.warm_start else None,
                "warm_start_sha256": hashlib.sha256(args.warm_start.read_bytes()).hexdigest()
                if args.warm_start else None,
            },
            indent=2,
        )
        + "\n"
    )
    settings = config.get("training", {"normalize": True, "driving_only": False})
    resumed = load_sb3_model(source_path, device=run["device"]) if source_path else None
    if resumed is not None and not isinstance(resumed, model_class):
        raise ValueError("Resume checkpoint algorithm does not match the configuration")
    if resumed is not None:
        previous = getattr(
            resumed, "_pystk_settings", {"normalize": False, "driving_only": False}
        )
        previous = {
            **previous,
            "disable_rescue": previous.get("disable_rescue", False),
            "action_mode": previous.get("action_mode", "multidiscrete"),
        }
        if settings.get("history_steps", 0) != previous.get("history_steps", 0):
            raise ValueError("Resume history settings differ from the checkpoint")
        if settings.get("safeguards") != previous.get("safeguards"):
            raise ValueError("Resume safeguard settings differ; start a fresh run for the new observation space")
        if sorted(settings.get("exclude_observation_fields", [])) != sorted(previous.get("exclude_observation_fields", [])):
            raise ValueError("Resume observation fields differ; start a fresh run for the pruned policy inputs")
        if any(
            settings[key] != previous[key]
            for key in ("normalize", "driving_only", "action_mode")
        ):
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
        history_steps=settings.get("history_steps", 0),
        safeguards=settings.get("safeguards"),
        exclude_observation_fields=settings.get("exclude_observation_fields", ()),
    )
    (output / "train_tracks.json").write_text(
        json.dumps(env.env_method("available_tracks")[0], indent=2) + "\n"
    )
    if settings["normalize"]:
        env = normalize_env(env, model=resumed, model_path=source_path)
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
            history_steps=settings.get("history_steps", 0),
            safeguards=settings.get("safeguards"),
            exclude_observation_fields=settings.get("exclude_observation_fields", ()),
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
                name_prefix=algorithm,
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
                evaluate_at_start=source_path is not None,
            ),
        ]
        print(
            "[setup] Loading checkpoint"
            if args.resume
            else f"[setup] Creating fresh {algorithm.upper()} policy",
            flush=True,
        )
        if args.resume:
            model = model_class.load(
                args.resume,
                env=env,
                device=run["device"],
                seed=run["seed"],
                **resume_options(resumed, algorithm_options),
            )
            model.tensorboard_log = str(output / "tensorboard")
            # Old returns use a different reward; do not mix them into new logs.
            model.ep_info_buffer = None
            model.ep_success_buffer = None
        else:
            model = model_class(
                "MultiInputPolicy",
                env,
                seed=run["seed"],
                device=run["device"],
                tensorboard_log=str(output / "tensorboard"),
                verbose=1,
                **algorithm_options,
            )
        model._pystk_algorithm = algorithm
        model._pystk_settings = settings
        model._pystk_environment = config["environment"]
        model._pystk_reward = config.get("reward")
        if args.tensorboard_run:
            path = append_tensorboard_run(model, args.tensorboard_run)
            print(f"[setup] Appending TensorBoard at step {model.num_timesteps}: {path}", flush=True)
        if args.warm_start:
            transfer_actor(model, resumed)
            callbacks.insert(0, FreezeSACActor(run.get("warm_start_actor_freeze_steps", 5000)))
            print(f"[setup] Actor transferred from {args.warm_start}; critics, optimizers, replay and entropy reset", flush=True)
        if algorithm == "sac" and args.resume:
            if args.replay_buffer:
                model.load_replay_buffer(args.replay_buffer)
                if (model.replay_buffer.observation_space != model.observation_space
                        or model.replay_buffer.action_space != model.action_space
                        or model.replay_buffer.n_envs != run["n_envs"]):
                    raise ValueError("Replay buffer spaces/worker count differ from this run")
                print(f"[setup] Restored {model.replay_buffer.size()} replay entries", flush=True)
            else:
                # Preserve optimizer/timestep state, but refill an empty buffer
                # before gradient updates. Historical steps must not skip warmup.
                model.learning_starts = model.num_timesteps + algorithm_options["learning_starts"]
                print("[setup] No replay buffer supplied; collecting fresh replay before updates", flush=True)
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
        if algorithm == "sac" and run.get("save_replay_buffer", False):
            model.save_replay_buffer(output / "replay_buffer.pkl")
    finally:
        env.close()
        if evaluation is not None:
            evaluation.close()


if __name__ == "__main__":
    main()
