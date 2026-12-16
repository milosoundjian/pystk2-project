"""Episode-level racing diagnostics and checkpoint companion files."""

import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import sync_envs_normalization
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    EvalCallback,
)

from .normalization import save_stats
from .benchmark import evaluate_tracks, selection_score


class RaceMetrics(gym.Wrapper):
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.steps = self.stuck_steps = self.max_stuck_steps = 0
        self.last_distance = None
        self.progress = 0.0
        self.time_cost_sum = 0.0
        self.speed_sum = self.throttle_brake = 0
        self.velocity_slice = None
        try:
            flattener = self.env.get_wrapper_attr("observation_flattener")
            index = flattener.continuous_keys.index("velocity")
            self.velocity_slice = slice(
                int(flattener.indices[index]), int(flattener.indices[index + 1])
            )
        except AttributeError:
            pass
        self.action_keys = (
            self.env.get_wrapper_attr("action_flattener").discrete_keys
            if isinstance(self.action_space, gym.spaces.Dict)
            else None
        )
        self.controls = dict.fromkeys(("brake", "drift", "fire", "nitro", "rescue"), 0)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.steps += 1
        self.time_cost_sum += float(info.get("time_cost", 0.0))
        distance = float(info.get("distance", 0.0))
        if self.last_distance is not None:
            delta = distance - self.last_distance
            self.progress += delta
            self.stuck_steps = self.stuck_steps + 1 if delta < 0.01 else 0
        self.last_distance = distance
        self.max_stuck_steps = max(self.max_stuck_steps, self.stuck_steps)
        if self.velocity_slice is not None:
            self.speed_sum += float(
                np.linalg.norm(obs["continuous"][self.velocity_slice])
            )
        if isinstance(action, dict):
            buttons = dict(zip(self.action_keys, action["discrete"]))
            throttle = action["continuous"][0]
            self.throttle_brake += int(throttle > 0 and buttons["brake"] != 0)
            for key in self.controls:
                self.controls[key] += int(buttons[key] != 0)
        else:
            self.throttle_brake += int(
                action[0] > 0 and len(action) == 7 and action[1] != 0
            )
            if len(action) == 7:
                for i, key in enumerate(self.controls, start=1):
                    self.controls[key] += int(action[i] != 0)
        if terminated or truncated:
            info = dict(info)
            info["race_metrics"] = {
                "track": getattr(self.unwrapped, "current_track", "unknown"),
                "normalized_steps": self.steps
                / max(float(self.unwrapped.track.length) * self.unwrapped.laps, 1.0),
                "progress": self.progress,
                "finished": float(terminated),
                "position": float(info.get("position", 0)),
                "final_position": float(info.get("position", 0)),
                "max_stuck_steps": self.max_stuck_steps,
                "rescue_count": self.controls["rescue"],
                "episode_steps": self.steps,
                "mean_speed": self.speed_sum / self.steps,
                "mean_time_cost": self.time_cost_sum / self.steps,
                "throttle_brake_fraction": self.throttle_brake / self.steps,
                **{
                    f"{key}_fraction": count / self.steps
                    for key, count in self.controls.items()
                },
            }
        return obs, reward, terminated, truncated, info


class LogRaceMetrics(BaseCallback):
    def __init__(self):
        super().__init__()
        self.track_episodes = {}
        self.track_steps = {}

    def _on_step(self):
        for info in self.locals.get("infos", []):
            metrics = info.get("race_metrics", {})
            track = metrics.get("track")
            if track:
                self.track_episodes[track] = self.track_episodes.get(track, 0) + 1
                self.track_steps[track] = (
                    self.track_steps.get(track, 0) + metrics["episode_steps"]
                )
                self.logger.record(
                    f"coverage/train/{track}/episodes",
                    self.track_episodes[track],
                    exclude=("stdout", "log"),
                )
                self.logger.record(
                    f"coverage/train/{track}/steps",
                    self.track_steps[track],
                    exclude=("stdout", "log"),
                )
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    self.logger.record_mean(f"race/{key}", value)
                    if track:
                        self.logger.record_mean(
                            f"tracks/train/{track}/{key}",
                            value,
                            exclude=("stdout", "log"),
                        )
        return True


class PairedCheckpoint(CheckpointCallback):
    def _on_step(self):
        result = super()._on_step()
        if self.n_calls % self.save_freq == 0:
            save_stats(self.training_env, self._checkpoint_path(extension="zip"))
        return result


class SaveBestStats(BaseCallback):
    def __init__(self, path):
        super().__init__()
        self.path = path

    def _on_step(self):
        save_stats(self.training_env, self.path)
        return True


def race_score(metrics, lengths):
    """Lexicographic ranking: finish rate, position, then finished-episode length."""
    finished = np.array([m["finished"] for m in metrics], dtype=bool)
    position = np.mean([m["final_position"] for m in metrics])
    completion_steps = (
        float(np.mean(np.asarray(lengths)[finished]))
        if finished.any()
        else float("inf")
    )
    return (float(finished.mean()), -float(position), -completion_steps)


class RaceEvalCallback(EvalCallback):
    """Evaluate on fixed seeds and select checkpoints by race performance."""

    def __init__(
        self,
        *args,
        evaluation_seed=10042,
        tracks=None,
        episodes_per_track=None,
        evaluate_at_start=True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.evaluate_at_start = evaluate_at_start
        self.evaluation_seed = evaluation_seed
        self.tracks = tracks
        self.episodes_per_track = episodes_per_track
        self.best_race_score = None
        self.race_results = []
        self.race_history = []

    def _log_success_callback(self, locals_, globals_):
        super()._log_success_callback(locals_, globals_)
        if locals_["done"]:
            metrics = locals_["info"].get("race_metrics", {})
            if "final_position" in metrics:
                self.race_results.append(metrics)
                self.logger.record_mean(
                    "eval/final_position", metrics["final_position"]
                )
                self.logger.record_mean("eval/finish_rate", metrics["finished"])
                for key in ("mean_speed", "throttle_brake_fraction", "rescue_count"):
                    if key in metrics:
                        self.logger.record_mean(f"eval/{key}", metrics[key])

    def _on_training_start(self):
        # Include the starting/resumed policy, so fine-tuning cannot silently
        # discard a stronger starting checkpoint.
        if self.evaluate_at_start:
            self._evaluate_races()

    def _on_step(self):
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            self._evaluate_races()
        return True

    def _evaluate_races(self):
        if self.model.get_vec_normalize_env() is not None:
            sync_envs_normalization(self.training_env, self.eval_env)
        tracks = self.tracks or self.eval_env.env_method("available_tracks")[0]
        if tracks == "all":
            tracks = self.eval_env.env_method("available_tracks")[0]
        result = evaluate_tracks(
            self.model,
            self.eval_env,
            tracks,
            self.episodes_per_track or self.n_eval_episodes,
            self.evaluation_seed,
            progress=self.verbose > 0,
        )
        self.race_results = result["race_metrics"]
        rewards, lengths = result["rewards"], result["lengths"]
        score = selection_score(result["summary"])
        for track, row in result["per_track"].items():
            for key, value in row.items():
                if value is not None:
                    self.logger.record(
                        f"tracks/eval/{track}/{key}", value, exclude=("stdout", "log")
                    )
        self.logger.record("eval/final_position", result["summary"]["mean_position"])
        self.logger.record("eval/finish_rate", result["summary"]["finish_rate"])
        if self.log_path:
            Path(self.log_path).with_name(
                f"benchmark_{self.num_timesteps}.json"
            ).write_text(json.dumps(result, indent=2) + "\n")
        self.evaluations_timesteps.append(self.num_timesteps)
        self.evaluations_results.append(rewards)
        self.evaluations_length.append(lengths)
        self.race_history.append(self.race_results.copy())
        if self.log_path:
            np.savez(
                self.log_path,
                timesteps=self.evaluations_timesteps,
                results=self.evaluations_results,
                ep_lengths=self.evaluations_length,
                final_positions=[
                    [m["final_position"] for m in row] for row in self.race_history
                ],
                finished=[[m["finished"] for m in row] for row in self.race_history],
            )
        self.last_mean_reward = float(np.mean(rewards))
        self.logger.record("eval/mean_reward", self.last_mean_reward)
        self.logger.record("eval/mean_ep_length", float(np.mean(lengths)))
        if np.isfinite(score[2]):
            self.logger.record("eval/normalized_completion_steps", -score[2])
        if self.best_race_score is None or score > self.best_race_score:
            self.best_race_score = score
            if self.best_model_save_path:
                path = Path(self.best_model_save_path) / "best_model.zip"
                self.model.save(path)
                save_stats(self.training_env, path)
                path.with_name("selection.json").write_text(
                    json.dumps(
                        {
                            "timesteps": self.num_timesteps,
                            "finish_rate": score[0],
                            "mean_position": -score[1],
                            "normalized_completion_steps": -score[2]
                            if np.isfinite(score[2])
                            else None,
                            "tracks": tracks,
                            "episodes_per_track": self.episodes_per_track
                            or self.n_eval_episodes,
                            "evaluation_seed": self.evaluation_seed,
                        },
                        indent=2,
                    )
                    + "\n"
                )
        self.logger.record(
            "time/total_timesteps", self.num_timesteps, exclude="tensorboard"
        )
        self.logger.dump(self.num_timesteps)
        if self.verbose:
            print(
                f"Evaluation at {self.num_timesteps}: finish rate={score[0]:.0%}, "
                f"position={-score[1]:.2f}, steps/distance={-score[2]:.3f}, "
                f"reward={self.last_mean_reward:.1f}"
            )
