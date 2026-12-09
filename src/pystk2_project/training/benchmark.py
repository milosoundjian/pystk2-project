"""Common per-track benchmark used by training and remote-run comparison."""

import sys
import numpy as np
from stable_baselines3.common.evaluation import evaluate_policy

from .tracks import resolve_tracks


def summarize_track(metrics, rewards, lengths):
    finished = np.array([m["finished"] for m in metrics], dtype=bool)
    normalized = [m["normalized_steps"] for m in metrics if m["finished"]]
    return {
        "finish_rate": float(finished.mean()),
        "mean_position": float(np.mean([m["final_position"] for m in metrics])),
        "mean_reward": float(np.mean(rewards)),
        "completion_steps": float(np.mean(np.asarray(lengths)[finished]))
        if finished.any()
        else None,
        "normalized_completion_steps": float(np.mean(normalized))
        if normalized
        else None,
        **{
            key: float(np.mean([m[key] for m in metrics]))
            for key in ("mean_speed", "throttle_brake_fraction", "rescue_count")
        },
    }


def aggregate_tracks(per_track):
    rows = list(per_track.values())
    completion = [
        row["normalized_completion_steps"]
        for row in rows
        if row["normalized_completion_steps"] is not None
    ]
    return {
        "finish_rate": float(np.mean([r["finish_rate"] for r in rows])),
        "mean_position": float(np.mean([r["mean_position"] for r in rows])),
        "normalized_completion_steps": float(np.mean(completion))
        if completion
        else None,
        "mean_reward": float(np.mean([r["mean_reward"] for r in rows])),
    }


def selection_score(summary):
    duration = summary["normalized_completion_steps"]
    return (
        summary["finish_rate"],
        -summary["mean_position"],
        -duration if duration is not None else -float("inf"),
    )


def evaluate_tracks(
    model, env, tracks, episodes_per_track, seed, callback=None, progress=False
):
    tracks = resolve_tracks(tracks, env.env_method("available_tracks")[0])
    per_track, all_metrics, all_rewards, all_lengths = {}, [], [], []
    for index, track in enumerate(tracks):
        env.env_method("set_track", track)
        env.seed(seed + index * 1000)
        metrics = []
        simulation_steps = 0
        if progress:
            print(
                f"[evaluation] Track {index + 1}/{len(tracks)}: {track}, "
                f"{episodes_per_track} episode(s)",
                file=sys.stderr,
                flush=True,
            )

        def record(local_vars, global_vars):
            nonlocal simulation_steps
            simulation_steps += 1
            if progress and simulation_steps % 500 == 0:
                print(
                    f"[evaluation] {track}: {simulation_steps} steps, "
                    f"{len(metrics)}/{episodes_per_track} episode(s) complete",
                    file=sys.stderr,
                    flush=True,
                )
            if local_vars["done"]:
                metrics.append(local_vars["info"]["race_metrics"])
                if progress:
                    print(
                        f"[evaluation] {track}: completed episode {len(metrics)}/"
                        f"{episodes_per_track}",
                        file=sys.stderr,
                        flush=True,
                    )
            if callback:
                callback(local_vars, global_vars)

        rewards, lengths = evaluate_policy(
            model,
            env,
            n_eval_episodes=episodes_per_track,
            deterministic=True,
            return_episode_rewards=True,
            callback=record,
        )
        per_track[track] = summarize_track(metrics, rewards, lengths)
        all_metrics.extend(metrics)
        all_rewards.extend(float(r) for r in rewards)
        all_lengths.extend(int(n) for n in lengths)
    return {
        "seed": seed,
        "episodes_per_track": episodes_per_track,
        "tracks": tracks,
        "per_track": per_track,
        "summary": aggregate_tracks(per_track),
        "race_metrics": all_metrics,
        "rewards": all_rewards,
        "lengths": all_lengths,
    }
