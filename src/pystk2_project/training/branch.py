"""Freeze a source checkpoint so reward branches start from identical artifacts."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from stable_baselines3 import PPO

from .normalization import stats_path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_branch(source, point="position-cost-v1", steps=None):
    source = Path(source)
    if steps is not None and steps < 1:
        raise ValueError("Branch checkpoint steps must be positive")
    if not point or any(
        c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
        for c in point
    ):
        raise ValueError("Invalid branch-point name")
    destination = source / "branch-points" / point
    manifest = destination / "manifest.json"
    if manifest.exists():
        info = json.loads(manifest.read_text())
        checkpoint = destination / "model.zip"
        if steps is not None and info["timesteps"] != steps:
            raise ValueError(
                "Frozen branch point has a different step count; choose another point name"
            )
        if digest(checkpoint) != info["model_sha256"]:
            raise ValueError("Frozen checkpoint was modified")
        if (
            info["normalization_sha256"] is not None
            and digest(stats_path(checkpoint)) != info["normalization_sha256"]
        ):
            raise ValueError("Frozen normalization statistics were modified")
        return checkpoint
    parts = sorted(
        (p for p in source.glob("part-*") if p.is_dir() and p.name[5:].isdigit()),
        key=lambda p: int(p.name[5:]),
        reverse=True,
    )
    if not parts:
        raise ValueError(f"No source training parts under {source}")
    if steps is not None:
        candidates = [p / "checkpoints" / f"ppo_{steps}_steps.zip" for p in parts]
        checkpoint = next((p for p in candidates if p.is_file()), None)
        if checkpoint is None:
            raise ValueError(f"No periodic checkpoint at exactly {steps} steps")
    else:
        checkpoint = parts[0] / "final_model.zip"
        if not checkpoint.is_file():
            candidates = list((parts[0] / "checkpoints").glob("ppo_*_steps.zip"))
            candidates = [p for p in candidates if p.stem[4:-6].isdigit()]
            checkpoint = max(candidates, key=lambda p: int(p.stem[4:-6]), default=None)
        if checkpoint is None:
            raise ValueError("Latest source part has no final or periodic checkpoint")
    model = PPO.load(checkpoint, device="cpu")
    if steps is not None and model.num_timesteps != steps:
        raise ValueError("Checkpoint step counter does not match the requested step")
    normalized = getattr(model, "_pystk_settings", {}).get("normalize", False)
    if normalized and not stats_path(checkpoint).is_file():
        raise FileNotFoundError(
            f"Missing normalization companion: {stats_path(checkpoint)}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".branch-", dir=destination.parent))
    try:
        shutil.copy2(checkpoint, staging / "model.zip")
        if normalized:
            shutil.copy2(stats_path(checkpoint), stats_path(staging / "model.zip"))
        info = {
            "source": str(checkpoint),
            "timesteps": model.num_timesteps,
            "model_sha256": digest(staging / "model.zip"),
            "normalization_sha256": digest(stats_path(staging / "model.zip"))
            if normalized
            else None,
        }
        (staging / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
        try:
            staging.rename(destination)
        except OSError:
            if not manifest.exists():
                raise
            return prepare_branch(source, point, steps)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination / "model.zip"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--point", default="position-cost-v1")
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    print(prepare_branch(args.source, args.point, args.steps))


if __name__ == "__main__":
    main()
