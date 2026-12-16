"""Export only inference files into a flat submission directory."""

import argparse
import shutil
from pathlib import Path

from ..actors import load_sb3_model

from .normalization import stats_path


def export_policy(model_path, output):
    """Export a checkpoint and its matching inference artifacts; never overwrite."""
    model_path, output = Path(model_path), Path(output)
    # Validate before creating an output directory. Never overwrite an export.
    model = load_sb3_model(model_path, device="cpu")
    settings = getattr(model, "_pystk_settings", {})
    if settings.get("normalize", False) and not stats_path(model_path).is_file():
        raise FileNotFoundError(
            f"Missing normalization companion: {stats_path(model_path)}"
        )
    output.mkdir(parents=True, exist_ok=False)
    # The local race loader needs a package marker for relative imports.
    # Submission collection excludes it; the platform shim creates its own package.
    (output / "__init__.py").write_text('"""Exported race policy."""\n')
    source = Path(__file__).resolve().parents[1]
    for name in ("agent.py", "pystk_actor.py", "actors.py", "observations.py"):
        shutil.copy2(source / name, output / name)
    if (settings.get("safeguards") or {}).get("enabled", False):
        shutil.copy2(source / "safeguards.py", output / "safeguards.py")
    participant = output / "pystk_actor.py"
    participant.write_text(
        participant.read_text()
        .replace(
            "driving_only = False",
            f"driving_only = {settings.get('driving_only', False)!r}",
        )
        .replace(
            "disable_rescue = True",
            f"disable_rescue = {settings.get('disable_rescue', False)!r}",
        )
        .replace(
            'action_mode = "multidiscrete"',
            f"action_mode = {settings.get('action_mode', 'multidiscrete')!r}",
        )
        .replace(
            'env_name = "supertuxkart/flattened_multidiscrete-v0"',
            'env_name = "supertuxkart/flattened-v0"'
            if settings.get("action_mode") in ("continuous", "continuous_racing")
            else 'env_name = "supertuxkart/flattened_multidiscrete-v0"',
        )
        .replace("recovery = None", f"recovery = {settings.get('recovery')!r}")
        .replace("history_steps = 0", f"history_steps = {settings.get('history_steps', 0)!r}")
        .replace("safeguards = None", f"safeguards = {settings.get('safeguards')!r}")
        .replace("exclude_observation_fields = ()", f"exclude_observation_fields = {settings.get('exclude_observation_fields', ())!r}")
        .replace('player_name = "PPO"', f'player_name = {getattr(model, "_pystk_algorithm", "ppo").upper()!r}')
    )
    if settings.get("normalize", False):
        shutil.copy2(stats_path(model_path), output / "normalization.npz")
    # Keep the platform's conventional filename; contents are an SB3 ZIP archive.
    with (output / "pystk_actor.pth").open("wb") as stream:
        model.save(stream)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("dist/submission"))
    args = parser.parse_args()
    output = export_policy(args.model, args.output)
    print(f"Exported to {output}. Run the submission checker before uploading.")


if __name__ == "__main__":
    main()
