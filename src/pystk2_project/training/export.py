"""Export only inference files into a flat submission directory."""

import argparse
import shutil
from pathlib import Path

from stable_baselines3 import PPO

from .normalization import stats_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("dist/submission"))
    args = parser.parse_args()
    # Validate before creating an output directory. Never overwrite an export.
    model = PPO.load(args.model, device="cpu")
    settings = getattr(model, "_pystk_settings", {})
    if settings.get("normalize", False) and not stats_path(args.model).is_file():
        raise FileNotFoundError(
            f"Missing normalization companion: {stats_path(args.model)}"
        )
    args.output.mkdir(parents=True, exist_ok=False)
    # The local race loader needs a package marker for relative imports.
    # Submission collection excludes it; the platform shim creates its own package.
    (args.output / "__init__.py").write_text('"""Exported race policy."""\n')
    source = Path(__file__).resolve().parents[1]
    for name in ("agent.py", "pystk_actor.py", "actors.py", "observations.py"):
        shutil.copy2(source / name, args.output / name)
    participant = args.output / "pystk_actor.py"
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
        .replace("recovery = None", f"recovery = {settings.get('recovery')!r}")
    )
    if settings.get("normalize", False):
        shutil.copy2(stats_path(args.model), args.output / "normalization.npz")
    # Keep the platform's conventional filename; contents are an SB3 ZIP archive.
    with (args.output / "pystk_actor.pth").open("wb") as stream:
        model.save(stream)
    print(f"Exported to {args.output}. Run the submission checker before uploading.")


if __name__ == "__main__":
    main()
