"""Benchmark copied run checkpoints and export the strongest candidate."""

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from .benchmark import selection_score
from .config import load_config
from .export import export_policy
from .normalization import stats_path

PERIODIC = re.compile(r"(?:ppo|sac)_(\d+)_steps\.zip$")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def discover_candidates(root, all_checkpoints=False):
    """Best/final policies plus latest periodic save per part, or all saves."""
    root = Path(root)
    candidates, latest = set(), {}
    for path in root.rglob("*.zip"):
        if "branch-points" in path.relative_to(root).parts:
            continue
        if path.name in ("best_model.zip", "final_model.zip"):
            candidates.add(path)
        match = PERIODIC.fullmatch(path.name)
        if match:
            if all_checkpoints:
                candidates.add(path)
            elif path.parent not in latest or int(match[1]) > latest[path.parent][0]:
                latest[path.parent] = (int(match[1]), path)
    candidates.update(path for _, path in latest.values())
    return sorted(candidates)


def snapshot_candidate(source, workspace):
    """Use a stable local copy and deduplicate by weights AND statistics."""
    source = Path(source)
    model_hash = digest(source)
    normalization_hash = (
        digest(stats_path(source)) if stats_path(source).is_file() else None
    )
    key = hashlib.sha256(f"{model_hash}:{normalization_hash}".encode()).hexdigest()
    folder = Path(workspace) / "candidates" / key
    checkpoint = folder / "model.zip"
    folder.mkdir(parents=True, exist_ok=True)
    if not checkpoint.exists():
        shutil.copy2(source, checkpoint)
    if normalization_hash is not None and not stats_path(checkpoint).exists():
        shutil.copy2(stats_path(source), stats_path(checkpoint))
    if digest(checkpoint) != model_hash or (
        normalization_hash is not None
        and digest(stats_path(checkpoint)) != normalization_hash
    ):
        raise ValueError(
            f"Checkpoint changed during copy or cached snapshot is damaged: {source}"
        )
    return {
        "id": key,
        "snapshot": str(checkpoint),
        "sources": [str(source)],
        "model_sha256": model_hash,
        "normalization_sha256": normalization_hash,
    }


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def stop_process_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def run_evaluation(command, log, timeout):
    # Isolate each candidate so one bad checkpoint or dead simulator worker does
    # not block selection forever. Stop its workers too on timeout/interruption.
    with Path(log).open("w") as stream:
        process = subprocess.Popen(
            command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            result = process.wait(timeout=timeout)
        except BaseException:
            stop_process_group(process)
            raise
    if result:
        stop_process_group(process)
        lines = Path(log).read_text(errors="replace").strip().splitlines()
        detail = lines[-1] if lines else "no evaluator output"
        raise RuntimeError(f"Evaluator exited with code {result}: {detail}; see {log}")


def selection_signature(config, episodes, seed, track):
    source = Path(__file__).parents[1]
    return hashlib.sha256(
        json.dumps(
            {
                "config_sha256": digest(config),
                "episodes": episodes,
                "seed": seed,
                "track": track,
                "python": sys.version,
                "sb3": version("stable-baselines3"),
                "pystk2": version("pystk2-gymnasium"),
                "pipeline_sha256": hashlib.sha256(
                    b"".join(p.read_bytes() for p in sorted(source.rglob("*.py")))
                ).hexdigest(),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", type=Path, default=Path("runs"), help="Root of copied remote runs"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/ppo/all-tracks.toml"),
        help="One common benchmark config for every reward variant",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=3,
        help="Validation episodes per track per candidate",
    )
    parser.add_argument("--seed", type=int, default=20042)
    parser.add_argument(
        "--track", help="Optional single-track test; omit for all-track selection"
    )
    parser.add_argument(
        "--all-checkpoints",
        action="store_true",
        help="Also evaluate every historical periodic checkpoint",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List candidate paths without racing or writing files",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("reports/policy-selection"),
        help="Cached snapshots, logs, scores and leaderboard; reruns reuse valid reports",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dist/submission"),
        help="Flat inference-only export",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=900,
        help="Maximum evaluation seconds per candidate",
    )
    args = parser.parse_args()
    if args.episodes < 1 or args.timeout < 1:
        parser.error("--episodes and --timeout must be positive")
    if not args.runs.is_dir():
        parser.error(f"Runs directory does not exist: {args.runs}")
    paths = discover_candidates(args.runs, args.all_checkpoints)
    if not paths:
        parser.error("No best, final or periodic SB3 checkpoints found")
    if args.list:
        for path in paths:
            print(path)
        print(f"{len(paths)} candidate paths (before duplicate removal)")
        return
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}; choose another --output")
    load_config(args.config)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    signature = selection_signature(args.config, args.episodes, args.seed, args.track)
    benchmark_config = args.work_dir / f"benchmark-{signature}.toml"
    if not benchmark_config.exists():
        shutil.copy2(args.config, benchmark_config)
    candidates, failed = {}, []
    for path in paths:
        try:
            candidate = snapshot_candidate(path, args.work_dir)
            key = candidate["id"]
            if key in candidates:
                candidates[key]["sources"].append(str(path))
            else:
                candidates[key] = candidate
        except Exception as error:
            failed.append({"source": str(path), "error": str(error)})
    completed = []
    atomic_json(
        args.work_dir / "leaderboard.json",
        {
            "selection_signature": signature,
            "evaluated": [],
            "failed": failed,
        },
    )
    for index, candidate in enumerate(candidates.values(), 1):
        key = candidate["id"]
        folder = Path(candidate["snapshot"]).parent
        report = folder / f"evaluation-{signature}.json"
        log = folder / f"evaluation-{signature}.log"
        print(
            f"[{index}/{len(candidates)}] {candidate['sources'][0]}\n  log: {log}",
            flush=True,
        )
        try:
            data = None
            if report.is_file():
                try:
                    cached = json.loads(report.read_text())
                    if (
                        cached.get("selection_signature") == signature
                        and cached.get("model_sha256") == candidate["model_sha256"]
                        and cached.get("normalization_sha256")
                        == candidate["normalization_sha256"]
                    ):
                        data = cached
                except (ValueError, OSError):
                    pass
            if data is None:
                command = [
                    sys.executable,
                    "-u",
                    "-m",
                    "pystk2_project.training.evaluate",
                    "--model",
                    candidate["snapshot"],
                    "--config",
                    str(benchmark_config),
                    "--split",
                    "validation",
                    "--episodes",
                    str(args.episodes),
                    "--seed",
                    str(args.seed),
                    "--output",
                    str(report),
                ]
                if args.track:
                    command.extend(["--track", args.track])
                run_evaluation(command, log, args.timeout)
                data = json.loads(report.read_text())
                data["selection_signature"] = signature
                atomic_json(report, data)
            row = {
                **candidate,
                "report": str(report),
                "summary": data["summary"],
                "timesteps": data["model_timesteps"],
            }
            completed.append(row)
            print(
                f"  finish={data['summary']['finish_rate']:.1%}, "
                f"position={data['summary']['mean_position']:.2f}",
                flush=True,
            )
        except Exception as error:
            failed.append({**candidate, "error": str(error), "log": str(log)})
            print(f"  SKIPPED: {error}", file=sys.stderr, flush=True)
        completed.sort(key=lambda row: selection_score(row["summary"]), reverse=True)
        atomic_json(
            args.work_dir / "leaderboard.json",
            {
                "selection_signature": signature,
                "evaluated": completed,
                "failed": failed,
            },
        )
    if not completed:
        raise SystemExit(f"No candidate evaluated successfully; see {args.work_dir}")
    winner = completed[0]
    export_policy(winner["snapshot"], args.output)
    atomic_json(
        args.work_dir / "winner.json",
        {
            **winner,
            "export": str(args.output),
            "selection_signature": signature,
            "benchmark_config": str(benchmark_config),
            "seed": args.seed,
            "episodes_per_track": args.episodes,
            "track_override": args.track,
            "selected_at": datetime.now().astimezone().isoformat(),
        },
    )
    print(
        f"\nWinner: {winner['sources'][0]}\nScores: {winner['summary']}\n"
        f"Submission exported to: {args.output}\n"
        f"Selection details: {args.work_dir / 'winner.json'}\n"
        f"Next: uv run scripts/check_submission.py {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
