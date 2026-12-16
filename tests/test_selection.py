"""Checkpoint discovery, stable snapshots, and cached policy selection."""

import json
import io
from contextlib import redirect_stdout, redirect_stderr
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pystk2_project.training.select_best import (
    digest,
    discover_candidates,
    main,
    snapshot_candidate,
)


class SelectionTests(unittest.TestCase):
    def test_discovers_best_final_latest_and_optionally_all(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [
                root / name
                for name in (
                    "run/part-1/best/best_model.zip",
                    "run/part-1/final_model.zip",
                    "run/part-1/checkpoints/ppo_999_steps.zip",
                    "run/part-1/checkpoints/ppo_1000_steps.zip",
                    "run/branch-points/point/best_model.zip",
                )
            ]
            for path in paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"policy")
            selected = discover_candidates(root)
            self.assertEqual(set(selected), {paths[0], paths[1], paths[3]})
            self.assertEqual(len(discover_candidates(root, all_checkpoints=True)), 4)

    def test_snapshot_identity_includes_normalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = root / "a.zip", root / "b.zip"
            for path in (a, b):
                path.write_bytes(b"same weights")
                path.with_suffix(".normalization.npz").write_bytes(b"same stats")
            first = snapshot_candidate(a, root / "work")
            self.assertEqual(first["id"], snapshot_candidate(b, root / "work")["id"])
            b.with_suffix(".normalization.npz").write_bytes(b"different stats")
            self.assertNotEqual(first["id"], snapshot_candidate(b, root / "work")["id"])
            a.write_bytes(b"later weights")
            self.assertEqual(Path(first["snapshot"]).read_bytes(), b"same weights")

    def test_selects_by_racing_metrics_skips_failures_and_reuses_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = root / "runs"
            for name in ("first", "second", "broken"):
                folder = runs / name
                folder.mkdir(parents=True)
                (folder / "final_model.zip").write_text(name)
            work = root / "work"
            output = root / "submission"

            def evaluate(command, log, timeout):
                model = Path(command[command.index("--model") + 1])
                report = Path(command[command.index("--output") + 1])
                label = model.read_text()
                if label == "broken":
                    raise RuntimeError("invalid checkpoint")
                report.write_text(
                    json.dumps(
                        {
                            "summary": {
                                "finish_rate": 1.0 if label == "second" else 0.8,
                                "mean_position": 3.0,
                                "normalized_completion_steps": 0.5,
                                "mean_reward": 1.0 if label == "second" else 10000.0,
                            },
                            "model_timesteps": 1000,
                            "model_sha256": digest(model),
                            "normalization_sha256": None,
                        }
                    )
                )

            argv = [
                "select",
                "--runs",
                str(runs),
                "--work-dir",
                str(work),
                "--output",
                str(output),
            ]
            with (
                patch("sys.argv", argv),
                patch(
                    "pystk2_project.training.select_best.run_evaluation",
                    side_effect=evaluate,
                ),
                patch("pystk2_project.training.select_best.export_policy") as export,
            ):
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    main()
                winner = json.loads((work / "winner.json").read_text())
                self.assertEqual(Path(winner["snapshot"]).read_text(), "second")
                self.assertEqual(
                    len(json.loads((work / "leaderboard.json").read_text())["failed"]),
                    1,
                )
                export.assert_called_once_with(winner["snapshot"], output)
            (runs / "broken/final_model.zip").unlink()
            with (
                patch("sys.argv", argv),
                patch(
                    "pystk2_project.training.select_best.run_evaluation"
                ) as evaluator,
                patch("pystk2_project.training.select_best.export_policy"),
            ):
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    main()
                evaluator.assert_not_called()


if __name__ == "__main__":
    unittest.main()
