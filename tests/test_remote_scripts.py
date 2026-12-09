"""Test launch wiring without SSH connections or real tmux sessions."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class RemoteScriptTests(unittest.TestCase):
    def test_worker_mirrors_output_and_preserves_failure_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "worker.log"
            status = Path(tmp) / "worker.exit"
            result = subprocess.run(
                [
                    "bash",
                    str(ROOT / "remote_scripts/run_experiment.sh"),
                    "--execute",
                    str(log),
                    str(status),
                    "/bin/sh",
                    "-c",
                    "echo training-output; echo training-error >&2; exit 7",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 7)
            self.assertIn("training-output", result.stdout)
            self.assertIn("training-error", result.stdout)
            self.assertIn("training-output", log.read_text())
            self.assertEqual(status.read_text().strip(), "7")

    def test_all_shell_scripts_parse(self):
        for path in (ROOT / "remote_scripts").glob("*.sh"):
            with self.subTest(script=path.name):
                subprocess.run(["bash", "-n", str(path)], check=True)

    def test_dry_run_matches_configured_jobs(self):
        result = subprocess.run(
            ["bash", "remote_scripts/launch_remote.sh", "--dry-run"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        counts = subprocess.check_output(
            [
                "bash",
                "-c",
                'source "$1"; printf "%s %s" "${#machines[@]}" "${#learning_rates[@]}"',
                "bash",
                str(ROOT / "remote_scripts/remote_config.sh"),
            ],
            text=True,
        ).split()
        self.assertEqual(
            result.stdout.count("additional steps, all tracks"), int(counts[0])
        )
        self.assertEqual(counts[0], counts[1])
        self.assertNotIn("rlpd", result.stdout.lower())

    def test_launch_round_trip_handles_spaces_and_shell_metacharacters(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            project = folder / "project's $literal directory"
            shutil.copytree(ROOT / "remote_scripts", project / "remote_scripts")
            tools = folder / "bin"
            tools.mkdir()
            config = folder / "config.sh"
            config.write_text(
                'remote_project_dir="${TEST_REMOTE_PROJECT}"\n'
                'experiment_name="test-sweep"\n'
                'config_file="configs/ppo-all-tracks.toml"\n'
                'bootstrap_checkpoint=""\n'
                'total_timesteps=16\nn_envs=1\nremote_python="${TEST_PYTHON}"\n'
                'machines=("fake-host")\nseeds=(42)\nlearning_rates=(0.0002)\n'
            )
            scripts = {
                "ssh": '#!/usr/bin/env bash\nexec /bin/sh -c "${@: -1}"\n',
                "tmux": "#!/usr/bin/env bash\n"
                'if [[ "$1" == has-session ]]; then exit 1; fi\n'
                'if [[ "$1" == new-session ]]; then exec /bin/sh -c "${@: -1}"; fi\n'
                "exit 1\n",
                "python": f"#!{sys.executable}\n"
                "import os,sys,json\nfrom pathlib import Path\n"
                'if sys.argv[1] == "-":\n'
                "    sys.stdin.read()\n"
                "else:\n"
                '    open(os.environ["TEST_ARGS"], "w").write(json.dumps(sys.argv[1:]))\n'
                '    print("TRAINING_STARTED", flush=True)\n'
                '    output = Path(sys.argv[sys.argv.index("--run-dir") + 1])\n'
                "    output.mkdir(parents=True)\n"
                '    (output / "final_model.zip").write_bytes(b"mock checkpoint")\n',
            }
            for name, content in scripts.items():
                path = tools / name
                path.write_text(content)
                path.chmod(0o755)
            args_file = folder / "args.json"
            env = {
                **os.environ,
                "PATH": str(tools) + os.pathsep + os.environ["PATH"],
                "PYSTK_REMOTE_CONFIG": str(config),
                "TEST_REMOTE_PROJECT": str(project),
                "TEST_PYTHON": str(tools / "python"),
                "TEST_ARGS": str(args_file),
            }
            result = subprocess.run(
                ["bash", str(project / "remote_scripts/launch_remote.sh")],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("TRAINING_STARTED", result.stdout)
            args = json.loads(args_file.read_text())
            self.assertEqual(args[:3], ["-u", "-m", "pystk2_project.training"])
            self.assertEqual(args[args.index("--seed") + 1], "42")
            self.assertEqual(args[args.index("--learning-rate") + 1], "0.0002")
            self.assertEqual(
                args[args.index("--run-dir") + 1],
                str(project / "runs/test-sweep-lr0p0002-seed42/part-1"),
            )
            self.assertNotIn("--resume", args)
            status = project / "runs/remote_logs/test-sweep-lr0p0002-seed42-part1.exit"
            self.assertEqual(status.read_text().strip(), "0")
            duplicate = subprocess.run(
                ["bash", str(project / "remote_scripts/launch_remote.sh")],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(duplicate.returncode, 0)
            continued = subprocess.run(
                ["bash", str(project / "remote_scripts/continue_remote.sh"), "500000"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                continued.returncode, 0, continued.stdout + continued.stderr
            )
            args = json.loads(args_file.read_text())
            previous = (
                project / "runs/test-sweep-lr0p0002-seed42/part-1/final_model.zip"
            )
            self.assertEqual(args[args.index("--resume") + 1], str(previous))
            self.assertEqual(args[args.index("--timesteps") + 1], "500000")
            self.assertTrue(args[args.index("--run-dir") + 1].endswith("/part-2"))
            # If the most recent part was interrupted, choose the numerically
            # latest periodic checkpoint, never an older part's final model.
            part2 = project / "runs/test-sweep-lr0p0002-seed42/part-2"
            (part2 / "final_model.zip").unlink()
            (part2 / "checkpoints").mkdir()
            for steps in (999, 1000):
                (part2 / "checkpoints" / f"ppo_{steps}_steps.zip").write_bytes(
                    b"checkpoint"
                )
            continued = subprocess.run(
                ["bash", str(project / "remote_scripts/continue_remote.sh"), "100000"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                continued.returncode, 0, continued.stdout + continued.stderr
            )
            args = json.loads(args_file.read_text())
            self.assertTrue(
                args[args.index("--resume") + 1].endswith("ppo_1000_steps.zip")
            )
            self.assertTrue(args[args.index("--run-dir") + 1].endswith("/part-3"))

    def test_invalid_sweep_stops_before_ssh(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.sh"
            config.write_text(
                "experiment_name=test\nmachines=(host1 host2)\n"
                "seeds=(1)\nlearning_rates=(0.0001 0.0002)\n"
            )
            result = subprocess.run(
                ["bash", "remote_scripts/launch_remote.sh", "--dry-run"],
                cwd=ROOT,
                env={**os.environ, "PYSTK_REMOTE_CONFIG": str(config)},
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("one seed and learning rate", result.stderr)


if __name__ == "__main__":
    unittest.main()
