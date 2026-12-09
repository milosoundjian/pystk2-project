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
    def test_continuous_sweep_is_fresh_and_has_three_rewards_four_seeds(self):
        import re
        result = subprocess.run(["bash", "remote_scripts/launch_continuous_sweep.sh", "--dry-run"],
                                cwd=ROOT, capture_output=True, text=True, check=True,
                                env={**os.environ, "PYSTK_BOOTSTRAP_CHECKPOINT": "/must-not-resume.zip"})
        plan = [line for line in result.stdout.splitlines() if "additional steps; source" in line]
        self.assertEqual(len(plan), 12)
        variants = {}
        for line in plan:
            match = re.search(r"continuous-rewards-v1-(original|control|position)-lr0p0002-seed([1-4])", line)
            self.assertIsNotNone(match, line)
            variant, seed = match.groups()
            variants.setdefault(variant, set()).add(seed)
            self.assertIn("1500000", line)
            self.assertIn("fresh random policy", line)
        self.assertEqual(variants, {v: {"1", "2", "3", "4"} for v in ("original", "control", "position")})
        self.assertEqual(result.stdout.count("--fresh"), 12)
        self.assertNotIn("--fork-from", result.stdout)
        self.assertNotIn("--resume", result.stdout)
        continuation = subprocess.run(["bash", "remote_scripts/launch_continuous_sweep.sh", "--continue", "--timesteps", "3000000", "--dry-run"],
                                      cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(continuation.stdout.count("--continue"), 12)
        self.assertNotIn("--fresh", continuation.stdout)
        worker = subprocess.run(["bash", "remote_scripts/run_experiment.sh", "1", "0.0002", "--fresh", "--dry-run"],
                                cwd=ROOT, capture_output=True, text=True, check=True,
                                env={**os.environ, "PYSTK_BOOTSTRAP_CHECKPOINT": "/must-not-resume.zip"})
        self.assertNotIn("--resume", worker.stdout)


    def test_stop_resolves_session_to_pane_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            tmux = folder / "tmux"
            calls = folder / "calls"
            tmux.write_text('#!/usr/bin/env bash\n'
                            'printf "%s\\n" "$*" >> "$TEST_TMUX_CALLS"\n'
                            'case "$1" in\n'
                            'list-sessions) echo sample-lr0p0002-seed1-part1 ;;\n'
                            'list-panes) printf "%%12\\n%%13\\n" ;;\n'
                            'send-keys) [[ "$3" == %12 || "$3" == %13 ]] ;;\n'
                            '*) exit 1 ;;\nesac\n')
            tmux.chmod(0o755)
            result = subprocess.run([
                "bash", "remote_scripts/run_experiment.sh", "--stop", "sample-lr0p0002-seed1"
            ], cwd=ROOT, env={**os.environ, "PATH": str(folder) + os.pathsep + os.environ["PATH"],
                              "TEST_TMUX_CALLS": str(calls)}, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("send-keys -t %12 C-c", calls.read_text())
            self.assertIn("send-keys -t %13 C-c", calls.read_text())
            self.assertNotIn("send-keys -t =", calls.read_text())


    def test_reward_sweep_does_not_launch_when_preflight_or_freeze_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ssh = folder / "ssh"
            calls = folder / "calls"
            ssh.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$TEST_SSH_CALLS"\n'
                           'if [[ "${FAIL_FREEZE:-}" == yes && "$*" == *--check-stopped* ]]; then exit 0; fi\n'
                           'exit 1\n')
            ssh.chmod(0o755)
            env = {**os.environ, "PATH": str(folder) + os.pathsep + os.environ["PATH"],
                   "TEST_SSH_CALLS": str(calls)}
            for freeze in ("no", "yes"):
                calls.write_text("")
                result = subprocess.run(["bash", "remote_scripts/launch_reward_sweep.sh"],
                                        cwd=ROOT, env={**env, "FAIL_FREEZE": freeze},
                                        capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("--fork-from", calls.read_text())
                self.assertIn("no new jobs launched", result.stderr)
                if freeze == "yes":
                    self.assertIn("training.branch", calls.read_text())


    def test_reward_sweep_has_three_variants_and_four_matched_seeds(self):
        import re
        result = subprocess.run(["bash", "remote_scripts/launch_reward_sweep.sh", "--dry-run"],
                                cwd=ROOT, capture_output=True, text=True, check=True)
        plan = [line for line in result.stdout.splitlines() if "additional steps; source" in line]
        self.assertEqual(len(plan), 12)
        matched = {}
        for line in plan:
            match = re.search(r"reward-ablation-v1-(control|mild|strong)-lr0p0002-seed([1-4])", line)
            self.assertIsNotNone(match, line)
            variant, seed = match.groups()
            self.assertIn(f"source all-tracks-v1-lr0p0002-seed{seed}", line)
            matched.setdefault(seed, set()).add(variant)
        self.assertEqual(matched, {str(seed): {"control", "mild", "strong"} for seed in range(1, 5)})
        self.assertIn("ppo-all-tracks-position-cost-mild.toml", result.stdout)
        continuing = subprocess.run(["bash", "remote_scripts/launch_reward_sweep.sh", "--continue", "--dry-run"],
                                    cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertNotIn("--fork-from", continuing.stdout)
        self.assertIn("--continue", continuing.stdout)


    def test_reward_branch_dry_run_uses_separate_destination_and_config(self):
        for branch in ("control", "position-cost"):
            result = subprocess.run([
                "bash", "remote_scripts/continue_remote.sh", "500000",
                "--branch", branch, "--checkpoint-steps", "750000", "--dry-run",
            ], cwd=ROOT, capture_output=True, text=True, check=True)
            self.assertIn("--fork-from", result.stdout)
            self.assertIn("--checkpoint-steps", result.stdout)
            self.assertIn("750000", result.stdout)
            self.assertIn(f"seed1-{branch}", result.stdout)
            self.assertIn("ppo-all-tracks-position-cost.toml" if branch == "position-cost"
                          else "ppo-all-tracks.toml", result.stdout)
        result = subprocess.run([
            "bash", "remote_scripts/continue_remote.sh", "500000",
            "--branch", "position-cost", "--existing-branch", "--dry-run",
        ], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertIn("--continue", result.stdout)
        self.assertNotIn("--fork-from", result.stdout)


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
