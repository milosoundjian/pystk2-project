"""Exercise preprocessing, SB3 serialization, and the flat inference contract."""

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock
from types import SimpleNamespace
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

from pystk2_project.observations import (
    NumericObservations,
    DrivingActions,
    DisableRescue,
)
from pystk2_project.actors import make_ppo_actor
from pystk2_project.training.normalization import normalize_env, save_stats
from stable_baselines3.common.vec_env import DummyVecEnv
from scripts.submission_files import collect_files


class ToyRace(gym.Env):
    observation_space = gym.spaces.Dict(
        {
            "continuous": gym.spaces.Box(-1, 1, (3,), dtype=np.float32),
            "discrete": gym.spaces.MultiDiscrete([2, 3]),
            "kart_type": gym.spaces.Text(32, min_length=1),
        }
    )
    action_space = gym.spaces.MultiDiscrete([3, 2])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.observation_space.sample(), {}

    def step(self, action):
        return self.observation_space.sample(), 1.0, False, True, {}


class PipelineTests(unittest.TestCase):
    def test_benchmark_filters_excluded_tracks_before_forcing_track(self):
        from pystk2_project.training.benchmark import evaluate_tracks
        from unittest.mock import patch

        env = Mock()
        env.env_method.return_value = [["lighthouse"]]
        metrics = {
            "finished": 1.0,
            "final_position": 2.0,
            "normalized_steps": 0.5,
            "mean_speed": 20.0,
            "throttle_brake_fraction": 0.0,
            "rescue_count": 0,
        }

        def evaluate(*args, **kwargs):
            kwargs["callback"]({"done": True, "info": {"race_metrics": metrics}}, {})
            return [10.0], [400]

        with patch(
            "pystk2_project.training.benchmark.evaluate_policy", side_effect=evaluate
        ):
            result = evaluate_tracks(
                Mock(), env, ["mines", "lighthouse", "xr591"], 1, 42
            )
        self.assertEqual(result["tracks"], ["lighthouse"])
        self.assertEqual(
            env.env_method.call_args_list[-1].args, ("set_track", "lighthouse")
        )

    def test_competition_exclusions_apply_to_all_and_explicit_tracks(self):
        from pystk2_project.training.tracks import (
            TrackSampler,
            EXCLUDED_TRACKS,
            resolve_tracks,
        )

        base = ToyRace()
        base.TRACKS = ["lighthouse", "abyss", *sorted(EXCLUDED_TRACKS)]
        for requested in ("all", base.TRACKS):
            env = TrackSampler(base, requested)
            self.assertEqual(set(env.available_tracks()), {"lighthouse", "abyss"})
            for _ in range(10):
                self.assertNotIn(env.reset()[1]["track"], EXCLUDED_TRACKS)
            for track in EXCLUDED_TRACKS:
                with self.assertRaises(ValueError):
                    env.set_track(track)
        self.assertEqual(
            resolve_tracks(["mines", "lighthouse"], base.TRACKS), ["lighthouse"]
        )
        with self.assertRaisesRegex(ValueError, "No eligible tracks"):
            resolve_tracks(sorted(EXCLUDED_TRACKS), base.TRACKS)

    def test_reward_configs_change_only_the_position_time_cost(self):
        from pystk2_project.training.config import load_config

        baseline = load_config("configs/ppo/all-tracks.toml")
        for suffix, costs in [
            ("-mild", [0.075, 0.1, 0.125, 0.15]),
            ("", [0.05, 0.1, 0.15, 0.2]),
        ]:
            config = load_config(f"configs/ppo/all-tracks-position-cost{suffix}.toml")
            self.assertEqual(config["reward"].pop("position_time_costs"), costs)
            self.assertEqual(config, baseline)

    def test_position_cost_replaces_flat_cost_and_keeps_finish_bonus(self):
        from pystk2_project.training.rewards import RacingReward

        base = ToyRace()
        env = RacingReward(base, position_time_costs=[0.05, 0.1, 0.15, 0.2])
        for position, cost in enumerate([0.05, 0.1, 0.15, 0.2], 1):
            base.step = lambda action, p=position: (
                {},
                5.0,
                False,
                False,
                {"distance": 0.0, "position": p},
            )
            env.reset()
            self.assertAlmostEqual(env.step([0, 0])[1], -cost)
        base.step = lambda action: (
            {},
            0.0,
            True,
            False,
            {"distance": 10.0, "position": 2},
        )
        env.reset()
        self.assertAlmostEqual(env.step([0, 0])[1], 200.9)

    def test_reward_branch_freezes_policy_and_matching_statistics(self):
        from pystk2_project.training.branch import prepare_branch
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "run"
            checkpoints = source / "part-1/checkpoints"
            checkpoints.mkdir(parents=True)
            checkpoint = checkpoints / "ppo_750000_steps.zip"
            checkpoint.write_bytes(b"original weights")
            checkpoint.with_suffix(".normalization.npz").write_bytes(b"original stats")
            model = SimpleNamespace(
                num_timesteps=750000, _pystk_settings={"normalize": True}
            )
            with patch("pystk2_project.training.branch.PPO.load", return_value=model):
                frozen = prepare_branch(source, steps=750000)
                checkpoint.write_bytes(b"later weights")
                same = prepare_branch(source, steps=750000)
                self.assertEqual(frozen, same)
                self.assertEqual(frozen.read_bytes(), b"original weights")
                self.assertEqual(
                    frozen.with_suffix(".normalization.npz").read_bytes(),
                    b"original stats",
                )
                with self.assertRaisesRegex(ValueError, "different step count"):
                    prepare_branch(source, steps=800000)
                frozen.write_bytes(b"tampered")
                with self.assertRaisesRegex(ValueError, "modified"):
                    prepare_branch(source)

    def test_long_track_names_dump_to_tensorboard_without_console_collision(self):
        import io
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )
        from stable_baselines3.common.logger import (
            Logger,
            HumanOutputFormat,
            TensorBoardOutputFormat,
        )
        from pystk2_project.training.metrics import LogRaceMetrics

        with tempfile.TemporaryDirectory() as tmp:
            console = io.StringIO()
            logger = Logger(
                tmp, [HumanOutputFormat(console), TensorBoardOutputFormat(tmp)]
            )
            model = Mock()
            model.logger = logger
            callback = LogRaceMetrics()
            callback.model = model
            callback.locals = {
                "infos": [
                    {
                        "race_metrics": {
                            "track": "gran_paradiso_island",
                            "episode_steps": 400,
                            "finished": 1.0,
                            "final_position": 2.0,
                            "fire_fraction": 0.2,
                        }
                    }
                ]
            }
            callback._on_step()
            logger.record(
                "tracks/eval/gran_paradiso_island/finish_rate",
                1.0,
                exclude=("stdout", "log"),
            )
            logger.record(
                "tracks/eval/gran_paradiso_island/final_position",
                2.0,
                exclude=("stdout", "log"),
            )
            logger.dump(400)
            logger.close()
            self.assertNotIn("gran_paradiso_island", console.getvalue())
            events = EventAccumulator(tmp)
            events.Reload()
            tags = events.Tags()["scalars"]
            self.assertIn("tracks/train/gran_paradiso_island/finished", tags)
            self.assertIn("coverage/train/gran_paradiso_island/episodes", tags)
            self.assertIn("tracks/eval/gran_paradiso_island/finish_rate", tags)

    def test_fresh_training_can_skip_initial_evaluation(self):
        from pystk2_project.training.metrics import RaceEvalCallback

        callback = RaceEvalCallback(
            NumericObservations(ToyRace()), evaluate_at_start=False
        )
        callback._evaluate_races = Mock()
        callback._on_training_start()
        callback._evaluate_races.assert_not_called()
        callback.evaluate_at_start = True
        callback._on_training_start()
        callback._evaluate_races.assert_called_once()

    def test_track_sampling_is_balanced_seeded_and_forceable(self):
        from pystk2_project.training.tracks import TrackSampler

        base = ToyRace()
        base.TRACKS = ["a", "b", "c"]
        env = TrackSampler(base, "all")
        first = [env.reset(seed=42)[1]["track"]]
        first += [env.reset()[1]["track"] for _ in range(5)]
        self.assertEqual(set(first[:3]), {"a", "b", "c"})
        self.assertEqual(set(first[3:]), {"a", "b", "c"})
        replay = [env.reset(seed=42)[1]["track"]]
        replay += [env.reset()[1]["track"] for _ in range(5)]
        self.assertEqual(first, replay)
        env.set_track("b")
        self.assertEqual(env.reset()[1]["track"], "b")
        with self.assertRaises(ValueError):
            env.set_track("missing")

    def test_track_aggregation_weights_tracks_equally(self):
        from pystk2_project.training.benchmark import aggregate_tracks, selection_score

        rows = {
            "short": {
                "finish_rate": 1.0,
                "mean_position": 2.0,
                "normalized_completion_steps": 0.4,
                "mean_reward": 10.0,
            },
            "long": {
                "finish_rate": 0.0,
                "mean_position": 4.0,
                "normalized_completion_steps": None,
                "mean_reward": 100.0,
            },
        }
        summary = aggregate_tracks(rows)
        self.assertEqual(selection_score(summary), (0.5, -3.0, -0.4))

    def test_remote_comparison_requires_matching_protocols(self):
        import json
        from pystk2_project.training.compare import rank_reports

        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / "a.json", Path(tmp) / "b.json"]
            for i, path in enumerate(paths):
                path.write_text(
                    json.dumps(
                        {
                            "protocol_sha256": "same",
                            "model": str(i),
                            "model_sha256": str(i),
                            "summary": {
                                "finish_rate": 1.0,
                                "mean_position": 3.0 - i,
                                "normalized_completion_steps": 0.5,
                                "mean_reward": 1.0,
                            },
                        }
                    )
                )
            self.assertEqual(rank_reports(paths)[0]["model"], "1")
            data = json.loads(paths[1].read_text())
            data["protocol_sha256"] = "different"
            paths[1].write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "different benchmark"):
                rank_reports(paths)

    def test_race_selection_prioritizes_finishing_then_position_then_speed(self):
        from pystk2_project.training.metrics import race_score

        def score(finished, position, steps):
            return race_score(
                [{"finished": finished, "final_position": position}], [steps]
            )

        self.assertGreater(score(1, 4, 800), score(0, 1, 1500))
        self.assertGreater(score(1, 2, 800), score(1, 3, 300))
        self.assertGreater(score(1, 2, 300), score(1, 2, 800))

    def test_racing_reward_does_not_pay_for_waiting_in_third(self):
        from pystk2_project.training.rewards import RacingReward

        base = ToyRace()
        base.step = lambda action: (
            {},
            0.65,
            False,
            False,
            {"distance": 0.0, "position": 3},
        )
        env = RacingReward(base)
        env.reset()
        self.assertAlmostEqual(env.step([0, 0])[1], -0.1)
        base.step = lambda action: (
            {},
            20.0,
            True,
            False,
            {"distance": 10.0, "position": 2},
        )
        _, reward, terminated, _, info = env.step([0, 0])
        self.assertAlmostEqual(reward, 200.9)
        self.assertTrue(terminated)
        self.assertEqual(info["original_reward"], 20.0)

    def test_recovery_requires_stall_and_obeys_cooldown(self):
        from pystk2_project.observations import GatedRecovery

        base = ToyRace()
        base.action_space = gym.spaces.MultiDiscrete([5, 2, 2, 2, 2, 2, 7])
        base.observation_flattener = SimpleNamespace(
            continuous_keys=["distance_down_track"], indices=[0, 3]
        )
        env = GatedRecovery(base, stuck_steps=2, cooldown_steps=4)
        action = np.array([4, 1, 0, 1, 1, 1, 3])

        def observe(distance):
            env.observation({"continuous": np.array([distance, 0, 0])})

        observe(0)
        self.assertEqual(env.action(action)[5], 0)
        observe(0)
        observe(0)
        np.testing.assert_array_equal(env.action(action), action)
        self.assertEqual(env.action(action)[5], 0)
        for _ in range(3):
            observe(0)
            self.assertEqual(env.action(action)[5], 0)
        observe(0)
        self.assertEqual(env.action(action)[5], 1)
        env._clear()
        for distance in range(10):
            observe(distance)
            self.assertEqual(env.action(action)[5], 0)
        env.automatic = True
        env._clear()
        no_request = action.copy()
        no_request[5] = 0
        observe(0)
        observe(0)
        observe(0)
        self.assertEqual(env.action(no_request)[5], 1)
        env.reset()
        self.assertEqual(env.action(no_request)[5], 0)

    def test_final_position_logged_only_at_episode_end(self):
        from pystk2_project.training.metrics import LogRaceMetrics, RaceEvalCallback

        logger = Mock()
        model = Mock()
        model.logger = logger
        callback = RaceEvalCallback(NumericObservations(ToyRace()))
        callback.model = model
        info = {"race_metrics": {"final_position": 3.0, "finished": 0.0}}
        callback._log_success_callback({"done": False, "info": info}, {})
        logger.record_mean.assert_not_called()
        callback._log_success_callback({"done": True, "info": info}, {})
        logger.record_mean.assert_any_call("eval/final_position", 3.0)
        logger.record_mean.assert_any_call("eval/finish_rate", 0.0)
        training = LogRaceMetrics()
        training.model = model
        training.locals = {"infos": [info]}
        training._on_step()
        logger.record_mean.assert_any_call("race/final_position", 3.0)

    def test_disable_rescue_preserves_other_controls(self):
        base = ToyRace()
        base.action_space = gym.spaces.MultiDiscrete([5, 2, 2, 2, 2, 2, 7])
        env = DisableRescue(base)
        action = np.array([4, 1, 1, 1, 1, 1, 6])
        np.testing.assert_array_equal(env.action(action), [4, 1, 1, 1, 1, 0, 6])
        self.assertEqual(action[5], 1)
        self.assertEqual(env.action_space, base.action_space)

    def test_driving_actions_hold_buttons_off(self):
        base = ToyRace()
        base.action_space = gym.spaces.MultiDiscrete([5, 2, 2, 2, 2, 2, 7])
        env = DrivingActions(base)
        np.testing.assert_array_equal(env.action([4, 6]), [4, 0, 0, 0, 0, 0, 6])
        self.assertTrue(base.action_space.contains(env.action([4, 6])))

    def test_normalized_export_preserves_predictions(self):
        env = normalize_env(DummyVecEnv([lambda: NumericObservations(ToyRace())]))
        model = PPO(
            "MultiInputPolicy",
            env,
            n_steps=8,
            batch_size=4,
            n_epochs=1,
            device="cpu",
            seed=42,
        )
        model._pystk_settings = {"normalize": True, "driving_only": False}
        model.learn(8)
        raw, _ = NumericObservations(ToyRace()).reset(seed=10)
        expected, _ = model.predict(env.normalize_obs(raw), deterministic=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "model.zip"
            model.save(checkpoint)
            save_stats(env, checkpoint)
            output = root / "policy-preview"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pystk2_project.training.export",
                    "--model",
                    str(checkpoint),
                    "--output",
                    str(output),
                ],
                check=True,
                capture_output=True,
            )
            self.assertEqual(len(collect_files(output)), 6)
            # Test the actual local loader in a fresh process, including a hyphenated path.
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    """
import sys
from pathlib import Path
from stable_baselines3 import PPO
from pystk2_gymnasium.cli.race import load_agent
folder = Path(sys.argv[1])
agent = load_agent(str(folder), [])
with (folder / "pystk_actor.pth").open("rb") as stream:
    model = PPO.load(stream)
agent.get_actor(folder, model.observation_space, model.action_space)
""",
                    str(output),
                ],
                check=True,
                capture_output=True,
            )
            actor = make_ppo_actor(output, env.observation_space, env.action_space)
            np.testing.assert_array_equal(actor(None, raw), expected)
            restored = normalize_env(
                DummyVecEnv([lambda: NumericObservations(ToyRace())]),
                model,
                checkpoint,
                training=False,
            )
            np.testing.assert_allclose(
                restored.normalize_obs(raw)["continuous"],
                env.normalize_obs(raw)["continuous"],
            )
            restored.close()
        env.close()

    def test_out_of_range_categories_do_not_crash_policy(self):
        env = NumericObservations(ToyRace())
        raw, _ = env.env.reset()
        raw["discrete"] = np.array([2, 9])
        with self.assertWarnsRegex(RuntimeWarning, "outside"):
            obs = env.observation(raw)
        self.assertTrue(env.observation_space.contains(obs))
        np.testing.assert_array_equal(raw["discrete"], [2, 9])
        model = PPO("MultiInputPolicy", env, n_steps=8, batch_size=4)
        action, _ = model.predict(obs)
        self.assertTrue(env.action_space.contains(action))
        raw["discrete"] = np.array([-1, 0])
        obs = env.observation(raw)
        self.assertTrue(env.observation_space.contains(obs))
        raw["discrete"] = np.array([float("nan"), 0])
        with self.assertRaisesRegex(ValueError, "Invalid categorical"):
            env.observation(raw)
        env.close()

    def test_exported_policy_loads_through_flat_shim(self):
        env = NumericObservations(ToyRace())
        obs, _ = env.reset(seed=42)
        self.assertNotIn("kart_type", obs)
        model = PPO(
            "MultiInputPolicy",
            env,
            n_steps=8,
            batch_size=4,
            n_epochs=1,
            device="cpu",
            seed=42,
        )
        model.learn(8)
        expected, _ = model.predict(obs, deterministic=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "model.zip"
            model.save(checkpoint)
            output = root / "policy-preview"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pystk2_project.training.export",
                    "--model",
                    str(checkpoint),
                    "--output",
                    str(output),
                ],
                check=True,
                capture_output=True,
            )
            self.assertEqual(len(collect_files(output)), 5)
            spec = importlib.util.spec_from_file_location(
                "flat_agent", output / "agent.py"
            )
            shim = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(shim)
            participant = shim._import_participant(output)
            actor = participant.get_actor(
                output, env.observation_space, env.action_space
            )
            np.testing.assert_array_equal(actor(None, obs), expected)
            self.assertTrue(env.action_space.contains(actor(None, obs)))
        env.close()


if __name__ == "__main__":
    unittest.main()
