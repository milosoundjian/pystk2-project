"""Continuous throttle/steering mapping and compatibility with exported policies."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

from pystk2_project.observations import (
    ContinuousDriving,
    GatedRecovery,
    NumericObservations,
)
from pystk2_project.training.export import export_policy
from pystk2_gymnasium.cli.race import load_agent


class HybridRace(gym.Env):
    action_space = gym.spaces.Dict(
        {
            "continuous": gym.spaces.Box(
                np.array([0.0, -1.0], dtype=np.float32), np.ones(2, dtype=np.float32)
            ),
            "discrete": gym.spaces.MultiDiscrete([2] * 5),
        }
    )
    observation_space = gym.spaces.Dict(
        {
            "continuous": gym.spaces.Box(-10, 10, (4,), dtype=np.float32),
            "discrete": gym.spaces.MultiDiscrete([2]),
        }
    )
    action_flattener = SimpleNamespace(
        continuous_keys=["acceleration", "steer"],
        discrete_keys=["brake", "drift", "fire", "nitro", "rescue"],
    )
    observation_flattener = SimpleNamespace(
        continuous_keys=["distance_down_track", "velocity"], indices=[0, 1, 4]
    )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        return self.observe(), {}

    def observe(self):
        return {
            "continuous": np.zeros(4, dtype=np.float32),
            "discrete": np.zeros(1, dtype=np.int64),
        }

    def step(self, action):
        self.last_action = action
        self.steps += 1
        return self.observe(), 0.0, self.steps >= 8, False, {}


class ContinuousTests(unittest.TestCase):
    def test_continuous_reward_configs_change_only_reward(self):
        from pystk2_project.training.config import load_config

        baseline = load_config("configs/ppo/continuous-all-tracks.toml")
        original = load_config("configs/ppo/continuous-all-tracks-original.toml")
        self.assertFalse(original["reward"]["enabled"])
        original["reward"]["enabled"] = True
        self.assertEqual(original, baseline)
        position = load_config("configs/ppo/continuous-all-tracks-position-cost.toml")
        self.assertEqual(
            position["reward"].pop("position_time_costs"), [0.05, 0.1, 0.15, 0.2]
        )
        self.assertEqual(position, baseline)
        self.assertEqual(baseline["training"]["action_mode"], "continuous")

    def test_controls_are_scaled_continuously_and_buttons_are_off(self):
        env = ContinuousDriving(HybridRace())
        np.testing.assert_allclose(env.action([-1, -1])["continuous"], [0, -1])
        np.testing.assert_allclose(env.action([1, 1])["continuous"], [1, 1])
        result = env.action([0.123, 0.456])
        np.testing.assert_allclose(result["continuous"], [0.5615, 0.456], rtol=1e-6)
        np.testing.assert_array_equal(result["discrete"], np.zeros(5))
        self.assertTrue(env.env.action_space.contains(result))

    def test_automatic_recovery_works_with_continuous_controls(self):
        base = HybridRace()
        env = ContinuousDriving(
            GatedRecovery(base, stuck_steps=2, cooldown_steps=4, automatic=True)
        )
        env.reset()
        for _ in range(2):
            env.step([0, 0.2])
            self.assertEqual(base.last_action["discrete"][4], 0)
        env.step([0, 0.2])
        np.testing.assert_array_equal(base.last_action["discrete"], [0, 0, 0, 0, 1])
        env.step([0, 0.2])
        self.assertEqual(base.last_action["discrete"][4], 0)
        np.testing.assert_allclose(
            base.last_action["continuous"], [0.5, 0.2], atol=1e-7
        )

    def test_continuous_export_restores_matching_wrappers_and_actions(self):
        env = ContinuousDriving(NumericObservations(HybridRace()))
        model = PPO(
            "MultiInputPolicy", env, n_steps=8, batch_size=4, n_epochs=1, seed=42
        )
        model._pystk_settings = {
            "normalize": False,
            "driving_only": True,
            "action_mode": "continuous",
            "disable_rescue": False,
            "recovery": {"enabled": True},
        }
        model.learn(8)
        obs, _ = env.reset()
        expected, _ = model.predict(obs, deterministic=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.zip"
            model.save(path)
            output = export_policy(path, Path(tmp) / "continuous-preview")
            loaded = load_agent(str(output), [])
            self.assertEqual(loaded.env_name, "supertuxkart/flattened-v0")
            exported_env = HybridRace()
            for wrapper in loaded.get_wrappers():
                exported_env = wrapper(exported_env)
            self.assertEqual(exported_env.action_space, env.action_space)
            actor = loaded.get_actor(
                output, exported_env.observation_space, exported_env.action_space
            )
            np.testing.assert_allclose(actor(None, obs), expected)
            self.assertTrue(exported_env.action_space.contains(actor(None, obs)))
            exported_env.close()
        env.close()


if __name__ == "__main__":
    unittest.main()
