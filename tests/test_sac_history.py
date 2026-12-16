"""History alignment/reset, SB3 SAC learning, and normalized export parity."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv
from pystk2_gymnasium.cli.race import load_agent

from pystk2_project.actors import load_sb3_model
from pystk2_project.observations import ContinuousRacing, NumericObservations, RacingHistory
from pystk2_project.training.config import load_config
from pystk2_project.training.export import export_policy
from pystk2_project.training.normalization import normalize_env, save_stats


class ToyRace(gym.Env):
    action_space = gym.spaces.Dict({
        'continuous': gym.spaces.Box(np.array([0., -1.], dtype=np.float32), np.ones(2, dtype=np.float32)),
        'discrete': gym.spaces.MultiDiscrete([2] * 5),
    })
    observation_space = gym.spaces.Dict({
        'continuous': gym.spaces.Box(-100, 100, (3,), dtype=np.float32),
        'discrete': gym.spaces.MultiDiscrete([2, 3]),
    })
    action_flattener = SimpleNamespace(continuous_keys=['acceleration', 'steer'],
                                      discrete_keys=['brake', 'drift', 'fire', 'nitro', 'rescue'])

    def __init__(self):
        self.storage = np.zeros(3, dtype=np.float32)

    def observe(self):
        self.storage[:] = self.t
        return {'continuous': self.storage, 'discrete': np.array([self.t % 2, self.t % 3])}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self.observe(), {}

    def step(self, action):
        self.t += 1
        self.last_action = action
        return self.observe(), float(action['continuous'][0]), False, self.t == 8, {}


def history_env():
    return RacingHistory(ContinuousRacing(NumericObservations(ToyRace())), steps=3)


class SACHistoryTests(unittest.TestCase):
    def test_history_is_causal_copied_and_reset(self):
        env = history_env()
        obs, _ = env.reset()
        self.assertTrue(env.observation_space.contains(obs))
        obs, *_ = env.step([0.2, 0.3, 0.1, -0.2])
        np.testing.assert_array_equal(obs['continuous'], [1] * 3 + [0] * 9)
        np.testing.assert_allclose(obs['history_actions'], [0.2, 0.3, 1, 0] + [0] * 8)
        obs, *_ = env.step([-0.8, -0.4, -1, 1])
        np.testing.assert_array_equal(obs['continuous'], [2] * 3 + [1] * 3 + [0] * 6)
        np.testing.assert_allclose(obs['history_actions'][:8], [-0.8, -0.4, 0, 1, 0.2, 0.3, 1, 0])
        np.testing.assert_array_equal(obs['discrete'][:6], [0, 2, 1, 1, 0, 0])
        reset, _ = env.reset()
        np.testing.assert_array_equal(reset['continuous'], np.zeros(12))
        np.testing.assert_array_equal(reset['history_actions'], np.zeros(12))

    def test_platform_observation_action_path_matches_gym_step_path(self):
        gym_env = history_env()
        adapter_env = history_env()
        obs, _ = gym_env.reset()
        raw, _ = adapter_env.env.reset()
        manual = adapter_env.observation(raw)
        for action in ([0.2, 0.4, 1, 0], [1, -1, 0, 1], [-1, 0, -1, -1], [1, 0, 1, 1]):
            for key in obs:
                np.testing.assert_array_equal(manual[key], obs[key])
            obs, *_ = gym_env.step(action)
            transformed = adapter_env.action(action)
            raw, *_ = adapter_env.env.step(transformed)
            manual = adapter_env.observation(raw)
        for key in obs:
            np.testing.assert_array_equal(manual[key], obs[key])

    def test_sac_training_normalization_checkpoint_and_export(self):
        torch.set_num_threads(1)
        settings = {'normalize': True, 'action_mode': 'continuous_racing',
                    'history_steps': 3, 'driving_only': True, 'disable_rescue': False}
        env = normalize_env(DummyVecEnv([history_env]))
        model = SAC('MultiInputPolicy', env, learning_starts=4, buffer_size=128,
                    batch_size=8, policy_kwargs={'net_arch': [16, 16]}, seed=42)
        model._pystk_settings = settings
        model._pystk_algorithm = 'sac'
        model.learn(24)
        self.assertTrue(all(torch.isfinite(p).all() for p in model.policy.parameters()))
        self.assertEqual(list(env.obs_rms), ['continuous'])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.zip'
            model.save(path)
            save_stats(env, path)
            from pystk2_project.training.train import resume_options
            loaded_model = load_sb3_model(path, device='cpu')
            self.assertIsInstance(loaded_model, SAC)
            options = resume_options(loaded_model, {'policy_kwargs': {'net_arch': [16, 16]}})
            resumed = load_sb3_model(path, env=env, device='cpu', **options)
            self.assertEqual(resumed.num_timesteps, 24)
            with self.assertRaisesRegex(ValueError, 'architecture'):
                resume_options(loaded_model, {'policy_kwargs': {'net_arch': [32, 32]}})
            output = export_policy(path, Path(tmp) / 'preview')
            loaded = load_agent(str(output), [])
            self.assertEqual(loaded.player_name, 'SAC')
            preview = ToyRace()
            for wrapper in loaded.get_wrappers():
                preview = wrapper(preview)
            self.assertEqual(preview.observation_space, env.observation_space)
            self.assertEqual(preview.action_space, env.action_space)
            actor = loaded.get_actor(output, preview.observation_space, preview.action_space)
            raw, _ = preview.reset()
            for _ in range(5):
                batch = {key: value[None] for key, value in raw.items()}
                normalized = env.normalize_obs(batch)
                np.testing.assert_array_equal(normalized['history_actions'], batch['history_actions'])
                expected, _ = model.predict(normalized, deterministic=True)
                actual = actor(None, raw)
                np.testing.assert_allclose(actual, expected[0], atol=1e-6)
                raw, *_ = preview.step(actual)
            restored = normalize_env(DummyVecEnv([history_env]), model=model, model_path=path, training=False)
            np.testing.assert_allclose(restored.obs_rms['continuous'].mean, env.obs_rms['continuous'].mean)
            restored.close()
        env.close()

    def test_config_uses_ten_hz_and_three_history_pairs(self):
        config = load_config('configs/sac/all-tracks.toml')
        self.assertEqual(config['algorithm'], 'sac')
        self.assertEqual(config['environment']['step_size'], 0.1)
        self.assertEqual(config['training']['history_steps'], 3)
        self.assertEqual(config['sac']['gradient_steps'], 1)
        self.assertEqual(config['environment']['tracks'], 'all')


if __name__ == '__main__':
    unittest.main()
