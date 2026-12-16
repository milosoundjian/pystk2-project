"""Safeguard timing, categorical indexing, executed history and export parity."""

import tempfile
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from pystk2_gymnasium.envs import kart_action_space
from pystk2_gymnasium.wrappers import FlattenerWrapper
from pystk2_gymnasium.cli.race import load_agent
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv

from pystk2_project.observations import (NumericObservations, RacingHistory,
                                          PolicyObservationFilter, validate_policy_exclusions)
from pystk2_project.safeguards import DrivingSafeguards, validate_safeguards
from pystk2_project.training.export import export_policy
from pystk2_project.training.normalization import normalize_env, save_stats


class SensorRace(gym.Env):
    action_space = kart_action_space()
    observation_space = gym.spaces.Dict({
        'distance_down_track': gym.spaces.Box(-np.inf, np.inf, (1,), dtype=np.float32),
        'velocity': gym.spaces.Box(-np.inf, np.inf, (3,), dtype=np.float32),
        'energy': gym.spaces.Box(0, 100, (1,), dtype=np.float32),
        # MultiDiscrete before phase catches incorrect discrete_keys indexing.
        'items_type': gym.spaces.MultiDiscrete([3, 3]),
        'phase': gym.spaces.Discrete(4),
        'aux_ticks': gym.spaces.Box(0, np.inf, (1,), dtype=np.float32),
        'front': gym.spaces.Box(-np.inf, np.inf, (3,), dtype=np.float32),
        'powerup_type': gym.spaces.Discrete(11),
        'powerup_count': gym.spaces.Discrete(6),
    })

    def __init__(self, phase=2, energy=0):
        self.phase, self.energy = phase, energy
        self.distance, self.speed = 0., 0.

    def observe(self):
        return {'distance_down_track': np.array([self.distance], dtype=np.float32),
                'velocity': np.array([self.speed, 0, 0], dtype=np.float32),
                'energy': np.array([self.energy], dtype=np.float32),
                'items_type': np.zeros(2, dtype=np.int64), 'phase': self.phase,
                'aux_ticks': np.array([999 + getattr(self, 't', 0)], dtype=np.float32),
                'front': np.array([9, 8, 7], dtype=np.float32),
                'powerup_type': 3, 'powerup_count': 4}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self.observe(), {}

    def step(self, action):
        self.last_action = action
        self.t += 1
        return self.observe(), 0., False, self.t >= 12, {}


def guarded(base=None, **options):
    return DrivingSafeguards(NumericObservations(FlattenerWrapper(base or SensorRace())), **options)


class SafeguardTests(unittest.TestCase):
    def test_hysteresis_including_exact_thresholds_and_reset(self):
        env = guarded()
        env.reset()
        for request, expected in ((0.2, 0), (0.21, 1), (0, 1), (-0.2, 1), (-0.21, 0), (0.1, 0)):
            obs, *_ = env.step([0, 0, request, 0])
            self.assertEqual(int(env.unwrapped.last_action['drift']), expected)
            self.assertEqual(obs['safeguards'][0], expected)
            self.assertTrue(env.observation_space.contains(obs))
        env.step([0, 0, 1, 0])
        obs, _ = env.reset()
        self.assertEqual(obs['safeguards'][0], 0)
        self.assertEqual(env.action([0, 0, 0, 0])['discrete'][1], 0)

    def test_nitro_and_history_use_filtered_executed_commands(self):
        base = SensorRace(energy=0)
        env = RacingHistory(guarded(base), steps=3)
        env.reset()
        env.step([0.3, -0.5, 1, 1])
        obs, *_ = env.step([0.4, -0.1, 0, 1])
        np.testing.assert_allclose(obs['history_actions'][:4], [0.4, -0.1, 1, 0])
        self.assertEqual(base.last_action['nitro'], 0)
        base.energy = 5
        # First observe the replenished energy, then request nitro.
        env.step([0, 0, 0, 0])
        obs, *_ = env.step([0, 0, 0, 1])
        self.assertEqual(base.last_action['nitro'], 1)
        self.assertEqual(obs['history_actions'][3], 1)
        self.assertIn('safeguards', obs)

    def test_no_countdown_rescue_then_single_pulses_with_cooldown(self):
        base = SensorRace(phase=0)
        env = guarded(base, stuck_steps=3, cooldown_steps=4)
        env.reset()
        self.assertEqual(env.phase_index, 2)
        for _ in range(5):
            obs, *_ = env.step([0, 0, 0, 0])
            self.assertEqual(base.last_action['rescue'], 0)
            self.assertEqual(obs['safeguards'][1], 0)
        base.phase = 2
        env.step([0, 0, 0, 0])  # First active observation establishes the anchor.
        for _ in range(3):
            env.step([0, 0, 0, 0])
            self.assertEqual(base.last_action['rescue'], 0)
        self.assertEqual(env.action([0, 0, 0, 0])['discrete'][4], 1)
        self.assertEqual(env.action([0, 0, 0, 0])['discrete'][4], 0)
        for _ in range(4):
            env.observation(env.env.observation(env.env.env.observation(base.observe())))
        self.assertEqual(env.action([0, 0, 0, 0])['discrete'][4], 1)

    def test_high_speed_or_forward_progress_prevents_rescue(self):
        base = SensorRace()
        env = guarded(base, stuck_steps=3)
        env.reset()
        base.speed = 2
        for _ in range(5):
            env.step([0, 0, 0, 0])
            self.assertEqual(base.last_action['rescue'], 0)
        base.speed = 0.5
        for _ in range(5):
            base.distance += 1.1
            env.step([0, 0, 0, 0])
            self.assertEqual(base.last_action['rescue'], 0)
        self.assertEqual(env.stuck, 0)

    def test_validation(self):
        for options in ({'drift_on': -0.2, 'drift_off': 0.2}, {'speed_threshold': 0},
                        {'stuck_steps': 0}, {'drift_off': float('nan')}):
            with self.assertRaises(ValueError):
                validate_safeguards(options)

    def test_normalized_sac_export_uses_same_stateful_rules(self):
        torch.set_num_threads(1)
        options = dict(enabled=True, drift_on=0.2, drift_off=-0.2,
                       stuck_steps=3, cooldown_steps=4, min_progress=1.0, speed_threshold=1.0)
        def factory():
            return RacingHistory(guarded(**{k: v for k, v in options.items() if k != 'enabled'}), 3)
        env = normalize_env(DummyVecEnv([factory]))
        model = SAC('MultiInputPolicy', env, buffer_size=64, learning_starts=2, batch_size=4,
                    policy_kwargs={'net_arch': [16, 16]}, seed=42)
        model._pystk_algorithm = 'sac'
        model._pystk_settings = dict(normalize=True, action_mode='continuous_racing',
                                    history_steps=3, safeguards=options, driving_only=True,
                                    disable_rescue=False, recovery={'enabled': False})
        model.learn(16)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.zip'
            model.save(path)
            save_stats(env, path)
            output = export_policy(path, Path(tmp) / 'export')
            self.assertTrue((output / 'safeguards.py').is_file())
            loaded = load_agent(str(output), [])
            preview = FlattenerWrapper(SensorRace())
            for wrapper in loaded.get_wrappers():
                preview = wrapper(preview)
            self.assertEqual(preview.observation_space, env.observation_space)
            actor = loaded.get_actor(output, preview.observation_space, preview.action_space)
            obs, _ = preview.reset()
            for _ in range(6):
                batch = {key: value[None] for key, value in obs.items()}
                normalized = env.normalize_obs(batch)
                np.testing.assert_array_equal(normalized['safeguards'], batch['safeguards'])
                expected, _ = model.predict(normalized, deterministic=True)
                action = actor(None, obs)
                np.testing.assert_allclose(action, expected[0], atol=1e-6)
                obs, *_ = preview.step(action)
        env.close()


class ObservationFilterTests(unittest.TestCase):
    fields = ['powerup_type', 'powerup_count', 'aux_ticks', 'front']

    def test_exact_sensor_removal_and_safeguards_keep_full_inputs(self):
        base = SensorRace(energy=0)
        safe = guarded(base, stuck_steps=3, cooldown_steps=4)
        filtered = PolicyObservationFilter(safe, self.fields)
        env = RacingHistory(filtered, steps=3)
        obs, _ = env.reset()
        self.assertEqual(obs['continuous'].shape, (20,))
        self.assertEqual(obs['discrete'].shape, (12,))
        np.testing.assert_array_equal(obs['continuous'], np.zeros(20))
        np.testing.assert_array_equal(obs['discrete'], np.tile([0, 0, 2], 4))
        self.assertTrue(env.observation_space.contains(obs))
        # Removing fields after safeguards must not shift their raw energy,
        # speed, phase, or progress indexing. History also sees gated commands.
        for _ in range(4):
            obs, *_ = env.step([0, 0, 1, 1])
        self.assertEqual(base.last_action['rescue'], 1)
        self.assertEqual(base.last_action['nitro'], 0)
        self.assertEqual(obs['history_actions'][3], 0)
        self.assertEqual(obs['safeguards'][0], 1)
        self.assertTrue(env.observation_space.contains(obs))
        obs, _ = env.reset()
        np.testing.assert_array_equal(obs['history_actions'], np.zeros(12))

    def test_filter_validation(self):
        for fields in (['energy'], ['front', 'front'], 'front', [123]):
            with self.assertRaises(ValueError):
                validate_policy_exclusions(fields)

    def test_pruned_sac_export_matches_normalized_training(self):
        torch.set_num_threads(1)
        safeguards = dict(enabled=True, stuck_steps=3, cooldown_steps=4)
        def factory():
            safe = guarded(stuck_steps=3, cooldown_steps=4)
            return RacingHistory(PolicyObservationFilter(safe, self.fields), 3)
        env = normalize_env(DummyVecEnv([factory]))
        model = SAC('MultiInputPolicy', env, buffer_size=64, learning_starts=2, batch_size=4,
                    policy_kwargs={'net_arch': [16, 16]}, seed=42)
        model._pystk_algorithm = 'sac'
        model._pystk_settings = dict(normalize=True, action_mode='continuous_racing',
                                    history_steps=3, safeguards=safeguards, driving_only=True,
                                    disable_rescue=False, recovery={'enabled': False},
                                    exclude_observation_fields=self.fields)
        model.learn(16)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.zip'
            model.save(path)
            save_stats(env, path)
            output = export_policy(path, Path(tmp) / 'pruned_export')
            loaded = load_agent(str(output), [])
            preview = FlattenerWrapper(SensorRace())
            for wrapper in loaded.get_wrappers():
                preview = wrapper(preview)
            self.assertEqual(preview.observation_space, env.observation_space)
            actor = loaded.get_actor(output, preview.observation_space, preview.action_space)
            obs, _ = preview.reset()
            for _ in range(6):
                batch = {key: value[None] for key, value in obs.items()}
                expected, _ = model.predict(env.normalize_obs(batch), deterministic=True)
                action = actor(None, obs)
                np.testing.assert_allclose(action, expected[0], atol=1e-6)
                obs, *_ = preview.step(action)
        env.close()


if __name__ == '__main__':
    unittest.main()
