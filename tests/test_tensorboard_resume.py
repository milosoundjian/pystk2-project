"""Resume a PPO curve in place while preserving its historical event files."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from pystk2_project.training.logging import append_tensorboard_run


class ToyEnv(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, (3,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, (2,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return np.zeros(3, dtype=np.float32), {}

    def step(self, action):
        self.t += 1
        return np.zeros(3, dtype=np.float32), 1., False, self.t >= 4, {}


class TensorBoardResumeTests(unittest.TestCase):
    def test_append_preserves_run_name_steps_and_original_files(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = PPO('MlpPolicy', ToyEnv(), n_steps=8, batch_size=4, n_epochs=1,
                        policy_kwargs={'net_arch': [8, 8]}, tensorboard_log=str(root / 'tb'), seed=42)
            model.learn(8)
            model.logger.record('test/progress', 1.)
            model.logger.dump(model.num_timesteps)
            checkpoint = root / 'model.zip'
            model.save(checkpoint)
            model.logger.close()
            run = root / 'tb/PPO_1'
            original = {p: p.read_bytes() for p in run.glob('events.out.tfevents.*')}
            resumed = PPO.load(checkpoint, env=ToyEnv(), device='cpu')
            append_tensorboard_run(resumed, run)
            resumed.learn(8, reset_num_timesteps=False)
            resumed.logger.record('test/progress', 2.)
            resumed.logger.dump(resumed.num_timesteps)
            resumed.logger.close()
            self.assertEqual(resumed.num_timesteps, 16)
            self.assertFalse((root / 'tb/PPO_2').exists())
            self.assertEqual(len(list(run.glob('events.out.tfevents.*'))), len(original) + 1)
            for path, content in original.items():
                self.assertEqual(path.read_bytes(), content)
            events = EventAccumulator(str(run))
            events.Reload()
            self.assertEqual([x.step for x in events.Scalars('test/progress')], [8, 16])
            # Rewinding an older checkpoint would corrupt/overlap the curve.
            with self.assertRaisesRegex(ValueError, 'checkpoint is at 8'):
                append_tensorboard_run(model, run)
            model.get_env().close()
            resumed.get_env().close()

    def test_requires_existing_exact_event_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'exact PPO_N/SAC_N'):
                append_tensorboard_run(SimpleNamespace(num_timesteps=0), Path(tmp) / 'missing')


if __name__ == '__main__':
    unittest.main()
