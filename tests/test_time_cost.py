"""Pure step cost and safe actor-only SAC transfer to a changed objective."""

import unittest
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC, PPO

from pystk2_project.training.config import load_config
from pystk2_project.training.rewards import RacingReward
from pystk2_project.training.warm_start import FreezeSACActor, transfer_actor


class TimeRace(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, (3,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, (4,), dtype=np.float32)

    def __init__(self, finish=True):
        self.finish = finish

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return np.zeros(3, dtype=np.float32), {}

    def step(self, action):
        self.t += 1
        end = self.t >= 4
        return np.zeros(3, dtype=np.float32), 999., end and self.finish, end and not self.finish, {
            'distance': self.t * 50., 'position': 1}


class TimeCostTests(unittest.TestCase):
    def test_exact_cost_including_finish_and_timeout(self):
        for finish in (True, False):
            env = RacingReward(TimeRace(finish), progress_scale=0, time_penalty=1,
                               finish_bonus=0, placement_bonus=0)
            env.reset()
            rewards = [env.step(np.zeros(4))[1] for _ in range(4)]
            self.assertEqual(rewards, [-1.] * 4)
            self.assertEqual(sum(rewards), -4)

    def test_actor_only_transfer_and_critic_initialization_period(self):
        torch.set_num_threads(1)
        options = dict(policy_kwargs={'net_arch': [16, 16]}, learning_starts=0,
                       buffer_size=32, batch_size=4)
        source = SAC('MlpPolicy', TimeRace(), seed=1, **options)
        model = SAC('MlpPolicy', TimeRace(), seed=2, **options)
        initial_critic = {k: v.clone() for k, v in model.critic.state_dict().items()}
        transfer_actor(model, source)
        for key, value in source.actor.state_dict().items():
            self.assertTrue(torch.equal(value, model.actor.state_dict()[key]))
        for key, value in initial_critic.items():
            self.assertTrue(torch.equal(value, model.critic.state_dict()[key]))
        self.assertEqual(model.learning_starts, 0)
        initial_actor = {k: v.clone() for k, v in model.actor.state_dict().items()}
        model.learn(3, callback=FreezeSACActor(4))
        self.assertTrue(all(torch.equal(v, model.actor.state_dict()[k]) for k, v in initial_actor.items()))
        self.assertTrue(any(not torch.equal(v, model.critic.state_dict()[k]) for k, v in initial_critic.items()))
        self.assertTrue(all(p.requires_grad for p in model.actor.parameters()))
        model.learn(4, reset_num_timesteps=False)
        self.assertTrue(any(not torch.equal(v, model.actor.state_dict()[k]) for k, v in initial_actor.items()))

    def test_default_time_cost_config(self):
        config = load_config('configs/sac/all-tracks.toml')
        self.assertEqual(config['environment']['max_episode_steps'], 3000)
        self.assertEqual(config['sac']['gamma'], 0.999)
        self.assertEqual(config['sac']['learning_rate'], 0.0001)
        self.assertEqual(config['reward'], dict(enabled=True, progress_scale=0.,
                                               time_penalty=1., finish_bonus=0., placement_bonus=0.))


    def test_fresh_ppo_config_preserves_current_race_and_reward(self):
        sac = load_config('configs/sac/all-tracks.toml')
        ppo = load_config('configs/ppo/racing-time-cost.toml')
        self.assertEqual(ppo['algorithm'], 'ppo')
        for key in ('environment', 'training', 'reward'):
            self.assertEqual(ppo[key], sac[key])
        self.assertEqual(ppo['run']['total_timesteps'], 500000)
        self.assertNotIn('sac', ppo)
        self.assertNotIn('warm_start_actor_freeze_steps', ppo['run'])
        self.assertEqual(ppo['ppo']['gamma'], 0.999)
        torch.set_num_threads(1)
        options = dict(ppo['ppo'], n_steps=8, batch_size=4, n_epochs=1,
                       policy_kwargs={'net_arch': [16, 16]})
        env = RacingReward(TimeRace(), progress_scale=0, time_penalty=1,
                           finish_bonus=0, placement_bonus=0)
        model = PPO('MlpPolicy', env, seed=42, **options)
        self.assertEqual(model.num_timesteps, 0)
        model.learn(8)
        self.assertEqual(model.num_timesteps, 8)
        self.assertTrue(all(torch.isfinite(p).all() for p in model.policy.parameters()))


if __name__ == '__main__':
    unittest.main()
