"""Training reward that favors progress and fast, well-placed finishes."""

import gymnasium as gym


class RacingReward(gym.Wrapper):
    def __init__(
        self,
        env,
        progress_scale=0.1,
        time_penalty=0.1,
        finish_bonus=100.0,
        placement_bonus=50.0,
        num_kart=4,
    ):
        super().__init__(env)
        self.progress_scale = progress_scale
        self.time_penalty = time_penalty
        self.finish_bonus = finish_bonus
        self.placement_bonus = placement_bonus
        self.num_kart = num_kart

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        # Upstream accumulated progress starts at zero after reset.
        self.last_distance = float(info.get("distance", 0.0))
        return observation, info

    def step(self, action):
        observation, original, terminated, truncated, info = self.env.step(action)
        distance = float(info["distance"])
        reward = (
            self.progress_scale * (distance - self.last_distance) - self.time_penalty
        )
        self.last_distance = distance
        if terminated:
            position = int(info["position"])
            reward += self.finish_bonus + self.placement_bonus * (
                self.num_kart - position
            )
        info = {**info, "original_reward": float(original)}
        return observation, reward, terminated, truncated, info
