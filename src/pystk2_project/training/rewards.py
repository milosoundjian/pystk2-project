"""Configurable progress/time/finish reward, including pure per-step time cost."""

import math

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
        position_time_costs=None,
    ):
        super().__init__(env)
        self.progress_scale = progress_scale
        self.time_penalty = time_penalty
        self.finish_bonus = finish_bonus
        self.placement_bonus = placement_bonus
        self.num_kart = num_kart
        self.position_time_costs = position_time_costs
        if position_time_costs is not None:
            if len(position_time_costs) != num_kart or any(
                not math.isfinite(cost) or cost <= 0 for cost in position_time_costs
            ):
                raise ValueError(
                    "position_time_costs must contain one positive finite cost per kart"
                )

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        # Upstream accumulated progress starts at zero after reset.
        self.last_distance = float(info.get("distance", 0.0))
        return observation, info

    def step(self, action):
        observation, original, terminated, truncated, info = self.env.step(action)
        distance = float(info["distance"])
        cost = self.time_penalty
        if self.position_time_costs is not None:
            position = int(info["position"])
            if not 1 <= position <= self.num_kart:
                raise ValueError(f"Invalid race position: {position}")
            cost = self.position_time_costs[position - 1]
        reward = self.progress_scale * (distance - self.last_distance) - cost
        self.last_distance = distance
        if terminated:
            position = int(info["position"])
            reward += self.finish_bonus + self.placement_bonus * (
                self.num_kart - position
            )
        info = {**info, "original_reward": float(original), "time_cost": float(cost)}
        return observation, reward, terminated, truncated, info
