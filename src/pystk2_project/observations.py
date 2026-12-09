"""Observation preprocessing shared by training and platform inference."""

import warnings

import gymnasium as gym
import numpy as np
from pystk2_gymnasium.definitions import ActionObservationWrapper


class NumericObservations(gym.ObservationWrapper):
    """Keep the fixed-size numeric fields; exclude text such as kart_type."""

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Dict(
            {key: env.observation_space[key] for key in ("continuous", "discrete")}
        )

        self._reported_invalid = set()

    def observation(self, observation):
        discrete_space = self.observation_space["discrete"]
        raw = np.asarray(observation["discrete"])
        if raw.shape != discrete_space.shape or not np.all(np.isfinite(raw)):
            raise ValueError(f"Invalid categorical observation: {raw!r}")
        if np.any(raw != np.floor(raw)):
            raise ValueError(f"Non-integer categorical observation: {raw!r}")
        low = discrete_space.start
        high = low + discrete_space.nvec - 1
        invalid = (raw < low) | (raw > high)
        for index in np.flatnonzero(invalid):
            index = int(index)
            if index not in self._reported_invalid:
                warnings.warn(
                    f"PySTK2 categorical observation at index {index} is "
                    f"{raw[index]}, outside [{low[index]}, {high[index]}]; "
                    "clamping to the declared range. This preserves checkpoint "
                    "compatibility but merges out-of-range categories.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._reported_invalid.add(index)
        return {
            "continuous": np.array(observation["continuous"], copy=True),
            "discrete": np.clip(raw, low, high).astype(discrete_space.dtype, copy=True),
        }


class DrivingActions(gym.ActionWrapper):
    """Optional first stage: learn throttle and steering, holding buttons off."""

    def __init__(self, env):
        super().__init__(env)
        original = env.action_space
        if (
            not isinstance(original, gym.spaces.MultiDiscrete)
            or len(original.nvec) != 7
        ):
            raise ValueError("DrivingActions expects the seven standard STK controls")
        self._full_size = len(original.nvec)
        self.action_space = gym.spaces.MultiDiscrete(original.nvec[[0, -1]])

    def action(self, action):
        full = np.zeros(self._full_size, dtype=np.int64)
        full[[0, -1]] = action
        return full


class DisableRescue(gym.ActionWrapper):
    """Hold rescue off without changing the policy's seven-control space."""

    def __init__(self, env):
        super().__init__(env)
        space = env.action_space
        if not isinstance(space, gym.spaces.MultiDiscrete) or len(space.nvec) != 7:
            raise ValueError("DisableRescue expects the seven standard STK controls")

    def action(self, action):
        result = np.array(action, dtype=np.int64, copy=True)
        # Flattened keys: acceleration, brake, drift, fire, nitro, rescue, steer.
        result[5] = 0
        return result


class GatedRecovery(ActionObservationWrapper):
    """Permit a one-step rescue pulse only when stuck and outside cooldown.

    State advances in observation(), so the same logic works through the
    platform's observation/action adapter, which never calls this wrapper's step.
    """

    def __init__(
        self, env, stuck_steps=90, cooldown_steps=150, min_progress=1.0, automatic=False
    ):
        super().__init__(env)
        if stuck_steps < 1 or cooldown_steps < 1 or min_progress <= 0:
            raise ValueError("Recovery thresholds must be positive")
        flattener = env.get_wrapper_attr("observation_flattener")
        index = flattener.continuous_keys.index("distance_down_track")
        self.distance_index = int(flattener.indices[index])
        if isinstance(env.action_space, gym.spaces.Dict):
            keys = env.get_wrapper_attr("action_flattener").discrete_keys
            self.rescue_index = keys.index("rescue")
        else:
            self.rescue_index = 5
        self.stuck_threshold = stuck_steps
        self.cooldown_steps = cooldown_steps
        self.min_progress = min_progress
        self.automatic = automatic
        self._clear()

    def _clear(self):
        self.anchor = None
        self.stuck = 0
        self.cooldown = 0

    def reset(self, **kwargs):
        self._clear()
        return super().reset(**kwargs)

    def observation(self, observation):
        distance = float(observation["continuous"][self.distance_index])
        if self.anchor is None or distance - self.anchor >= self.min_progress:
            self.anchor = distance
            self.stuck = 0
        else:
            self.stuck += 1
        self.cooldown = max(self.cooldown - 1, 0)
        return observation

    def action(self, action):
        if isinstance(action, dict):
            result = {key: np.array(value, copy=True) for key, value in action.items()}
            buttons = result["discrete"]
        else:
            result = np.array(action, dtype=np.int64, copy=True)
            buttons = result
        requested = self.automatic or bool(buttons[self.rescue_index])
        allowed = self.stuck >= self.stuck_threshold and self.cooldown == 0
        buttons[self.rescue_index] = int(requested and allowed)
        if buttons[self.rescue_index]:
            self.cooldown = self.cooldown_steps
            self.stuck = 0
            self.anchor = None
        return result


class ContinuousDriving(gym.ActionWrapper):
    """Two normalized continuous controls; all five buttons default to off.

    Policy actions are [throttle, steering] in [-1, 1]. Throttle is mapped to
    [0, 1]; steering stays in [-1, 1]. An inner recovery gate may pulse rescue.
    """

    def __init__(self, env):
        super().__init__(env)
        space = env.action_space
        if not isinstance(space, gym.spaces.Dict) or set(space.spaces) != {"continuous", "discrete"}:
            raise ValueError("ContinuousDriving expects the flattened hybrid STK action space")
        flattener = env.get_wrapper_attr("action_flattener")
        if flattener.continuous_keys != ["acceleration", "steer"] or flattener.discrete_keys != ["brake", "drift", "fire", "nitro", "rescue"]:
            raise ValueError("Unexpected STK control order")
        self.controls = space["continuous"]
        self.buttons = space["discrete"]
        self.action_space = gym.spaces.Box(-1., 1., shape=(2,), dtype=np.float32)

    def action(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("Expected two finite continuous controls")
        scaled = self.controls.low + (np.clip(action, -1, 1) + 1.) * .5 * (self.controls.high - self.controls.low)
        return {"continuous": scaled.astype(np.float32),
                "discrete": np.zeros_like(self.buttons.nvec, dtype=self.buttons.dtype)}
