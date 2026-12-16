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
        if not isinstance(space, gym.spaces.Dict) or set(space.spaces) != {
            "continuous",
            "discrete",
        }:
            raise ValueError(
                "ContinuousDriving expects the flattened hybrid STK action space"
            )
        flattener = env.get_wrapper_attr("action_flattener")
        if flattener.continuous_keys != [
            "acceleration",
            "steer",
        ] or flattener.discrete_keys != ["brake", "drift", "fire", "nitro", "rescue"]:
            raise ValueError("Unexpected STK control order")
        self.controls = space["continuous"]
        self.buttons = space["discrete"]
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    def action(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("Expected two finite continuous controls")
        scaled = self.controls.low + (np.clip(action, -1, 1) + 1.0) * 0.5 * (
            self.controls.high - self.controls.low
        )
        return {
            "continuous": scaled.astype(np.float32),
            "discrete": np.zeros_like(self.buttons.nvec, dtype=self.buttons.dtype),
        }


class ContinuousRacing(ContinuousDriving):
    """Normalized throttle/steer plus thresholded drift/nitro, in that order.

    A button is on strictly above zero. Brake/fire stay off; an inner recovery
    gate can still pulse rescue. Shared by SAC training and exported inference.
    """

    def __init__(self, env):
        super().__init__(env)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)

    def action(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (4,) or not np.isfinite(action).all():
            raise ValueError("Expected four finite controls: throttle, steer, drift, nitro")
        result = super().action(action[:2])
        result["discrete"][[1, 3]] = action[2:] > 0
        return result



class RacingHistory(ActionObservationWrapper):
    """Current numeric observation plus previous observation/executed-action pairs.

    History is newest first. Missing observations repeat the initial observation;
    missing actions are zero. Action history uses normalized throttle/steering
    and binary drift/nitro commands. It is not observation-normalized. Both the
    Gym step path and platform observation/action adapter use these same methods.
    """

    def __init__(self, env, steps=3):
        super().__init__(env)
        if type(steps) is not int or steps < 1:
            raise ValueError('History steps must be a positive integer')
        if not isinstance(env.action_space, gym.spaces.Box) or env.action_space.shape != (4,):
            raise ValueError('RacingHistory expects four normalized racing controls')
        from collections import deque
        self.steps = steps
        self._pairs = deque(maxlen=steps)
        self._current = self._initial = None
        original = env.observation_space
        continuous = original['continuous']
        discrete = original['discrete']
        self.observation_space = gym.spaces.Dict({
            **original.spaces,
            'continuous': gym.spaces.Box(np.tile(continuous.low, steps + 1),
                                         np.tile(continuous.high, steps + 1), dtype=np.float32),
            'discrete': gym.spaces.MultiDiscrete(np.tile(discrete.nvec, steps + 1),
                                                 start=np.tile(discrete.start, steps + 1)),
            'history_actions': gym.spaces.Box(np.tile(np.array([-1, -1, 0, 0], dtype=np.float32), steps),
                                              np.ones(4 * steps, dtype=np.float32)),
        })

    def reset(self, **kwargs):
        self._pairs.clear()
        self._current = self._initial = None
        return super().reset(**kwargs)

    def action(self, action):
        value = np.asarray(action, dtype=np.float32)
        if value.shape != (4,) or not np.isfinite(value).all():
            raise ValueError('Expected four finite racing controls')
        value = np.clip(value, -1, 1)
        if self._current is None:
            raise RuntimeError('History requires an observation before its first action')
        executed = value.copy()
        try:
            canonical = self.env.get_wrapper_attr('canonical_racing_action')
        except AttributeError:
            canonical = None
        if canonical is not None:
            executed = canonical(value)
        executed[2:] = executed[2:] > 0
        self._pairs.appendleft((self._current, executed))
        return value

    def observation(self, observation):
        current = {key: np.array(observation[key], copy=True) for key in ('continuous', 'discrete')}
        if self._initial is None:
            self._initial = current
        self._current = current
        pairs = list(self._pairs)
        pairs += [(self._initial, np.zeros(4, dtype=np.float32))] * (self.steps - len(pairs))
        extra = {key: np.array(value, copy=True) for key, value in observation.items()
                 if key not in ('continuous', 'discrete')}
        return {**extra, **{
            key: np.concatenate([current[key]] + [obs[key] for obs, _ in pairs])
            for key in ('continuous', 'discrete')
        }, 'history_actions': np.concatenate([action for _, action in pairs])}


REMOVABLE_POLICY_FIELDS = frozenset({'powerup_type', 'powerup_count', 'aux_ticks', 'front'})


def validate_policy_exclusions(fields):
    if (not isinstance(fields, (list, tuple)) or any(not isinstance(key, str) for key in fields)
            or len(set(fields)) != len(fields)):
        raise ValueError('exclude_observation_fields must be a list of unique field names')
    unknown = set(fields) - REMOVABLE_POLICY_FIELDS
    if unknown:
        raise ValueError(f'Unsupported policy observation exclusions: {sorted(unknown)}')


class PolicyObservationFilter(gym.ObservationWrapper):
    """Hide selected sensors from the policy AFTER safeguards read the full state.

    Masks are derived from PySTK's named, pre-flattened fields rather than fixed
    offsets. Other Dict fields (including safeguard state) pass through unchanged.
    Place this before RacingHistory so the same fields disappear from every frame.
    """

    def __init__(self, env, exclude):
        super().__init__(env)
        validate_policy_exclusions(exclude)
        flattener = env.get_wrapper_attr('observation_flattener')
        node = env
        while isinstance(node, gym.Wrapper):
            if vars(node).get('observation_flattener') is flattener:
                original = node.env.observation_space
                break
            node = node.env
        else:
            raise ValueError('PolicyObservationFilter requires the STK observation flattener')
        continuous = env.observation_space['continuous']
        discrete = env.observation_space['discrete']
        self.continuous_mask = np.ones(continuous.shape, dtype=bool)
        self.discrete_mask = np.ones(discrete.shape, dtype=bool)
        available = set(flattener.continuous_keys) | set(flattener.discrete_keys)
        missing = set(exclude) - available
        if missing:
            raise ValueError(f'Excluded observation fields are unavailable: {sorted(missing)}')
        for index, key in enumerate(flattener.continuous_keys):
            if key in exclude:
                self.continuous_mask[int(flattener.indices[index]):int(flattener.indices[index + 1])] = False
        offset = 0
        for key in flattener.discrete_keys:
            space = original[key]
            width = int(np.prod(space.shape)) if isinstance(space, gym.spaces.MultiDiscrete) else 1
            if key in exclude:
                self.discrete_mask[offset:offset + width] = False
            offset += width
        if offset != discrete.shape[0] or int(flattener.indices[-1]) != continuous.shape[0]:
            raise ValueError('Filter must be applied to a single full sensor frame, before history')
        self.observation_space = gym.spaces.Dict({**env.observation_space.spaces,
            'continuous': gym.spaces.Box(continuous.low[self.continuous_mask],
                                         continuous.high[self.continuous_mask], dtype=continuous.dtype),
            'discrete': gym.spaces.MultiDiscrete(discrete.nvec[self.discrete_mask],
                                                 start=discrete.start[self.discrete_mask], dtype=discrete.dtype)})

    def observation(self, observation):
        return {**observation,
                'continuous': np.array(observation['continuous'][self.continuous_mask], copy=True),
                'discrete': np.array(observation['discrete'][self.discrete_mask], copy=True)}
