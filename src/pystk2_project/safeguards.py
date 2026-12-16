"""Stateful racing safeguards shared by Gym training and platform inference."""

import math

import gymnasium as gym
import numpy as np
from pystk2_gymnasium.definitions import ActionObservationWrapper

from .observations import ContinuousRacing


def validate_safeguards(options):
    allowed = {'enabled', 'drift_on', 'drift_off', 'stuck_steps', 'cooldown_steps',
               'min_progress', 'speed_threshold'}
    if set(options) - allowed:
        raise ValueError('Unknown safeguard settings')
    if not isinstance(options.get('enabled', False), bool):
        raise ValueError('safeguards.enabled must be a boolean')
    for key in ('stuck_steps', 'cooldown_steps'):
        value = options.get(key, {'stuck_steps': 50, 'cooldown_steps': 150}[key])
        if type(value) is not int or value < 1:
            raise ValueError(f'safeguards.{key} must be a positive integer')
    on, off = options.get('drift_on', 0.2), options.get('drift_off', -0.2)
    if not (math.isfinite(on) and math.isfinite(off) and -1 <= off < on <= 1):
        raise ValueError('Require -1 <= drift_off < drift_on <= 1')
    for key in ('min_progress', 'speed_threshold'):
        value = options.get(key, 1.0)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'safeguards.{key} must be finite and positive')


class DrivingSafeguards(ActionObservationWrapper):
    """Four-control mapping with drift hysteresis, nitro gating and recovery.

    State advances only in observation()/action(), including when called through
    the platform adapter (which does not call step()). The extra observation is
    [drift_command, stalled_fraction, cooldown_fraction, progress_since_anchor].
    Countdown observations never accumulate stalled time. Recovery requires
    sustained speed below the threshold and insufficient net forward progress.
    """

    def __init__(self, env, drift_on=0.2, drift_off=-0.2, stuck_steps=50,
                 cooldown_steps=150, min_progress=1.0, speed_threshold=1.0):
        super().__init__(env)
        validate_safeguards(dict(drift_on=drift_on, drift_off=drift_off,
                                stuck_steps=stuck_steps, cooldown_steps=cooldown_steps,
                                min_progress=min_progress, speed_threshold=speed_threshold))
        self.mapper = ContinuousRacing(env)
        self.action_space = self.mapper.action_space
        self.observation_space = gym.spaces.Dict({**env.observation_space.spaces,
            'safeguards': gym.spaces.Box(
                np.array([0, 0, 0, -np.inf], dtype=np.float32),
                np.array([1, 1, 1, np.inf], dtype=np.float32))})
        self.drift_on, self.drift_off = drift_on, drift_off
        self.stuck_threshold, self.cooldown_steps = stuck_steps, cooldown_steps
        self.min_progress, self.speed_threshold = min_progress, speed_threshold
        flattener = env.get_wrapper_attr('observation_flattener')
        def field(name):
            index = flattener.continuous_keys.index(name)
            return slice(int(flattener.indices[index]), int(flattener.indices[index + 1]))
        self.distance_slice, self.velocity_slice, self.energy_slice = (
            field(name) for name in ('distance_down_track', 'velocity', 'energy'))
        # MultiDiscrete fields can occupy multiple positions before phase.
        # Find its offset in the pre-flattened space, rather than assuming that
        # discrete_keys.index('phase') equals the flattened categorical index.
        node = env
        while isinstance(node, gym.Wrapper):
            if vars(node).get('observation_flattener') is flattener:
                original = node.env.observation_space
                self.phase_index = sum(
                    int(np.prod(original[key].shape)) if isinstance(original[key], gym.spaces.MultiDiscrete) else 1
                    for key in flattener.discrete_keys[:flattener.discrete_keys.index('phase')])
                break
            node = node.env
        else:
            raise ValueError('DrivingSafeguards requires the STK observation flattener')
        self._clear()

    def _clear(self):
        self.drifting = False
        self.stuck = self.cooldown = 0
        self.anchor = None
        self.progress = 0.0
        self.energy = 0.0
        self.speed = float('inf')
        self.active = False

    def reset(self, **kwargs):
        self._clear()
        return super().reset(**kwargs)

    def canonical_racing_action(self, action):
        """Pure preview of the four executed commands, for accurate history."""
        value = np.asarray(action, dtype=np.float32)
        if value.shape != (4,) or not np.isfinite(value).all():
            raise ValueError('Expected four finite racing controls')
        value = np.clip(value, -1, 1).copy()
        drifting = self.drifting
        if value[2] > np.float32(self.drift_on):
            drifting = True
        elif value[2] < np.float32(self.drift_off):
            drifting = False
        value[2] = 1.0 if drifting else -1.0
        value[3] = 1.0 if value[3] > 0 and self.energy > 0 else -1.0
        return value

    def action(self, action):
        value = self.canonical_racing_action(action)
        self.drifting = bool(value[2] > 0)
        result = self.mapper.action(value)
        rescue = (self.active and self.speed < self.speed_threshold
                  and self.stuck >= self.stuck_threshold and self.cooldown == 0)
        result['discrete'][4] = int(rescue)
        if rescue:
            self.cooldown = self.cooldown_steps
            self.stuck = 0
            self.anchor = None
            self.progress = 0.0
        return result

    def observation(self, observation):
        raw = np.asarray(observation['continuous'])
        distance = float(raw[self.distance_slice][0])
        self.speed = float(np.linalg.norm(raw[self.velocity_slice]))
        self.energy = float(raw[self.energy_slice][0])
        if not np.isfinite([distance, self.speed, self.energy]).all():
            raise ValueError('Non-finite safeguard sensor values')
        # PySTK Gym phases: ready=0, set=1, go=2, race=3.
        active = int(observation['discrete'][self.phase_index]) >= 2
        self.cooldown = max(self.cooldown - 1, 0)
        if (not active or not self.active or self.anchor is None
                or self.speed >= self.speed_threshold):
            self.anchor = distance
            self.stuck = 0
        elif distance - self.anchor >= self.min_progress:
            self.anchor = distance
            self.stuck = 0
        else:
            self.stuck += 1
        self.progress = distance - self.anchor
        self.active = active
        return {**observation, 'safeguards': np.array([
            float(self.drifting), min(self.stuck / self.stuck_threshold, 1.0),
            self.cooldown / self.cooldown_steps, self.progress], dtype=np.float32)}
