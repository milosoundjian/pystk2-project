"""Balanced episode sampling and explicit track control for evaluation."""

import gymnasium as gym
import numpy as np


class TrackSampler(gym.Wrapper):
    def __init__(self, env, tracks):
        super().__init__(env)
        available = sorted(env.unwrapped.TRACKS)
        self.tracks = available if tracks == "all" else list(tracks)
        if not self.tracks or len(set(self.tracks)) != len(self.tracks):
            raise ValueError("Tracks must be nonempty and unique")
        unknown = set(self.tracks) - set(available)
        if unknown:
            raise ValueError(f"Unknown tracks: {sorted(unknown)}")
        self._rng = np.random.default_rng()
        self._remaining = []
        self._forced_track = None

    def available_tracks(self):
        return self.tracks.copy()

    def set_track(self, track):
        if track is not None and track not in self.tracks:
            raise ValueError(f"Track {track!r} is outside this environment's track set")
        self._forced_track = track

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self._remaining = []
        if self._forced_track is not None:
            track = self._forced_track
        else:
            if not self._remaining:
                self._remaining = list(self._rng.permutation(self.tracks))
            track = self._remaining.pop()
        self.env.unwrapped.default_track = track
        observation, info = self.env.reset(seed=seed, options=options)
        return observation, {**info, "track": track}
