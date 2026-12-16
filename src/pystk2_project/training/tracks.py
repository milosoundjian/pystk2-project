"""Balanced episode sampling and explicit track control for evaluation."""

import gymnasium as gym
import numpy as np


EXCLUDED_TRACKS = frozenset({"minigolf", "mines", "stk_enterprise", "xr591"})


def resolve_tracks(tracks, available):
    """Apply mandatory competition exclusions to automatic and explicit sets."""
    available = sorted(set(available) - EXCLUDED_TRACKS)
    selected = (
        available
        if tracks == "all"
        else [track for track in tracks if track not in EXCLUDED_TRACKS]
    )
    if not selected:
        raise ValueError(
            "No eligible tracks remain after excluding minigolf, mines, stk_enterprise and xr591"
        )
    if len(set(selected)) != len(selected):
        raise ValueError("Tracks must be unique")
    unknown = set(selected) - set(available)
    if unknown:
        raise ValueError(f"Unknown or unavailable tracks: {sorted(unknown)}")
    return selected


class TrackSampler(gym.Wrapper):
    def __init__(self, env, tracks):
        super().__init__(env)
        self.tracks = resolve_tracks(tracks, env.unwrapped.TRACKS)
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
