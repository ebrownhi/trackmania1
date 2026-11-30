"""Training-only snapshot starts (TMNF-C's own PPO recipe, tmnf_rl config defaults).

A fraction of training resets restart from exact native snapshots of the agent's own earlier trajectories,
so hard sections (A01's ~1711 m stall) get many attempts. Snapshots are captured every
`capture_interval_ticks` in a fraction of episodes; on a failed episode the last
`prefailure_exclusion_ticks` before the failure are dropped (no starts in unrecoverable states).
Evaluation never uses this wrapper: it always starts from the grid.
"""

from __future__ import annotations

import random
from collections import deque

import gymnasium as gym


class SnapshotStartWrapper(gym.Wrapper):
    def __init__(self, env, start_fraction=0.5, capture_interval_ticks=100, capture_episode_fraction=0.25,
                 prefailure_exclusion_ticks=200, pool_size=256, seed=0):
        super().__init__(env)
        self.start_fraction = start_fraction
        self.capture_interval_ticks = capture_interval_ticks
        self.capture_episode_fraction = capture_episode_fraction
        self.prefailure_exclusion_ticks = prefailure_exclusion_ticks
        self.pool = deque(maxlen=pool_size)
        self.rng = random.Random(seed)
        self._pending, self._capturing, self._ticks, self._next_capture = [], False, 0, 0

    def reset(self, **kwargs):
        options = dict(kwargs.pop("options", None) or {})
        if self.pool and self.rng.random() < self.start_fraction:
            options["snapshot"] = self.rng.choice(self.pool)
        obs, info = self.env.reset(options=options or None, **kwargs)
        self._pending, self._ticks = [], 0
        self._capturing = self.rng.random() < self.capture_episode_fraction
        self._next_capture = self.capture_interval_ticks
        return obs, info

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        self._ticks = int(info.get("ticks", self._ticks + 1))
        if term or trunc:
            if self._capturing:
                if info.get("finished"):
                    keep = self._pending
                else:
                    cutoff = self._ticks - self.prefailure_exclusion_ticks
                    keep = [s for t, s in self._pending if t <= cutoff]
                    keep = [(0, s) for s in keep]
                self.pool.extend(s for _, s in keep)
            self._pending = []
        elif self._capturing and self._ticks >= self._next_capture:
            self._pending.append((self._ticks, self.env.unwrapped.capture()))
            self._next_capture += self.capture_interval_ticks
        return obs, reward, term, trunc, info
