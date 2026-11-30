import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from common import make_env

env = make_env("a01", seed=0, snapshot_starts=True)
env.capture_episode_fraction = 1.0
rng = np.random.default_rng(0)
starts, episodes = [], 0
obs, info = env.reset()
for _ in range(20000):
    a = 4 if rng.random() < 0.7 else int(rng.integers(12))
    obs, r, term, trunc, info = env.step(a)
    if term or trunc:
        episodes += 1
        obs, info = env.reset()
        starts.append(float(info["state"].progress))
print("episodes", episodes, "pool", len(env.pool))
print("reset progress (m):", np.round(sorted(starts)[-10:], 1), "grid starts:", sum(s < 1 for s in starts))
