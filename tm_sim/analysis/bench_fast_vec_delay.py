"""Env throughput of fast_vec.FastTmnfVecEnv with and without per-tick action delay (64 envs, 2 threads).

    PYTHONPATH=code code/external/TMNF-C/build/venv/bin/python tm_sim/analysis/bench_fast_vec_delay.py
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402

from fast_vec import FastTmnfVecEnv  # noqa: E402


def bench(delay, n=64, steps=2000):
    env = FastTmnfVecEnv("a01", n, thread_count=2, stuck_progress_epsilon=0.02, delay_ticks=delay)
    env.reset()
    rng = np.random.default_rng(0)
    t = time.perf_counter()
    for _ in range(steps):
        env.step_async(np.where(rng.random(n) < 0.8, 4, rng.integers(0, 12, n)))
        env.step_wait()
    dt = time.perf_counter() - t
    env.close()
    return n * steps / dt


if __name__ == "__main__":
    for d in (None, (0, 30)):
        print(f"delay {d}: {bench(d):,.0f} env decisions/s")
