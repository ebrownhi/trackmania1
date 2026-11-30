import time
import numpy as np
from tmnf import TmnfRacingEnv, InterfaceGapWrapper, InterfaceGapConfig, ActionHistoryWrapper


def make(track="a01", seed=0):
    return ActionHistoryWrapper(InterfaceGapWrapper(TmnfRacingEnv(track), InterfaceGapConfig(hold_ticks=5), seed=seed), 8)


if __name__ == "__main__":
    env = make()
    obs, _ = env.reset(seed=0)
    rng = np.random.default_rng(0)
    t0, n, rews, ep_ret, ends = time.time(), 0, [], 0.0, []
    while n < 20000:
        a = 4 if rng.random() < 0.6 else int(rng.integers(12))
        obs, r, term, trunc, info = env.step(a)
        rews.append(r); ep_ret += r; n += 1
        if term or trunc:
            ends.append((info["termination"], info["episode_ticks"], round(ep_ret, 2)))
            ep_ret = 0.0
            env.reset()
    dt = time.time() - t0
    print(f"single env: {n/dt:.0f} policy steps/s ({5*n/dt:.0f} ticks/s)")
    print("reward per step: mean %.4f max %.4f min %.4f" % (np.mean(rews), np.max(rews), np.min(rews)))
    print("episodes:", ends[:10], "n", len(ends))
    print("max_race_ticks", env.unwrapped.max_race_ticks, "route", env.unwrapped.route_length)

    from stable_baselines3.common.vec_env import SubprocVecEnv
    for k in (8, 12):
        venv = SubprocVecEnv([lambda i=i: make(seed=i) for i in range(k)])
        venv.reset()
        t0 = time.time()
        for _ in range(1000):
            venv.step(np.full(k, 4))
        dt = time.time() - t0
        print(f"SubprocVecEnv {k}: {1000*k/dt:.0f} policy steps/s")
        venv.close()
