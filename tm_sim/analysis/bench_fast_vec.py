import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import common
from common import PPO_KW, setup_torch
from fast_vec import FastTmnfVecEnv


def rss():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            return int(line.split()[1]) // 1024


def main():
    setup_torch()
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecMonitor
    for n, th in ((64, 4), (64, 8), (128, 8)):
        env = FastTmnfVecEnv("a01", n, thread_count=th)
        env.reset()
        t0 = time.time()
        for _ in range(300):
            env.step_async(np.full(n, 4))
            env.step_wait()
        raw = 300 * n / (time.time() - t0)
        kw = dict(PPO_KW, n_steps=128, batch_size=2048)
        model = PPO("MlpPolicy", VecMonitor(env), seed=0, verbose=0, device="cpu", **kw)
        t0 = time.time()
        model.learn(n * 128 * 3)
        print(f"n={n} threads={th}: env only {raw:.0f}/s, PPO learn {n*128*3/(time.time()-t0):.0f}/s, RSS {rss()} MB", flush=True)
        env.close()


if __name__ == "__main__":
    main()
