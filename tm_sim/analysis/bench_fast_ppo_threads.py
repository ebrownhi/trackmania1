import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common
from common import PPO_KW
from fast_vec import FastTmnfVecEnv
import torch


def main():
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecMonitor
    for th, mk in ((1, False), (3, False), (3, True)):
        torch.set_num_threads(th)
        torch.backends.mkldnn.enabled = mk
        env = FastTmnfVecEnv("a01", 64, thread_count=2)
        kw = dict(PPO_KW, n_steps=128, batch_size=2048)
        model = PPO("MlpPolicy", VecMonitor(env), seed=0, verbose=0, device="cpu", **kw)
        t0 = time.time(); model.learn(64 * 128); warm = time.time() - t0
        t0 = time.time()
        model.collect_rollouts(model.env, model._last_callback if hasattr(model, "_last_callback") else None, model.rollout_buffer, 128) if False else None
        t0 = time.time(); model.learn(64 * 128 * 3, reset_num_timesteps=False)
        total = time.time() - t0
        t0 = time.time(); model.train(); upd = time.time() - t0
        print(f"torch threads={th} mkldnn={mk}: learn {64*128*3/total:.0f}/s; one update {upd:.2f}s of {total/3:.2f}s per rollout", flush=True)
        env.close()


if __name__ == "__main__":
    main()
