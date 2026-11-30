import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common
from common import PPO_KW, make_env
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv


def main():
    torch.set_num_threads(1)
    for mk in (True, False):
        torch.backends.mkldnn.enabled = mk
        net = torch.nn.Sequential(torch.nn.Linear(157, 256), torch.nn.Tanh(), torch.nn.Linear(256, 256))
        x = torch.randn(10, 157)
        with torch.no_grad():
            for _ in range(20): net(x)
            t0 = time.time()
            for _ in range(1000): net(x)
        print(f"mkldnn={mk}: {(time.time()-t0):.3f} ms/fwd")
    torch.backends.mkldnn.enabled = False
    for n in (16, 32):
        venv = SubprocVecEnv([lambda i=i: make_env("a01", seed=i) for i in range(n)])
        kw = dict(PPO_KW, n_steps=256)
        model = PPO("MlpPolicy", venv, seed=0, verbose=0, device="cpu", **kw)
        t0 = time.time()
        model.learn(n * 256 * 4)
        print(f"n_envs {n}: learn {n*256*4/(time.time()-t0):.0f} steps/s")
        venv.close()


if __name__ == "__main__":
    main()
