import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common
from common import PPO_KW, make_env
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv

def main():
    for threads in (1, 4):
        torch.set_num_threads(threads)
        for kind in ("subproc", "dummy"):
            V = SubprocVecEnv if kind == "subproc" else DummyVecEnv
            venv = V([lambda i=i: make_env("a01", seed=i) for i in range(10)])
            model = PPO("MlpPolicy", venv, seed=0, verbose=0, device="cpu", **PPO_KW)
            t0 = time.time()
            model.learn(20480)
            t_all = time.time() - t0
            # rollout only
            t0 = time.time()
            obs = venv.reset()
            for _ in range(1024):
                a, _ = model.predict(obs)
                obs, *_ = venv.step(a)
            t_roll = time.time() - t0
            t0 = time.time()
            with torch.no_grad():
                ob = torch.as_tensor(obs)
                for _ in range(1024):
                    model.policy(ob)
            t_fwd = time.time() - t0
            print(f"threads {threads} {kind}: learn {20480/t_all:.0f} steps/s, predict+step {10240/t_roll:.0f}/s, fwd {1024/t_fwd:.0f}/s")
            venv.close()

if __name__ == '__main__':
    main()
