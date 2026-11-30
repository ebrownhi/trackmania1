import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common
from common import PPO_KW, setup_torch


def rss_mb(pid):
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024


def main():
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecMonitor
    from vec import LightSubprocVecEnv
    setup_torch()
    venv = VecMonitor(LightSubprocVecEnv([("a01", i, {}) for i in range(16)], envs_per_worker=4))
    model = PPO("MlpPolicy", venv, seed=0, verbose=0, device="cpu", **PPO_KW)
    t0 = time.time()
    model.learn(4096 * 8)
    dt = time.time() - t0
    print(f"learn {4096*8/dt:.0f} steps/s; main RSS {rss_mb(os.getpid()):.0f} MB; workers",
          [round(rss_mb(p.pid)) for p in venv.venv.procs], "MB")
    print("episodes seen", len(model.ep_info_buffer), list(model.ep_info_buffer)[:2])
    venv.close()


if __name__ == "__main__":
    main()
