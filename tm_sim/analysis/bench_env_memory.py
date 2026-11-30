import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def rss():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            return int(line.split()[1]) // 1024


print("start", rss())
import numpy, gymnasium
print("numpy+gym", rss())
import common
print("common/tmnf", rss(), "torch loaded:", "torch" in sys.modules)
envs = []
for k in range(4):
    envs.append(common.make_env("a01", seed=k))
    print(f"after env {k+1}", rss())
