"""Replay a trained policy greedily and print the car state over the last decisions before the episode ends.

Used to diagnose where and why runs stall:
- A01 at 1711 m: `exp1_a01_s1_n12.zip`. The car leaves an elevated section on full gas + right and falls 55 m.
- A02 at 64.5 m: `exp1_a02_s1_fast20m_best.zip`. The car dithers in place at 0-3 km/h; with the 1 mm stuck threshold
  the episode never ends as stuck.

    PYTHONPATH=code code/external/TMNF-C/build/venv/bin/python tm_sim/analysis/replay_failure.py \
        --model results/tm_sim/exp1_a01_s1_n12.zip --track a01 --last 60 --every 3
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402

from common import make_env, setup_torch  # noqa: E402
from tmnf.env import _quat_to_matrix, discrete_to_keys  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--track", default="a01")
    p.add_argument("--last", type=int, default=60, help="decisions before the end to print")
    p.add_argument("--every", type=int, default=3)
    p.add_argument("--stuck-epsilon", type=float, default=0.001)
    args = p.parse_args()

    setup_torch()
    from stable_baselines3 import PPO

    model = PPO.load(args.model, device="cpu")
    env = make_env(args.track, seed=0, stuck_progress_epsilon=args.stuck_epsilon)
    obs, info = env.reset(seed=0)
    log = []
    while True:
        a, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(int(a))
        s = info["state"]
        v_car = _quat_to_matrix(s.rotation).T @ s.linear_velocity
        log.append((s.progress, np.linalg.norm(s.linear_velocity) * 3.6, v_car[2] * 3.6, s.lateral_offset,
                    s.track_half_width, int(s.wheel_contact.sum()), int(s.wheel_sliding.sum()), s.position.copy(),
                    int(a), s.centerline[2, :3].copy(), s.centerline[5, :3].copy()))
        if term or trunc:
            break
    print("termination", info["termination"], "episode ticks", info.get("episode_ticks"), "decisions", len(log))
    for p_m, spd, fwd, lat, hw, cont, sl, pos, a, c20, c80 in log[-args.last::args.every]:
        keys = "".join(k for k, on in zip("LRGB", discrete_to_keys(a)) if on) or "-"
        print(f"prog {p_m:7.1f}m spd {spd:5.0f}km/h fwd {fwd:6.0f} lat {lat:6.1f}/{hw:4.1f} wheels {cont} slide {sl} "
              f"pos ({pos[0]:6.0f},{pos[1]:5.1f},{pos[2]:6.0f}) keys {keys:<3} "
              f"centerline@20m {np.round(c20, 1)} @80m {np.round(c80, 1)}")


if __name__ == "__main__":
    main()
