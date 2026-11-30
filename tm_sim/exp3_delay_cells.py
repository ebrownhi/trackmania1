"""TM Exp 3: the cited action-delay cells with enough episodes for confidence intervals (next-steps items 4 and 5).

Each policy is evaluated on the per-env stack (`common.make_env`, InterfaceGapWrapper) at fixed action delays with
N sampled episodes (the stochastic policy, deterministic=False). Sampled rather than greedy because a greedy run is
one deterministic trajectory per condition and flips between finishing and crashing on A01 with small timing
changes. Per-episode rows are saved; `summarize_exp3.py` aggregates them with bootstrap CIs over seeds and episodes.

    PYTHONPATH=code code/external/TMNF-C/build/venv/bin/python tm_sim/exp3_delay_cells.py \
        --track a01 --name nominal_a01 --models results/tm_sim/exp1_a01_s{0,1,2}_fast20m_eps02_best.zip
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time

import common  # noqa: F401  (sys.path)
from common import HOLD_TICKS, OUT, InterfaceGapConfig, make_env, rollout, save_json, setup_torch


def job(args):
    model_path, track, delay_ticks, episodes, stuck_eps = args
    setup_torch()
    from stable_baselines3 import PPO

    model = PPO.load(model_path, device="cpu")
    hist = (model.observation_space.shape[0] - 61) // 12
    env = make_env(track, cfg=InterfaceGapConfig(hold_ticks=HOLD_TICKS, action_delay_ticks=delay_ticks), seed=0,
                   hist=hist, stuck_progress_epsilon=stuck_eps)
    rows = []
    for ep in range(episodes):
        r = rollout(model, env, seed=10_000 + ep, deterministic=False)
        rows.append({k: r[k] for k in ("finished", "race_s", "progress", "termination", "policy_steps")})
    env.close()
    return model_path, delay_ticks, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--track", required=True)
    p.add_argument("--name", required=True, help="output: results/tm_sim/exp3_<name>.json")
    p.add_argument("--delays-ms", type=int, nargs="+", default=[0, 100, 150, 200, 300])
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--workers", type=int, default=2, help="each worker holds torch + one env (~0.4 GB)")
    p.add_argument("--stuck-epsilon", type=float, default=0.001,
                   help="evaluation stuck rule. 0.001 (lenient, as in TM Exp 2 and closer to the live game, which "
                        "has no stuck cut-off) for every policy, whatever its training rule")
    args = p.parse_args()

    jobs = [(m, args.track, d // 10, args.episodes, args.stuck_epsilon) for m in args.models for d in args.delays_ms]
    t0, out = time.time(), {}
    with mp.get_context("forkserver").Pool(args.workers) as pool:
        for model_path, d, rows in pool.imap_unordered(job, jobs):
            key = os.path.basename(model_path)
            out.setdefault(key, {})[str(d * 10)] = rows
            fin = sum(r["finished"] for r in rows) / len(rows)
            print(f"{key:<44} {d * 10:>4} ms  finish {fin:.2f}  [{time.time() - t0:.0f}s]", flush=True)
            save_json(f"exp3_{args.name}.json", {"args": vars(args), "results": out})
    print(f"wrote {os.path.join(OUT, f'exp3_{args.name}.json')}")


if __name__ == "__main__":
    main()
