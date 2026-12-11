"""TM Exp 3: the cited action-delay cells (and Round 5 time-varying jitter cells) with enough episodes for CIs.

Each policy is evaluated on the per-env stack (`common.make_env`, InterfaceGapWrapper) at fixed action delays or
per-decision uniform in-order jitter with N sampled episodes (the stochastic policy, deterministic=False). Sampled
rather than greedy because a greedy run is one deterministic trajectory per condition and flips between finishing and
crashing on A01 with small timing changes. Per-episode rows are saved; `summarize_exp3.py` (fixed delays) or
`summarize_r5_jitter.py` (jitter) aggregates them with bootstrap CIs over seeds and episodes.

Fixed-delay usage:
    PYTHONPATH=code code/external/TMNF-C/build/venv/bin/python tm_sim/exp3_delay_cells.py \
        --track a01 --name nominal_a01 --models results/tm_sim/exp1_a01_s{0,1,2}_fast20m_eps02_best.zip

Round 5 time-varying jitter usage (uniform in [0, D] ms per decision, in-order):
    PYTHONPATH=code code/external/TMNF-C/build/venv/bin/python tm_sim/exp3_delay_cells.py \
        --track a01 --out r5_jitter_a01.json --jitter-max-ms 150 300 --models ...
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time

import numpy as np

import common  # noqa: F401  (sys.path)
from common import HOLD_TICKS, OUT, InterfaceGapConfig, make_env, rollout, save_json, setup_torch


def rollout_with_delay_stats(policy, env, seed: int = 0, deterministic: bool = False, max_steps: int = 100_000) -> dict:
    obs, info = env.reset(seed=seed)
    route = float(env.unwrapped.route_length)
    ret, best, steps, delays = 0.0, 0.0, 0, []
    while steps < max_steps:
        a, _ = policy.predict(obs, deterministic=deterministic)
        obs, r, term, trunc, info = env.step(int(a))
        ret += r
        steps += 1
        delays.append(int(info.get("command_slip_ticks", 0)))
        best = max(best, float(info["state"].progress))
        if term or trunc:
            break
    d_arr = np.asarray(delays, dtype=np.float64) if delays else np.zeros(1)
    return {
        "finished": bool(info.get("finished", False)),
        "race_s": int(info.get("episode_ticks", 0)) / 100.0 if info.get("finished") else None,
        "progress": best / route,
        "termination": info.get("termination", "running"),
        "policy_steps": steps,
        "realized_delay_ticks_mean": float(d_arr.mean()),
        "realized_delay_ticks_max": int(d_arr.max()),
    }


def job(args):
    model_path, track, mode, delay_ticks, episodes, stuck_eps = args
    setup_torch()
    from stable_baselines3 import PPO

    model = PPO.load(model_path, device="cpu")
    hist = (model.observation_space.shape[0] - 61) // 12
    if mode == "jitter":
        cfg = InterfaceGapConfig(
            hold_ticks=HOLD_TICKS,
            delay_uniform_min_ticks=0,
            delay_uniform_max_ticks=delay_ticks,
        )
        cell_key = f"0-{delay_ticks * 10}"
    else:
        cfg = InterfaceGapConfig(hold_ticks=HOLD_TICKS, action_delay_ticks=delay_ticks)
        cell_key = str(delay_ticks * 10)
    env = make_env(track, cfg=cfg, seed=0, hist=hist, stuck_progress_epsilon=stuck_eps)
    rows = []
    for ep in range(episodes):
        if mode == "jitter":
            rows.append(rollout_with_delay_stats(model, env, seed=10_000 + ep, deterministic=False))
        else:
            r = rollout(model, env, seed=10_000 + ep, deterministic=False)
            rows.append({k: r[k] for k in ("finished", "race_s", "progress", "termination", "policy_steps")})
    env.close()
    return model_path, cell_key, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--track", required=True)
    p.add_argument("--name", default=None, help="output: results/tm_sim/exp3_<name>.json (unless --out is set)")
    p.add_argument("--out", default=None, help="exact output filename inside results/tm_sim/")
    p.add_argument("--delays-ms", type=int, nargs="+", default=[0, 100, 150, 200, 300])
    p.add_argument("--jitter-max-ms", type=int, nargs="+", default=None,
                   help="Round 5 time-varying jitter: redraw delay uniformly in [0, D] ms per decision, in-order")
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--workers", type=int, default=2, help="each worker holds torch + one env (~0.4 GB)")
    p.add_argument("--stuck-epsilon", type=float, default=0.001,
                   help="evaluation stuck rule. 0.001 (lenient, as in TM Exp 2 and closer to the live game, which "
                        "has no stuck cut-off) for every policy, whatever its training rule")
    args = p.parse_args()
    if not args.out and not args.name:
        p.error("provide either --name or --out")
    out_name = args.out or f"exp3_{args.name}.json"

    if args.jitter_max_ms is not None:
        jobs = [(m, args.track, "jitter", d // 10, args.episodes, args.stuck_epsilon)
                for m in args.models for d in args.jitter_max_ms]
    else:
        jobs = [(m, args.track, "fixed", d // 10, args.episodes, args.stuck_epsilon)
                for m in args.models for d in args.delays_ms]

    t0, out = time.time(), {}
    with mp.get_context("forkserver").Pool(args.workers) as pool:
        for model_path, cell_key, rows in pool.imap_unordered(job, jobs):
            key = os.path.basename(model_path)
            out.setdefault(key, {})[cell_key] = rows
            fin = sum(r["finished"] for r in rows) / len(rows)
            fin_times = [r["race_s"] for r in rows if r["finished"] and r["race_s"] is not None]
            t_str = f"{np.mean(fin_times):.2f}s" if fin_times else "–"
            print(f"{key:<44} {cell_key:>6} ms  finish {fin:.2f}  race {t_str:<7} [{time.time() - t0:.0f}s]", flush=True)
            save_json(out_name, {"args": vars(args), "results": out})
    print(f"wrote {os.path.join(OUT, out_name)}")


if __name__ == "__main__":
    main()
