"""TM Exp 2: a frozen nominal TMNF-C policy across interface gaps (TMNF-C side of the gap ladder).

The physics is identical in every condition (Δf ≡ 0); only the interface changes. This is the
Trackmania analogue of drone Exp 2/4b: how far does each interface gap alone move a nominal policy?

    PYTHONPATH=code code/external/TMNF-C/build/venv/bin/python tm_sim/exp2_gap_ladder_eval.py \
        --model results/tm_sim/exp1_a01_s0_pilot.zip --track a01
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np

import common  # noqa: F401  (sys.path)
from common import HOLD_TICKS, InterfaceGapConfig, make_env, rollout, save_json, setup_torch

BASE = InterfaceGapConfig(hold_ticks=HOLD_TICKS)

CONDITIONS = {
    **{f"delay_{d * 10}ms": BASE.with_(action_delay_ticks=d) for d in (0, 1, 2, 3, 5, 7, 10, 15, 20, 30)},
    "jitter_30pct_le30ms@50ms": BASE.with_(action_delay_ticks=5, jitter_prob=0.3, jitter_max_ticks=3),
    "input_drop_5pct": BASE.with_(input_drop_prob=0.05),
    "input_drop_20pct": BASE.with_(input_drop_prob=0.20),
    **{f"obs_delay_{d * 10}ms": BASE.with_(obs_delay_ticks=d) for d in (2, 5, 10)},
    "obs_dropout_10pct": BASE.with_(obs_dropout_prob=0.10),
    "obs_dropout_30pct": BASE.with_(obs_dropout_prob=0.30),
    # A guessed "real-time live game" combination (not measured yet; rung (c) will measure it).
    "combo_guess": BASE.with_(action_delay_ticks=3, jitter_prob=0.2, jitter_max_ticks=2, input_drop_prob=0.02,
                              obs_delay_ticks=2, obs_dropout_prob=0.05),
}


def summarize(runs):
    fin = [r for r in runs if r["finished"]]
    return {
        "finish_rate": len(fin) / len(runs),
        "mean_progress": float(np.mean([r["progress"] for r in runs])),
        "mean_race_s": float(np.mean([r["race_s"] for r in fin])) if fin else None,
        "best_race_s": float(min(r["race_s"] for r in fin)) if fin else None,
        "terminations": sorted({r["termination"] for r in runs}),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--track", default="a01")
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--tag", default="")
    args = p.parse_args()

    from stable_baselines3 import PPO

    setup_torch()
    model = PPO.load(args.model, device="cpu")
    stem = os.path.splitext(os.path.basename(args.model))[0]
    out_name = f"exp2_{stem}_{args.track}{args.tag}.json"
    results, t0 = {}, time.time()
    for name, cfg in CONDITIONS.items():
        env = make_env(args.track, cfg=cfg, seed=0)
        greedy = [rollout(model, env, seed=s, deterministic=True) for s in range(args.episodes)]
        sampled = [rollout(model, env, seed=100 + s, deterministic=False) for s in range(args.episodes)]
        env.close()
        results[name] = {"cfg": cfg.__dict__, "greedy": summarize(greedy), "sampled": summarize(sampled)}
        g, s = results[name]["greedy"], results[name]["sampled"]
        print(f"{name:<26} greedy fin {g['finish_rate']:.2f} prog {g['mean_progress']:.2f} race {g['mean_race_s']}"
              f" | sampled fin {s['finish_rate']:.2f} prog {s['mean_progress']:.2f} race {s['mean_race_s']}"
              f"  [{time.time() - t0:.0f}s]", flush=True)
        save_json(out_name, {"args": vars(args), "results": results})


if __name__ == "__main__":
    main()
