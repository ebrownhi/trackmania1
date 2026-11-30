"""Aggregate TM Exp 2 (gap ladder) across trained policies: sampled finish rate per condition, per track.

Greedy rows are one deterministic trajectory each and flip on small timing changes on A01 (A01 s1 fails greedy at
20 ms but finishes at 200 ms), so the sampled finish rate over 8 episodes is the robust metric.

    python tm_sim/summarize_exp2.py   (writes results/tm_sim/exp2_summary.json and prints a markdown table)
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np

import common  # noqa: F401
from common import OUT, save_json

# One policy per seed (3 per track), all trained on one recipe: fast trainer, 20M decisions, 2 cm stuck rule.
POLICIES = {f"{t.upper()} s{s}": f"exp2_exp1_{t}_s{s}_fast20m_eps02_best_{t}.json"
            for t in ("a01", "a02") for s in range(3)}
# The earlier mixed set (1 mm and 2 cm rules; A02 seed 0 counted twice, at 3M and at 10M) is kept for reference in
# results/tm_sim/exp2_summary_mixed_recipes.json.


def main():
    data = {k: json.load(open(os.path.join(OUT, f)))["results"] for k, f in POLICIES.items()}
    conditions = list(next(iter(data.values())).keys())
    rows = {}
    for c in conditions:
        row = {}
        for track in ("A01", "A02"):
            pols = [k for k in data if k.startswith(track)]
            fin = [data[k][c]["sampled"]["finish_rate"] for k in pols]
            base = [data[k]["delay_0ms"]["sampled"]["mean_race_s"] for k in pols]
            times = [data[k][c]["sampled"]["mean_race_s"] for k in pols]
            rel = [t / b - 1 for t, b in zip(times, base) if t is not None and b]
            greedy = [data[k][c]["greedy"]["finish_rate"] for k in pols]
            row[track] = {"sampled_finish_mean": float(np.mean(fin)), "sampled_finish_min": float(np.min(fin)),
                          "time_cost_mean": float(np.mean(rel)) if rel else None,
                          "greedy_finish_mean": float(np.mean(greedy)), "n_policies": len(pols)}
        rows[c] = row
    save_json("exp2_summary.json", {"policies": POLICIES, "rows": rows})
    print("| Condition | A01 sampled finish (mean / worst of 3) | A01 time cost | A02 sampled finish (mean / worst of 3) | A02 time cost |")
    print("| --- | --- | --- | --- | --- |")
    for c, r in rows.items():
        a, b = r["A01"], r["A02"]
        tc = lambda x: "—" if x["time_cost_mean"] is None else f"{100 * x['time_cost_mean']:+.0f}%"  # noqa: E731
        print(f"| {c} | {a['sampled_finish_mean']:.2f} / {a['sampled_finish_min']:.2f} | {tc(a)} | "
              f"{b['sampled_finish_mean']:.2f} / {b['sampled_finish_min']:.2f} | {tc(b)} |")


if __name__ == "__main__":
    main()
