"""Aggregate TM Exp 3 (delay cells) into finish rate and race time with 95% bootstrap CIs.

CIs are two-level bootstrap: resample seeds (policies) with replacement, then episodes within each resampled seed,
10,000 times. With many episodes this reduces to drone Exp 30's seed bootstrap; with 3 seeds and 30 episodes it also
carries the episode noise that a seed-only bootstrap would ignore. Race time is the mean over finished episodes.

    python tm_sim/summarize_exp3.py   (writes results/tm_sim/exp3_summary.json and prints markdown tables)
"""

from __future__ import annotations

import json
import os

import numpy as np

import common  # noqa: F401
from common import OUT, save_json

GROUPS = {  # name -> exp3 result file
    "A01 nominal": "exp3_a01_nominal.json",
    "A01 DR 0-300 ms, hist 8": "exp3_a01_h2dr30.json",
    "A01 DR 0-300 ms, hist 1": "exp3_a01_h2dr30_h1.json",
    "A01 nominal, hist 1": "exp3_a01_nominal_h1.json",
    "A02 nominal": "exp3_a02_nominal.json",
    # Round 4 item 7: final 20M checkpoints instead of the best greedy one at 0 ms
    "A01 nominal (final ckpt)": "exp3_a01_nominal_final.json",
    "A01 DR 0-300 ms, hist 8 (final ckpt)": "exp3_a01_h2dr30_final.json",
}
N_BOOT = 10_000


def boot(per_seed: list[np.ndarray], stat, rng) -> tuple[float, float]:
    vals = []
    for _ in range(N_BOOT):
        seeds = rng.integers(0, len(per_seed), len(per_seed))
        sample = np.concatenate([per_seed[s][rng.integers(0, len(per_seed[s]), len(per_seed[s]))] for s in seeds])
        v = stat(sample)
        if v is not None:
            vals.append(v)
    if not vals:
        return (None, None)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def cell(rows_per_seed: list[list[dict]], rng) -> dict:
    fin = [np.array([r["finished"] for r in rows], float) for rows in rows_per_seed]
    times = [np.array([r["race_s"] if r["finished"] else np.nan for r in rows], float) for rows in rows_per_seed]
    all_t = np.concatenate(times)
    mean_t = lambda x: float(np.nanmean(x)) if np.isfinite(x).any() else None  # noqa: E731
    return {
        "finish": float(np.concatenate(fin).mean()),
        "finish_ci": boot(fin, lambda x: float(x.mean()), rng),
        "finish_per_seed": [float(f.mean()) for f in fin],
        "race_s": mean_t(all_t),
        "race_s_ci": boot(times, mean_t, rng),
        "episodes": int(sum(len(f) for f in fin)),
    }


def fmt(c, key="finish", digits=2):
    if c[key] is None:
        return "–"
    lo, hi = c[f"{key}_ci"]
    return f"{c[key]:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def main():
    rng = np.random.default_rng(0)
    summary = {}
    for g, f in GROUPS.items():
        path = os.path.join(OUT, f)
        if not os.path.exists(path):
            continue
        res = json.load(open(path))["results"]
        delays = sorted({int(d) for m in res.values() for d in m})
        summary[g] = {"models": sorted(res), "cells": {
            str(d): cell([res[m][str(d)] for m in sorted(res) if str(d) in res[m]], rng) for d in delays}}
    save_json("exp3_summary.json", summary)
    for key, title, digits in (("finish", "Finish rate", 2), ("race_s", "Race time of finished runs (s)", 2)):
        delays = sorted({int(d) for s in summary.values() for d in s["cells"]})
        print(f"\n{title}, mean [95% CI]\n")
        print("| Policies | " + " | ".join(f"{d} ms" for d in delays) + " |")
        print("| --- |" + " --- |" * len(delays))
        for g, s in summary.items():
            print(f"| {g} | " + " | ".join(fmt(s["cells"][str(d)], key, digits) if str(d) in s["cells"] else ""
                                           for d in delays) + " |")


if __name__ == "__main__":
    main()
