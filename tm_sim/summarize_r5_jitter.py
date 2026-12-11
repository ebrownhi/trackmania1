"""Summarize Round 5 Request 2 (time-varying uniform in-order jitter on A01) with 95% two-level bootstrap CIs,
alongside the constant-delay 150 ms and 300 ms reference rows from `exp3_summary.json` (R4-ABLATION).

Updates `results/tm_sim/r5_jitter_a01.json` in place with a `"summary"` section and prints markdown tables.
"""

from __future__ import annotations

import json
import os

import numpy as np

import common  # noqa: F401
from common import OUT, save_json
from summarize_exp3 import cell, fmt

ARMS = [
    ("Nominal, 8-step history (3 seeds)", "A01 nominal",
     [f"exp1_a01_s{s}_fast20m_eps02_best.zip" for s in range(3)]),
    ("Latency DR, 8-step history (6 seeds)", "A01 DR 0-300 ms, hist 8",
     [f"exp1_a01_s{s}_h2dr30_best.zip" for s in range(6)]),
    ("Latency DR, a_{t-1} only (6 seeds)", "A01 DR 0-300 ms, hist 1",
     [f"exp1_a01_s{s}_h2dr30_h1_best.zip" for s in range(6)]),
]


def main():
    jitter_path = os.path.join(OUT, "r5_jitter_a01.json")
    data = json.load(open(jitter_path))
    res = data["results"]
    exp3 = json.load(open(os.path.join(OUT, "exp3_summary.json")))

    rng = np.random.default_rng(0)
    summary = {}
    for arm_label, exp3_key, models in ARMS:
        present = [m for m in models if m in res]
        if not present:
            continue
        cells = {}
        for jkey in ("0-150", "0-300"):
            per_seed_rows = [res[m][jkey] for m in present if jkey in res[m]]
            if not per_seed_rows:
                continue
            c = cell(per_seed_rows, rng)
            d_means = [r["realized_delay_ticks_mean"] * 10.0 for rows in per_seed_rows for r in rows]
            c["realized_delay_ms_mean"] = float(np.mean(d_means))
            cells[jkey] = c
        const_ref = {}
        if exp3_key in exp3:
            for ck in ("150", "300"):
                if ck in exp3[exp3_key]["cells"]:
                    const_ref[ck] = exp3[exp3_key]["cells"][ck]
        summary[arm_label] = {
            "models": present,
            "jitter_cells": cells,
            "constant_ref_cells": const_ref,
        }

    data["summary"] = summary
    save_json("r5_jitter_a01.json", data)

    print("### Finish rate [95% CI] (jitter vs constant-delay reference)\n")
    print("| Arm | Jitter [0, 150] ms | Const 150 ms (ref) | Jitter [0, 300] ms | Const 300 ms (ref) |")
    print("| --- | --- | --- | --- | --- |")
    for arm_label, s in summary.items():
        jc, rc = s["jitter_cells"], s["constant_ref_cells"]
        print(f"| {arm_label} | {fmt(jc['0-150'])} | {fmt(rc['150'])} | {fmt(jc['0-300'])} | {fmt(rc['300'])} |")

    print("\n### Mean finished race time (s) [95% CI] (jitter vs constant-delay reference)\n")
    print("| Arm | Jitter [0, 150] ms | Const 150 ms (ref) | Jitter [0, 300] ms | Const 300 ms (ref) |")
    print("| --- | --- | --- | --- | --- |")
    for arm_label, s in summary.items():
        jc, rc = s["jitter_cells"], s["constant_ref_cells"]
        print(f"| {arm_label} | {fmt(jc['0-150'], 'race_s')} | {fmt(rc['150'], 'race_s')} | "
              f"{fmt(jc['0-300'], 'race_s')} | {fmt(rc['300'], 'race_s')} |")

    print("\n### Per-seed finish rate (every seed, including failures)\n")
    print("| Arm | Seed | Jitter [0, 150] ms | Const 150 ms | Jitter [0, 300] ms | Const 300 ms |")
    print("| --- | --- | --- | --- | --- | --- |")
    for arm_label, s in summary.items():
        jc, rc = s["jitter_cells"], s["constant_ref_cells"]
        for i, m in enumerate(s["models"]):
            seed = m.split("_s")[1].split("_")[0]
            j150 = jc["0-150"]["finish_per_seed"][i]
            c150 = rc["150"]["finish_per_seed"][i]
            j300 = jc["0-300"]["finish_per_seed"][i]
            c300 = rc["300"]["finish_per_seed"][i]
            print(f"| {arm_label} | s{seed} | {j150:.2f} | {c150:.2f} | {j300:.2f} | {c300:.2f} |")

    print("\n### Realized mean delay after in-order clamping\n")
    for arm_label, s in summary.items():
        jc = s["jitter_cells"]
        print(f"- {arm_label}: [0, 150] ms -> mean {jc['0-150']['realized_delay_ms_mean']:.1f} ms; "
              f"[0, 300] ms -> mean {jc['0-300']['realized_delay_ms_mean']:.1f} ms")


if __name__ == "__main__":
    main()
