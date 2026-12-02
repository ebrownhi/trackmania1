"""History ablation (TRACKMANIA_REQUESTS items 1-3): per-seed learning outcome and TM Exp 3 finish rates per arm.

Learning failure = the seed's best greedy evaluation during training never finished the track (primary number).
Robustness = TM Exp 3 sampled finish rate per seed and delay (30 episodes each), for every seed including failures.

    PYTHONPATH=code code/external/TMNF-C/build/venv/bin/python tm_sim/summarize_ablation.py
"""

from __future__ import annotations

import json
import os

import common  # noqa: F401
from common import OUT, save_json

ARMS = {  # arm -> (exp1 tag, exp3 file, seeds)
    "Latency DR, 8-step history": ("_h2dr30", "exp3_a01_h2dr30.json", range(6)),
    "Latency DR, a_{t-1} only": ("_h2dr30_h1", "exp3_a01_h2dr30_h1.json", range(6)),
    "Nominal (d = 0), 8-step history": ("_fast20m_eps02", "exp3_a01_nominal.json", range(3)),
    "Nominal (d = 0), a_{t-1} only": ("_fast20m_eps02_h1", "exp3_a01_nominal_h1.json", range(3)),
}


def main():
    out = {}
    for arm, (tag, exp3_file, seeds) in ARMS.items():
        exp3_path = os.path.join(OUT, exp3_file)
        exp3 = json.load(open(exp3_path))["results"] if os.path.exists(exp3_path) else {}
        rows = []
        for s in seeds:
            name = f"exp1_a01_s{s}{tag}"
            path = os.path.join(OUT, f"{name}.json")
            if not os.path.exists(path):
                rows.append({"seed": s, "status": "not trained"})
                continue
            d = json.load(open(path))
            done = "final" in d
            best = (d.get("best") or {}).get("result") or {}
            curve = d["curve"]
            fin = [r for r in curve if r["finished"]]
            row = {"seed": s, "status": "done" if done else f"running ({curve[-1]['steps'] // 10**6}M)",
                   "learned": bool(fin), "first_finish_M": fin[0]["steps"] // 10**6 if fin else None,
                   "best_greedy_race_s": min(r["race_s"] for r in fin) if fin else None,
                   "max_progress": max(r["progress"] for r in curve)}
            cells = exp3.get(f"{name}_best.zip", {})
            row["exp3_finish"] = {dl: sum(r["finished"] for r in rs) / len(rs) for dl, rs in cells.items()}
            rows.append(row)
        trained = [r for r in rows if r.get("status") == "done"]
        out[arm] = {"seeds": rows, "learned": sum(r["learned"] for r in trained), "trained": len(trained)}
    save_json("ablation_summary.json", out)
    delays = ["0", "100", "150", "200", "300"]
    print("| Arm | Seeds learned (best greedy run finishes) |")
    print("| --- | --- |")
    for arm, a in out.items():
        print(f"| {arm} | {a['learned']} of {a['trained']} |")
    print("\n| Arm | Seed | Learned | Best greedy (s) | " + " | ".join(f"{d} ms" for d in delays) + " |")
    print("| --- | --- | --- | --- |" + " --- |" * len(delays))
    for arm, a in out.items():
        for r in a["seeds"]:
            if "learned" not in r:
                print(f"| {arm} | s{r['seed']} | {r['status']} | | " + " | ".join("" for _ in delays) + " |")
                continue
            f = r["exp3_finish"]
            print(f"| {arm} | s{r['seed']} | {'yes' if r['learned'] else 'no'}"
                  f"{'' if r['status'] == 'done' else ' (' + r['status'] + ')'} | {r['best_greedy_race_s'] or '–'} | "
                  + " | ".join(f"{f[d]:.2f}" if d in f else "" for d in delays) + " |")


if __name__ == "__main__":
    main()
