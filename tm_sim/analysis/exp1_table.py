"""One line per TM Exp 1 run: recipe, best progress, finishing evaluations, final greedy/sampled result.

    PYTHONPATH=code code/external/TMNF-C/build/venv/bin/python tm_sim/analysis/exp1_table.py
"""

from __future__ import annotations

import glob
import json
import os

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "tm_sim")


def main():
    for f in sorted(glob.glob(os.path.join(R, "exp1_*.json"))):
        d = json.load(open(f))
        c, a = d["curve"], d["args"]
        if not c:
            continue
        fin = [r for r in c if r["finished"]]
        fin_txt = (f"{len(fin)}/{len(c)} evals finished, best {min(r['race_s'] for r in fin):.2f}s"
                   if fin else f"0/{len(c)} evals finished")
        final = d.get("final", {})
        last = final.get("last", final) or {}
        end = (f"greedy {last['greedy']['progress']:.2f} {last['greedy']['termination']}, "
               f"sampled fin {last['sampled_finish_rate']:.1f}" if last else f"no final (stopped at {c[-1]['steps']:,})")
        print(f"{os.path.basename(f):<34} recipe={a.get('recipe', 'v1'):<3} fast={a.get('fast', False)!s:<5} "
              f"eps={a.get('stuck_epsilon', 0.001):<5} snap={a.get('snapshot_starts', False)!s:<5} "
              f"max_prog={max(r['progress'] for r in c):.2f} {fin_txt}; {end}")


if __name__ == "__main__":
    main()
