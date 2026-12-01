"""Round-4 items 2-3: live-game finish rates next to the TMNF-C source (TM Exp 3) for the same policies and delays.

Live: tm_sim/live_eval.py, real time, 10 sampled episodes per policy and cell. Source: TM Exp 3, 30 sampled
episodes per policy and cell. Both: 3 seeds per arm, 95% two-level bootstrap CIs (seeds, then episodes).

    PYTHONPATH=code code/external/TMNF-C/build/venv/bin/python tm_sim/summarize_live.py
"""

from __future__ import annotations

import json
import os

import numpy as np

import common  # noqa: F401
from common import OUT, save_json
from summarize_exp3 import cell, fmt

ARMS = {  # name -> (live file, model-name filter, source exp3 file)
    "A02 nominal": ("live_a02_nominal.json", "fast20m_eps02", "exp3_a02_nominal.json"),
    "A01 nominal": ("live_a01_nominal_dr.json", "fast20m_eps02", "exp3_a01_nominal.json"),
    "A01 latency DR (hist 8)": ("live_a01_nominal_dr.json", "h2dr30", "exp3_a01_h2dr30.json"),
}


def main():
    rng = np.random.default_rng(0)
    summary = {}
    for arm, (live_f, filt, src_f) in ARMS.items():
        live = json.load(open(os.path.join(OUT, live_f)))["results"]
        src = json.load(open(os.path.join(OUT, src_f)))["results"]
        models = sorted(m for m in live if filt in m and not ("h2dr30" in m and filt != "h2dr30"))
        delays = sorted({int(d) for m in models for d in live[m]})
        rows = {}
        for d in delays:
            per_live = [live[m][str(d)] for m in models if str(d) in live[m]]
            per_src = [src[m][str(d)] for m in models if m in src and str(d) in src[m]]
            measured = [r["delay_ticks_mean"] * 10 for rs in per_live for r in rs]
            rows[str(d)] = {"live": cell(per_live, rng), "source": cell(per_src, rng) if per_src else None,
                            "live_measured_delay_ms_mean": float(np.mean(measured)),
                            "live_late_tick_fraction": float(np.mean([r["late_ticks"] / max(r["ticks"], 1)
                                                                      for rs in per_live for r in rs]))}
        summary[arm] = {"models": models, "cells": rows}
    save_json("live_summary.json", summary)
    print("| Arm | Injected delay | Measured delay | Live finish [95% CI] | Source finish [95% CI] | "
          "Live race time (s) | Source race time (s) |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for arm, s in summary.items():
        for d, c in s["cells"].items():
            src = c["source"]
            print(f"| {arm} | {d} ms | {c['live_measured_delay_ms_mean']:.0f} ms | {fmt(c['live'])} | "
                  f"{fmt(src) if src else '–'} | {fmt(c['live'], 'race_s')} | {fmt(src, 'race_s') if src else '–'} |")


if __name__ == "__main__":
    main()
