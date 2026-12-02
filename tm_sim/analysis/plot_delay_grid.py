"""Report headline figure: finish rate vs action delay on both platforms, same delay grid, 95% CIs.

Left: drone (Exp 4c, source L2F, DAgger students, 3 seeds x 30 episodes; finish = 1 - crash). Right: Trackmania A01
(TM Exp 3, source TMNF-C, PPO, 3 seeds x 30 episodes). Same colour = same arm on both panels: blue = trained at
d = 0 with an action history, orange = latency randomization (solid: the platform's own DR range; the drone's
dashed line is DR over the car's 0-300 ms range). Bands are two-level bootstrap 95% CIs (seeds, then episodes).

    PYTHONPATH=code ~/drone_venv/bin/python tm_sim/analysis/plot_delay_grid.py
"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BLUE, ORANGE = "#2a78d6", "#eb6834"  # dataviz reference palette, categorical slots 1-2 (validated, light mode)
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a63", "#e4e3dd", "#fcfcfb"


def drone_series(path):
    d = json.load(open(path))
    ms = [10 * t for t in d["delays_ticks"]]
    out = {}
    for key, label in (("nominal_d0_buffer16", "trained at 0 ms"), ("rand_buffer16", "latency DR 0–160 ms"),
                       ("rand30_buffer32", "latency DR 0–300 ms")):
        cells = d["students"][key]["source"]
        out[label] = (ms, [cells[str(t)]["finish_mean"] for t in d["delays_ticks"]],
                      [cells[str(t)].get("finish_ci95", [None, None]) for t in d["delays_ticks"]])
    return out, d["eval_eps_per_seed"]


def tm_series(path):
    s = json.load(open(path))
    out = {}
    for key, label in (("A01 nominal", "trained at 0 ms"), ("A01 DR 0-300 ms, hist 8", "latency DR 0–300 ms")):
        cells = s[key]["cells"]
        ds = sorted(int(k) for k in cells)
        out[label] = (ds, [cells[str(k)]["finish"] for k in ds], [cells[str(k)]["finish_ci"] for k in ds])
    return out


def panel(ax, series, title, styles, label_at=None):
    """label_at: {label: (x, y, ha)} to place a direct label where the default (after the last point) would collide."""
    for label, (x, y, ci) in series.items():
        color, ls = styles[label]
        lo = [c[0] if c[0] is not None else v for c, v in zip(ci, y)]
        hi = [c[1] if c[1] is not None else v for c, v in zip(ci, y)]
        ax.fill_between(x, lo, hi, color=color, alpha=0.14, linewidth=0)
        ax.plot(x, y, color=color, ls=ls, lw=2, marker="o", ms=6, mec=SURFACE, mew=1.5, label=label)
        lx, ly, ha = (label_at or {}).get(label, (x[-1] + 8, y[-1], "left"))
        ax.text(lx, ly, label, ha=ha, va="center", fontsize=8.5, color=INK, bbox=dict(boxstyle="square,pad=0.15", fc=SURFACE, ec="none", alpha=0.85))
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlim(-10, 420)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xticks([0, 50, 100, 150, 200, 250, 300])
    ax.set_xlabel("Action delay (ms)", color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_facecolor(SURFACE)


def main():
    drone_path = os.path.join(ROOT, "results", "real_sim", "exp4c_delay_grid_vs_tm_30eps.json")
    if not os.path.exists(drone_path):
        drone_path = os.path.join(ROOT, "results", "real_sim", "exp4c_delay_grid_vs_tm.json")
    drone, eps = drone_series(drone_path)
    tm = tm_series(os.path.join(ROOT, "results", "tm_sim", "exp3_summary.json"))
    styles = {"trained at 0 ms": (BLUE, "-"), "latency DR 0–160 ms": (ORANGE, "-"),
              "latency DR 0–300 ms": (ORANGE, "--")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, facecolor=SURFACE)
    panel(axes[0], drone, f"Drone (L2F source; 3 seeds × {eps} episodes)", styles,
          label_at={"trained at 0 ms": (108, 0.86, "left"), "latency DR 0–160 ms": (150, 0.31, "left"),
                    "latency DR 0–300 ms": (4, 0.27, "left")})
    panel(axes[1], tm, "Trackmania A01 (TMNF-C source; 30 episodes per seed;\nnominal 3 seeds, latency DR 6 seeds)",
          {**styles, "latency DR 0–300 ms": (ORANGE, "-")})
    axes[0].set_ylabel("Finish rate", color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9, labelcolor=INK,
               bbox_to_anchor=(0.5, 1.02))
    fig.text(0.01, -0.02, "Bands: 95% two-level bootstrap CIs (seeds, then episodes). Drone finish = 1 − crash rate "
             "over 2 laps; Trackmania finish = race finished within budget.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = os.path.join(ROOT, "results", "report_evidence", "delay_grid_drone_vs_trackmania.png")
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    print("wrote", out)


if __name__ == "__main__":
    main()
