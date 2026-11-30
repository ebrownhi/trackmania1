"""Next-steps item 7: size of the ARM physics gap over a trajectory.

Replays the live-game A01 reference drives captured on the Windows-on-ARM laptop (game under Prism, which ignores x87
precision control) through TMNF-C with the same per-tick inputs, from the same start, open loop, and reports the car
position difference |p_game - p_tmnfc| against time. This is the Trackmania counterpart of drone Exp 1 (replay
divergence between L2F and PyBullet), except that here the only difference is floating-point precision.

    PYTHONPATH=code code/external/TMNF-C/build/venv/bin/python tm_sim/analysis/arm_physics_gap.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402

import common  # noqa: E402,F401
from common import save_json  # noqa: E402
from tmnf.env import DEFAULT_TMNF_ROOT, _import_native  # noqa: E402

RECORD = 1668  # bytes per tick in a TMNF-C game capture; car position is float32[3] at byte 56
PENDING = os.path.join(DEFAULT_TMNF_ROOT, "oracle", "results", "pending", "a01")
REPORT_S = (0.01, 0.1, 0.5, 1, 2, 3, 5, 8, 10, 12)


def load_positions(path):
    raw = open(path, "rb").read()
    n = len(raw) // RECORD
    return np.array([np.frombuffer(raw[k * RECORD + 56: k * RECORD + 68], dtype="<f4") for k in range(n)], float)


def replay(name):
    native = _import_native(DEFAULT_TMNF_ROOT)
    sys.path.insert(0, os.path.join(DEFAULT_TMNF_ROOT, "python"))
    from tmnf_rl.inputs import decode_schedule

    game = load_positions(os.path.join(PENDING, f"a01_{name}.bin"))
    sched = decode_schedule(open(os.path.join(PENDING, f"a01_{name}_inputs.bin"), "rb").read())
    env = native.TmnfVectorEnv(1, track="a01", thread_count=1, action_repeat=1, action_space=sched.mode,
                               stuck_grace_ticks=100_000, off_track_grace_ticks=100_000)
    obs, _ = env.reset(seed=0)
    sim = [obs["vehicle"][0, :3].astype(float).copy()]
    end = None
    for tick in range(min(len(game), sched.tick_count) - 1):
        a = sched.actions[tick]
        obs, _, term, trunc, _ = env.step(np.array([int(a)]) if sched.mode == "discrete" else a[None, :])
        src = env.final_observations if (term[0] or trunc[0]) else obs
        sim.append(src["vehicle"][0, :3].astype(float).copy())
        if term[0] or trunc[0]:
            end = tick + 1
            break
    env.close()
    sim = np.array(sim)
    n = len(sim)
    err = np.linalg.norm(game[:n] - sim, axis=1)
    first = int(np.argmax(err > 0)) if (err > 0).any() else None
    speed = np.linalg.norm(np.diff(game[:n], axis=0), axis=1) * 100.0
    return {
        "ticks": n,
        "first_diverging_tick": first,
        "episode_end_tick": end,
        "mean_game_speed_kmh": float(speed.mean() * 3.6),
        "error_m_at": {f"{s:g}s": float(err[int(round(s * 100))]) for s in REPORT_S if int(round(s * 100)) < n},
        "max_error_m": float(err.max()),
        "first_time_s_above": {f"{t:g}m": (float(np.argmax(err > t)) / 100.0 if (err > t).any() else None)
                               for t in (1e-3, 1e-2, 0.1, 1.0)},
        "error_m": err[::10].round(6).tolist(),  # every 0.1 s
    }


def main():
    out = {}
    for name in ("mixed", "wall_contact"):
        r = replay(name)
        out[name] = r
        print(f"{name}: {r['ticks']} ticks, first diverging tick {r['first_diverging_tick']}, "
              f"mean speed {r['mean_game_speed_kmh']:.0f} km/h, max error {r['max_error_m']:.3g} m")
        print("   " + "  ".join(f"{k} {v:.2e}" for k, v in r["error_m_at"].items()))
        print("   first time above: " + "  ".join(f"{k}: {v}s" for k, v in r["first_time_s_above"].items()))
    save_json("arm_physics_gap_a01.json", out)


if __name__ == "__main__":
    main()
