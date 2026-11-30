"""Check the live-game observation path (code/tmnf/live.py) against a real game capture, without the game.

The A01 reference drive captured from the live game on this laptop (`oracle/results/pending/a01/a01_mixed.bin`,
TMInterface `SimStateData` fields per tick, layout from `oracle/determinism_test.py` FIELDS) is replayed through
TMNF-C with the same inputs. Its positions match TMNF-C bit for bit for the first ~2-3 s (arm_physics_gap.py), so
over that window every game field can be compared with the native observation exactly:

1. quaternion order and rotation-matrix layout in the capture vs TMNF-C's observation quaternion;
2. RouteTracker (TMNF-C's race tracker via ctypes) on the game's transform vs the native race block and centerline;
3. byte offsets of engine rpm and wheel speeds in the capture (to confirm the field mapping in car_state_from_game);
4. the final policy observation (ObservationBuilder on the game-derived CarState) vs the native one.

    PYTHONPATH=code code/external/TMNF-C/build/venv/bin/python tm_sim/analysis/live_obs_from_capture.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402

import common  # noqa: E402,F401
from tmnf.env import DEFAULT_TMNF_ROOT, CarState, ObservationBuilder, _import_native, _quat_to_matrix  # noqa: E402
from tmnf.live import RouteTracker  # noqa: E402

RECORD = 1668
CAP = os.path.join(DEFAULT_TMNF_ROOT, "oracle", "results", "pending", "a01")
WINDOW = 250  # ticks with bit-identical positions


def main():
    sys.path.insert(0, os.path.join(DEFAULT_TMNF_ROOT, "python"))
    from tmnf_rl.inputs import decode_schedule

    raw = open(os.path.join(CAP, "a01_mixed.bin"), "rb").read()
    recs = [raw[k * RECORD:(k + 1) * RECORD] for k in range(len(raw) // RECORD)]
    f = lambda r, a, b: np.frombuffer(r[a:b], "<f4").astype(np.float64)  # noqa: E731
    sched = decode_schedule(open(os.path.join(CAP, "a01_mixed_inputs.bin"), "rb").read())
    native = _import_native(DEFAULT_TMNF_ROOT)
    env = native.TmnfVectorEnv(1, track="a01", thread_count=1, action_repeat=1, action_space=sched.mode,
                               stuck_grace_ticks=100_000, off_track_grace_ticks=100_000)
    obs, _ = env.reset(seed=0)
    nat = [{k: np.array(v[0]) for k, v in obs.items()}]
    for t in range(WINDOW):
        a = sched.actions[t]
        obs, *_ = env.step(np.array([int(a)]) if sched.mode == "discrete" else a[None, :])
        nat.append({k: np.array(v[0]) for k, v in obs.items()})
    env.close()

    same = [t for t in range(WINDOW + 1) if np.array_equal(f(recs[t], 56, 68), nat[t]["vehicle"][:3])]
    print(f"positions identical on {len(same)}/{WINDOW + 1} ticks")

    # 1. quaternion order and rotation layout
    q_cap, q_nat = f(recs[0], 4, 20), nat[0]["vehicle"][3:7]
    R_cap = f(recs[0], 20, 56).reshape(3, 3)
    print("capture quat", np.round(q_cap, 6), "native quat", np.round(q_nat, 6))
    print("rot == quat_to_matrix(native quat):", np.allclose(R_cap, _quat_to_matrix(q_nat), atol=1e-5),
          "| rot.T ==", np.allclose(R_cap.T, _quat_to_matrix(q_nat), atol=1e-5))

    # 2. route tracker on game transforms
    tr = RouteTracker("a01")
    tr.reset(R_cap, f(recs[0], 56, 68))
    err = {"progress": 0.0, "lateral": 0.0, "half": 0.0, "centerline": 0.0}
    for t in same[1:]:
        R, p = f(recs[t], 20, 56), f(recs[t], 56, 68)
        tr.step(R, p)
        race, cl = nat[t]["race"], nat[t]["centerline"]
        err["progress"] = max(err["progress"], abs(tr.state.unwrapped_progress - race[4]))
        err["lateral"] = max(err["lateral"], abs(tr.state.lateral_offset - race[5]))
        err["half"] = max(err["half"], abs(tr.state.half_width - race[6]))
        err["centerline"] = max(err["centerline"], float(np.abs(tr.centerline(R, p) - cl).max()))
    print("route tracker max abs error vs native over identical ticks:", {k: f"{v:.2e}" for k, v in err.items()})

    # 3. rpm and wheel speed offsets
    t = same[-1]
    allf = np.frombuffer(recs[t][:RECORD - RECORD % 4], "<f4")
    v = nat[t]["vehicle"]
    for name, val in [("engine_rpm", v[33])] + [(f"wheel_speed[{i}]", v[13 + i]) for i in range(4)] + \
            [(f"wheel_damper[{i}]", v[17 + i]) for i in range(4)]:
        hits = [4 * i for i in np.flatnonzero(np.isclose(allf, val, rtol=2e-3, atol=1e-4))]
        print(f"tick {t} {name} = {val:.6g}: found (rtol 2e-3) at byte offsets {hits[:8]}")

    # 4. full policy observation from capture bytes (the same fields car_state_from_game reads) vs native
    i32 = lambda r, a: int(np.frombuffer(r[a:a + 4], "<i4")[0])  # noqa: E731
    W0, WS = 528, 328  # wheel 0 real_time_state.damper_absorb, per-wheel stride
    builder = ObservationBuilder("exact")
    tr.reset(R_cap, f(recs[0], 56, 68))
    worst = np.zeros(builder.size)
    for t in same[1:]:
        r = recs[t]
        R, p = f(r, 20, 56), f(r, 56, 68)
        tr.step(R, p)
        game = CarState(
            position=p, rotation=f(r, 4, 20), linear_velocity=f(r, 68, 80), angular_velocity=f(r, 92, 104),
            wheel_speed=np.array([f(r, W0 + WS * i + 96, W0 + WS * i + 100)[0] for i in range(4)]),
            wheel_damper=np.array([f(r, W0 + WS * i, W0 + WS * i + 4)[0] for i in range(4)]),
            wheel_contact=np.array([float(i32(r, W0 + WS * i + 100) != 0) for i in range(4)]),
            wheel_sliding=np.array([float(i32(r, W0 + WS * i + 108) != 0) for i in range(4)]),
            engine_rpm=float(f(r, 208, 212)[0]), gear=i32(r, 224),
            lateral_offset=float(tr.state.lateral_offset), track_half_width=float(tr.state.half_width),
            progress=float(tr.state.unwrapped_progress), centerline=tr.centerline(R, p).astype(np.float64))
        o_nat = builder.build(CarState.from_tmnf({k: v[None] for k, v in nat[t].items()}))
        worst = np.maximum(worst, np.abs(builder.build(game) - o_nat))
    names = (["up"] * 3 + ["vel"] * 3 + ["angvel"] * 3 + ["wheel_speed"] * 4 + ["rpm"] + ["contact"] * 4 +
             ["sliding"] * 4 + ["damper"] * 4 + ["gear", "lateral", "half_width"] + ["centerline"] * 32)
    by = {}
    for n, w in zip(names, worst):
        by[n] = max(by.get(n, 0.0), float(w))
    print("policy observation max abs difference, game-derived vs native, by feature group:")
    print("   " + "  ".join(f"{k} {v:.1e}" for k, v in by.items()))
    tr.close()


if __name__ == "__main__":
    main()
