"""Round 5 Request 1: A01 (and A02) speed, road width, intrinsic lag d0 and blind-distance ratio.

Outputs `results/tm_sim/blind_ratio_a01.json` (with A01 primary and A02 included since it is cheap).
Run from repo root with the TMNF-C venv:
    PYTHONPATH=code code/external/TMNF-C/build/venv/bin/python -u tm_sim/r5_blind_ratio.py
"""

from __future__ import annotations

import collections
import math
import multiprocessing as mp
import os
import sys
import time

import gymnasium as gym
import numpy as np

import common  # noqa: F401
from common import HOLD_TICKS, OUT, InterfaceGapConfig, save_json, setup_torch
from summarize_exp3 import boot
from tmnf import ActionHistoryWrapper, InterfaceGapWrapper, TmnfRacingEnv
from tmnf.env import DEFAULT_TMNF_ROOT
from tmnf.live import RouteTracker

sys.path.insert(0, str(DEFAULT_TMNF_ROOT / "python"))
sys.path.insert(0, str(DEFAULT_TMNF_ROOT / "tools"))

MAT_NAMES = [
    "Concrete", "Pavement", "Grass", "Ice", "Metal", "Sand", "Dirt",
    "Turbo", "DirtRoad", "Rubber", "SlidingRubber", "Test", "Rock",
    "Water", "Wood", "Danger", "Asphalt", "WetDirtRoad", "WetAsphalt",
    "WetPavement", "WetGrass", "Snow", "ResonantMetal", "GolfBall",
    "GolfWall", "GolfGround", "Turbo2", "Bumper", "NotCollidable",
    "FreeWheeling", "TurboRoulette",
]

# Pure road surface materials (excludes Grass, Ice, Water, Metal shoulders, Rubber kerbs/walls)
ROAD_SURFACE_MATS = {0, 1, 6, 7, 8, 16, 26}
# Flat drivable width including flat Metal shoulders and flat Rubber edge kerbs/verges
ROAD_PLUS_KERB_MATS = {0, 1, 4, 6, 7, 8, 9, 16, 26}


class TickSpeedRecorder(gym.Wrapper):
    """Wraps TmnfRacingEnv inside InterfaceGapWrapper to record 100 Hz |linear_velocity| on every tick."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.speeds: list[float] = []

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.speeds = []
        return obs, info

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        v = info["state"].linear_velocity
        self.speeds.append(float(np.linalg.norm(v)))
        return obs, reward, term, trunc, info


def eval_speed_job(args):
    model_path, track, delay_ticks, episodes, stuck_eps = args
    setup_torch()
    from stable_baselines3 import PPO

    model = PPO.load(model_path, device="cpu")
    hist = (model.observation_space.shape[0] - 61) // 12
    base = TmnfRacingEnv(track, observation_mode="exact", seed=0, stuck_progress_epsilon=stuck_eps)
    rec = TickSpeedRecorder(base)
    cfg = InterfaceGapConfig(hold_ticks=HOLD_TICKS, action_delay_ticks=delay_ticks)
    env = InterfaceGapWrapper(rec, cfg, seed=0)
    env = ActionHistoryWrapper(env, hist) if hist > 0 else env
    route_len = float(base.route_length)

    ep_rows = []
    finished_tick_speeds = []
    for ep in range(episodes):
        obs, info = env.reset(seed=10_000 + ep)
        steps = 0
        while steps < 100_000:
            a, _ = model.predict(obs, deterministic=False)
            obs, _, term, trunc, info = env.step(int(a))
            steps += 1
            if term or trunc:
                break
        finished = bool(info.get("finished", False))
        ticks = int(info.get("episode_ticks", info.get("ticks", 0)))
        race_s = ticks / 100.0 if finished else None
        sp = np.asarray(rec.speeds, dtype=np.float64)
        row = {
            "ep": ep,
            "finished": finished,
            "ticks": ticks,
            "race_s": race_s,
            "v_route": float(route_len / race_s) if finished and race_s else None,
            "v_time": float(sp.mean()) if finished and len(sp) else None,
            "v_p10": float(np.percentile(sp, 10)) if finished and len(sp) else None,
            "v_p90": float(np.percentile(sp, 90)) if finished and len(sp) else None,
            "v_max": float(sp.max()) if finished and len(sp) else None,
        }
        ep_rows.append(row)
        if finished and len(sp):
            finished_tick_speeds.append(sp)
    env.close()
    pooled = np.concatenate(finished_tick_speeds) if finished_tick_speeds else np.array([], dtype=np.float64)
    return (
        os.path.basename(model_path),
        route_len,
        ep_rows,
        {
            "n_finished": len(finished_tick_speeds),
            "n_episodes": episodes,
            "pooled_ticks": int(len(pooled)),
            "pooled_v_time": float(pooled.mean()) if len(pooled) else None,
            "pooled_v_p10": float(np.percentile(pooled, 10)) if len(pooled) else None,
            "pooled_v_p90": float(np.percentile(pooled, 90)) if len(pooled) else None,
            "pooled_v_max": float(pooled.max()) if len(pooled) else None,
        },
        pooled,
    )


def summarize_speed_arm(track: str, delay_ms: int, models: list[str], episodes: int = 30, workers: int = 2) -> dict:
    jobs = [(m, track, delay_ms // 10, episodes, 0.001) for m in models]
    per_seed = {}
    pooled_all = []
    route_len = None
    with mp.get_context("forkserver").Pool(workers) as pool:
        for key, rlen, ep_rows, seed_pool, arr in pool.imap(eval_speed_job, jobs):
            route_len = rlen
            fin_rows = [r for r in ep_rows if r["finished"]]
            per_seed[key] = {
                "finish_rate": len(fin_rows) / len(ep_rows),
                "n_finished": len(fin_rows),
                "n_episodes": len(ep_rows),
                "race_s_mean": float(np.mean([r["race_s"] for r in fin_rows])) if fin_rows else None,
                "v_route_mean": float(np.mean([r["v_route"] for r in fin_rows])) if fin_rows else None,
                "v_time_ep_mean": float(np.mean([r["v_time"] for r in fin_rows])) if fin_rows else None,
                "v_p10_ep_mean": float(np.mean([r["v_p10"] for r in fin_rows])) if fin_rows else None,
                "v_p90_ep_mean": float(np.mean([r["v_p90"] for r in fin_rows])) if fin_rows else None,
                "pooled": seed_pool,
                "episodes": ep_rows,
            }
            if len(arr):
                pooled_all.append(arr)
            vr_s = f"{per_seed[key]['v_route_mean']:.2f}" if per_seed[key]["v_route_mean"] is not None else "-"
            vt_s = f"{seed_pool['pooled_v_time']:.2f}" if seed_pool["pooled_v_time"] is not None else "-"
            print(f"  {key:<42} {delay_ms:>3}ms fin={len(fin_rows):2d}/{episodes} v_route={vr_s} v_time={vt_s}", flush=True)

    rng = np.random.default_rng(0)
    ordered = [per_seed[os.path.basename(m)] for m in models]
    fin_arrs = [np.array([r["finished"] for r in s["episodes"]], float) for s in ordered]
    v_route_arrs = [np.array([r["v_route"] if r["finished"] else np.nan for r in s["episodes"]], float) for s in ordered]
    v_time_arrs = [np.array([r["v_time"] if r["finished"] else np.nan for r in s["episodes"]], float) for s in ordered]
    race_arrs = [np.array([r["race_s"] if r["finished"] else np.nan for r in s["episodes"]], float) for s in ordered]
    p10_arrs = [np.array([r["v_p10"] if r["finished"] else np.nan for r in s["episodes"]], float) for s in ordered]
    p90_arrs = [np.array([r["v_p90"] if r["finished"] else np.nan for r in s["episodes"]], float) for s in ordered]

    nanmean = lambda x: float(np.nanmean(x)) if np.isfinite(x).any() else None  # noqa: E731
    pooled_cat = np.concatenate(pooled_all) if pooled_all else np.array([], dtype=np.float64)
    all_vr = np.concatenate(v_route_arrs)
    all_vt = np.concatenate(v_time_arrs)
    all_rt = np.concatenate(race_arrs)
    all_p10 = np.concatenate(p10_arrs)
    all_p90 = np.concatenate(p90_arrs)

    return {
        "track": track,
        "delay_ms": delay_ms,
        "route_length_m": route_len,
        "models": [os.path.basename(m) for m in models],
        "finish_rate": float(np.concatenate(fin_arrs).mean()),
        "finish_rate_ci": boot(fin_arrs, lambda x: float(x.mean()), rng),
        "n_finished_total": int(sum(s["n_finished"] for s in ordered)),
        "n_episodes_total": int(sum(s["n_episodes"] for s in ordered)),
        "race_s_mean": nanmean(all_rt),
        "race_s_ci": boot(race_arrs, nanmean, rng),
        "v_route_mean": nanmean(all_vr),
        "v_route_ci": boot(v_route_arrs, nanmean, rng),
        "v_time_mean_of_laps": nanmean(all_vt),
        "v_time_mean_of_laps_ci": boot(v_time_arrs, nanmean, rng),
        "v_time_pooled_ticks": float(pooled_cat.mean()) if len(pooled_cat) else None,
        "v_p10_pooled_ticks": float(np.percentile(pooled_cat, 10)) if len(pooled_cat) else None,
        "v_p90_pooled_ticks": float(np.percentile(pooled_cat, 90)) if len(pooled_cat) else None,
        "v_max_pooled_ticks": float(pooled_cat.max()) if len(pooled_cat) else None,
        "v_p10_mean_of_laps": nanmean(all_p10),
        "v_p90_mean_of_laps": nanmean(all_p90),
        "per_seed": {k: {kk: vv for kk, vv in v.items() if kk != "episodes"} for k, v in per_seed.items()},
    }


def measure_road_width(track: str, step_m: float = 10.0) -> dict:
    import generate_route_centerline as grc
    from tmnf_rl.tracks import track_spec

    spec = track_spec(track, DEFAULT_TMNF_ROOT)
    tris = grc.parse_track(spec.track_path(DEFAULT_TMNF_ROOT))
    rt = RouteTracker(track)

    n_t = len(tris)
    ax = np.fromiter((t.a.x for t in tris), np.float32, n_t)
    ay = np.fromiter((t.a.y for t in tris), np.float32, n_t)
    az = np.fromiter((t.a.z for t in tris), np.float32, n_t)
    bx = np.fromiter((t.b.x for t in tris), np.float32, n_t)
    by = np.fromiter((t.b.y for t in tris), np.float32, n_t)
    bz = np.fromiter((t.b.z for t in tris), np.float32, n_t)
    cx = np.fromiter((t.c.x for t in tris), np.float32, n_t)
    cy = np.fromiter((t.c.y for t in tris), np.float32, n_t)
    cz = np.fromiter((t.c.z for t in tris), np.float32, n_t)
    mat = np.fromiter((t.material for t in tris), np.int32, n_t)

    ux, uy, uz = bx - ax, by - ay, bz - az
    vx, vy, vz = cx - ax, cy - ay, cz - az
    nx_ = uy * vz - uz * vy
    ny_ = uz * vx - ux * vz
    nz_ = ux * vy - uy * vx
    nlen = np.sqrt(nx_ * nx_ + ny_ * ny_ + nz_ * nz_)
    up = np.abs(ny_) / np.maximum(nlen, 1e-12)
    keep = up >= 0.25
    ax, ay, az = ax[keep], ay[keep], az[keep]
    bx, by, bz = bx[keep], by[keep], bz[keep]
    cx, cy, cz = cx[keep], cy[keep], cz[keep]
    mat = mat[keep]
    xmin = np.minimum(np.minimum(ax, bx), cx)
    xmax = np.maximum(np.maximum(ax, bx), cx)
    zmin = np.minimum(np.minimum(az, bz), cz)
    zmax = np.maximum(np.maximum(az, bz), cz)

    offsets = np.arange(-80.0, 80.01, 0.25)
    mid = len(offsets) // 2
    arcs = np.arange(0.0, rt.length, step_m)
    stations = []
    cl_mats = collections.Counter()

    for a in arcs:
        idx = int(np.clip(np.searchsorted(rt.arc, a) - 1, 0, len(rt.arc) - 2))
        frac = (a - rt.arc[idx]) / max(rt.arc[idx + 1] - rt.arc[idx], 1e-6)
        p = rt.points[idx] + frac * (rt.points[idx + 1] - rt.points[idx])
        hw = float(rt.half[idx] + frac * (rt.half[idx + 1] - rt.half[idx]))
        tang = rt.points[min(idx + 2, len(rt.arc) - 1)] - rt.points[max(idx - 2, 0)]
        horiz = math.hypot(float(tang[0]), float(tang[2]))
        if horiz < 1e-4:
            continue
        nx, nz = -float(tang[2]) / horiz, float(tang[0]) / horiz
        xs = float(p[0]) + offsets * nx
        zs = float(p[2]) + offsets * nz
        lx0, lx1 = xs.min() - 0.1, xs.max() + 0.1
        lz0, lz1 = zs.min() - 0.1, zs.max() + 0.1
        cand = np.flatnonzero((xmax >= lx0) & (xmin <= lx1) & (zmax >= lz0) & (zmin <= lz1))
        if len(cand) == 0:
            stations.append({"arc_m": float(a), "airborne": True, "route_2hw_m": 2.0 * hw,
                             "road_surface_m": None, "road_plus_kerb_m": None, "centerline_mat": "AIRBORNE"})
            cl_mats["AIRBORNE"] += 1
            continue

        Ax, Ay, Az = ax[cand, None], ay[cand, None], az[cand, None]
        Bx, By, Bz = bx[cand, None], by[cand, None], bz[cand, None]
        Cx, Cy, Cz = cx[cand, None], cy[cand, None], cz[cand, None]
        X, Z = xs[None, :], zs[None, :]
        den = (Bz - Cz) * (Ax - Cx) + (Cx - Bx) * (Az - Cz)
        valid = np.abs(den) > 1e-8
        den_s = np.where(valid, den, 1.0)
        l1 = ((Bz - Cz) * (X - Cx) + (Cx - Bx) * (Z - Cz)) / den_s
        l2 = ((Cz - Az) * (X - Cx) + (Ax - Cx) * (Z - Cz)) / den_s
        l3 = 1.0 - l1 - l2
        inside = valid & (l1 >= -1e-4) & (l2 >= -1e-4) & (l3 >= -1e-4)
        ys = l1 * Ay + l2 * By + l3 * Cy
        ref_y = float(p[1]) - 0.21
        dy = np.abs(ys - ref_y)
        ok = inside & (dy <= 3.0)
        score = np.where(ok, dy, np.inf)
        bi = np.argmin(score, axis=0)
        bd = score[bi, np.arange(len(offsets))]
        hit = np.isfinite(bd)
        ms = np.where(hit, mat[cand[bi]], -1)
        y_hit = np.where(hit, ys[bi, np.arange(len(offsets))], np.nan)

        if not hit[mid - 8 : mid + 9].any():
            stations.append({"arc_m": float(a), "airborne": True, "route_2hw_m": 2.0 * hw,
                             "road_surface_m": None, "road_plus_kerb_m": None, "centerline_mat": "AIRBORNE"})
            cl_mats["AIRBORNE"] += 1
            continue

        m0 = int(ms[mid])
        mname = MAT_NAMES[m0] if m0 >= 0 else "VOID"
        cl_mats[mname] += 1

        def contiguous_span(allowed: set[int], max_step_y: float = 0.35) -> float | None:
            ok_idx = [j for j in range(mid - 48, mid + 49) if int(ms[j]) in allowed]
            if not ok_idx:
                return None
            seed = min(ok_idx, key=lambda j: abs(j - mid))
            lo = seed
            while lo > 0 and int(ms[lo - 1]) in allowed and abs(float(y_hit[lo - 1]) - float(y_hit[lo])) <= max_step_y:
                lo -= 1
            hi = seed
            while hi + 1 < len(offsets) and int(ms[hi + 1]) in allowed and abs(float(y_hit[hi + 1]) - float(y_hit[hi])) <= max_step_y:
                hi += 1
            return float(offsets[hi] - offsets[lo])

        w_surf = contiguous_span(ROAD_SURFACE_MATS)
        w_kerb = contiguous_span(ROAD_PLUS_KERB_MATS)
        stations.append({
            "arc_m": float(a),
            "airborne": False,
            "route_2hw_m": 2.0 * hw,
            "road_surface_m": w_surf,
            "road_plus_kerb_m": w_kerb,
            "centerline_mat": mname,
        })

    route_length = rt.length
    rt.close()

    def stats(vals):
        arr = np.asarray([v for v in vals if v is not None], dtype=np.float64)
        return {
            "n": int(len(arr)),
            "median": float(np.median(arr)),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "mean": float(arr.mean()),
            "p10": float(np.percentile(arr, 10)),
            "p90": float(np.percentile(arr, 90)),
        }

    return {
        "track": track,
        "route_length_m": float(route_length),
        "sample_spacing_m": step_m,
        "n_stations_total": len(stations),
        "n_stations_ground": sum(not s["airborne"] for s in stations),
        "n_stations_airborne": sum(s["airborne"] for s in stations),
        "centerline_materials": dict(cl_mats),
        "definition": (
            "Measured from TMNF-C .tmnftrack block-geometry triangles (upward normal >= 0.25) along the horizontal "
            "normal to the route centerline every 10 m (0.25 m lateral step, stopping at raised curb/wall height "
            "steps > 0.35 m/step). Airborne jump sections (no surface within 3 m below centerline) are excluded from "
            "ground-surface statistics. Primary road_surface_only counts only road-surface materials "
            "(Asphalt/Dirt/Turbo/Concrete/Pavement, excluding flat Rubber edge kerbs and Metal shoulders). "
            "road_plus_flat_kerbs additionally includes the flat ~5 m Rubber verges and ~3.5 m Metal shoulders "
            "(wall-to-wall flat width inside the raised barriers). route_2x_half_width is TMNF-C's stored "
            "2 * min(left, right) from the off-center racing line plus 25 m airborne fallback, reported for reference."
        ),
        "road_surface_only_m": stats([s["road_surface_m"] for s in stations if not s["airborne"]]),
        "road_plus_flat_kerbs_m": stats([s["road_plus_kerb_m"] for s in stations if not s["airborne"]]),
        "route_2x_half_width_m": stats([s["route_2hw_m"] for s in stations]),
        "stations": stations,
    }


def measure_intrinsic_lag() -> dict:
    """Measure ticks from a policy decision to first effect on car state at 0 ms injected delay,
    plus steering slew dynamics and the 50 ms (5-tick) action hold."""
    env = TmnfRacingEnv("a01", observation_mode="exact", seed=0)
    env.reset(seed=0)
    for _ in range(150):
        env.step(4)  # GAS straight (~25 m/s)
    snap = env.capture()
    start_speed = float(np.linalg.norm(env.last_state.linear_velocity))

    probes = {}
    for label, base_a, test_a in [("steer_left", 4, 3), ("brake", 4, 7), ("coast", 4, 1)]:
        env.reset(options={"snapshot": snap})
        base_seq = [env.step(base_a)[4]["state"] for _ in range(30)]
        env.reset(options={"snapshot": snap})
        test_seq = [env.step(test_a)[4]["state"] for _ in range(30)]
        trace = []
        first_vel_tick = None
        first_ang_tick = None
        first_pos_tick = None
        for k in range(30):
            bs, ts = base_seq[k], test_seq[k]
            dp = float(np.linalg.norm(ts.position - bs.position))
            dv = float(np.linalg.norm(ts.linear_velocity - bs.linear_velocity))
            dw = float(np.linalg.norm(ts.angular_velocity - bs.angular_velocity))
            if first_vel_tick is None and dv > 1e-9:
                first_vel_tick = k + 1
            if first_ang_tick is None and dw > 1e-9:
                first_ang_tick = k + 1
            if first_pos_tick is None and dp > 1e-9:
                first_pos_tick = k + 1
            if k < 15:
                trace.append({"tick": k + 1, "ms": (k + 1) * 10, "dpos_m": dp, "dvel_ms": dv, "dang_rads": dw})
        probes[label] = {
            "first_vel_effect_ticks": first_vel_tick,
            "first_ang_effect_ticks": first_ang_tick,
            "first_pos_effect_ticks": first_pos_tick,
            "trace_15_ticks": trace,
        }
    env.close()

    return {
        "probe_start_speed_ms": start_speed,
        "tick_ms": 10,
        "hold_ticks": HOLD_TICKS,
        "hold_ms": HOLD_TICKS * 10,
        "first_state_effect_ticks": probes["steer_left"]["first_vel_effect_ticks"],
        "first_state_effect_ms": probes["steer_left"]["first_vel_effect_ticks"] * 10,
        "first_pos_effect_ticks": probes["steer_left"]["first_pos_effect_ticks"],
        "first_pos_effect_ms": probes["steer_left"]["first_pos_effect_ticks"] * 10,
        "zoh_half_hold_ms": 0.5 * HOLD_TICKS * 10,
        "zoh_discrete_mean_wait_ms": 0.5 * (HOLD_TICKS - 1) * 10,
        "d0_ms": probes["steer_left"]["first_vel_effect_ticks"] * 10 + 0.5 * HOLD_TICKS * 10,
        "d0_ms_decomposition": (
            "10 ms (1 physics tick for command at tick t to change linear/angular velocity; position changes at "
            "tick +2 = 20 ms) + 25 ms (half of the 50 ms / 5-tick action hold, standard ZOH effective delay) = 35 ms. "
            "Without half-hold, first state effect is 10 ms (1 tick); with full 50 ms hold, worst-case is 60 ms."
        ),
        "probes": probes,
    }


def blind_ratio_table(v_route: float, d0_ms: float, w_med: float, w_min: float,
                      delays_ms=(0, 100, 150, 200, 300)) -> dict:
    out = {}
    for d in delays_ms:
        d_eff_s = (d + d0_ms) / 1000.0
        out[str(d)] = {
            "injected_delay_ms": d,
            "d_eff_ms": d + d0_ms,
            "blind_dist_m": v_route * d_eff_s,
            "ratio_median_W": (v_route * d_eff_s) / w_med,
            "ratio_min_W": (v_route * d_eff_s) / w_min,
        }
    return out


def main():
    t0 = time.time()
    print("=== Request 1: intrinsic lag ===", flush=True)
    lag = measure_intrinsic_lag()
    print(f"  first vel/ang tick={lag['first_state_effect_ticks']} ({lag['first_state_effect_ms']} ms), "
          f"first pos tick={lag['first_pos_effect_ticks']} ({lag['first_pos_effect_ms']} ms), "
          f"hold={lag['hold_ms']} ms -> d0={lag['d0_ms']} ms", flush=True)

    print("=== Request 1: road width (A01, A02) ===", flush=True)
    width_a01 = measure_road_width("a01", step_m=10.0)
    width_a02 = measure_road_width("a02", step_m=10.0)
    for name, w in (("A01", width_a01), ("A02", width_a02)):
        rs = w["road_surface_only_m"]
        rk = w["road_plus_flat_kerbs_m"]
        print(f"  {name}: road_only med={rs['median']:.2f} min={rs['min']:.2f} max={rs['max']:.2f} m | "
              f"road+kerb med={rk['median']:.2f} min={rk['min']:.2f} max={rk['max']:.2f} m "
              f"(ground={w['n_stations_ground']}, air={w['n_stations_airborne']})", flush=True)

    print("=== Request 1: speed (A01 nominal 0ms, A01 DR 300ms, A02 nominal 0ms) ===", flush=True)
    a01_nom_models = [os.path.join(OUT, f"exp1_a01_s{s}_fast20m_eps02_best.zip") for s in range(3)]
    a01_dr_models = [os.path.join(OUT, f"exp1_a01_s{s}_h2dr30_best.zip") for s in range(6)]
    a02_nom_models = [os.path.join(OUT, f"exp1_a02_s{s}_fast20m_eps02_best.zip") for s in range(3)]

    sp_a01_nom = summarize_speed_arm("a01", 0, a01_nom_models, episodes=30, workers=2)
    sp_a01_dr300 = summarize_speed_arm("a01", 300, a01_dr_models, episodes=30, workers=2)
    sp_a02_nom = summarize_speed_arm("a02", 0, a02_nom_models, episodes=30, workers=2)

    d0 = lag["d0_ms"]
    a01_rs = width_a01["road_surface_only_m"]
    a01_rk = width_a01["road_plus_flat_kerbs_m"]
    a02_rs = width_a02["road_surface_only_m"]
    a02_rk = width_a02["road_plus_flat_kerbs_m"]

    result = {
        "intrinsic_lag": lag,
        "a01": {
            "speed_nominal_0ms": sp_a01_nom,
            "speed_dr_300ms": sp_a01_dr300,
            "road_width": {k: v for k, v in width_a01.items() if k != "stations"},
            "blind_ratio_road_surface_only": blind_ratio_table(
                sp_a01_nom["v_route_mean"], d0, a01_rs["median"], a01_rs["min"]),
            "blind_ratio_road_plus_kerbs": blind_ratio_table(
                sp_a01_nom["v_route_mean"], d0, a01_rk["median"], a01_rk["min"]),
            "blind_ratio_dr300_road_surface_only": blind_ratio_table(
                sp_a01_dr300["v_route_mean"], d0, a01_rs["median"], a01_rs["min"]),
            "blind_ratio_sensitivity_d0_10ms": blind_ratio_table(
                sp_a01_nom["v_route_mean"], 10.0, a01_rs["median"], a01_rs["min"]),
            "blind_ratio_sensitivity_d0_60ms": blind_ratio_table(
                sp_a01_nom["v_route_mean"], 60.0, a01_rs["median"], a01_rs["min"]),
        },
        "a02": {
            "speed_nominal_0ms": sp_a02_nom,
            "road_width": {k: v for k, v in width_a02.items() if k != "stations"},
            "blind_ratio_road_surface_only": blind_ratio_table(
                sp_a02_nom["v_route_mean"], d0, a02_rs["median"], a02_rs["min"]),
            "blind_ratio_road_plus_kerbs": blind_ratio_table(
                sp_a02_nom["v_route_mean"], d0, a02_rk["median"], a02_rk["min"]),
        },
        "elapsed_s": time.time() - t0,
    }
    path = save_json("blind_ratio_a01.json", result)
    print(f"\nWrote {path} in {time.time() - t0:.1f}s")

    print("\n=== Summary: A01 nominal 0 ms ===")
    print(f"  v_route = {sp_a01_nom['v_route_mean']:.2f} m/s {sp_a01_nom['v_route_ci']}")
    print(f"  v_time  = {sp_a01_nom['v_time_pooled_ticks']:.2f} m/s (ep mean {sp_a01_nom['v_time_mean_of_laps']:.2f})")
    print(f"  |v| p10/p90 = {sp_a01_nom['v_p10_pooled_ticks']:.2f} / {sp_a01_nom['v_p90_pooled_ticks']:.2f} m/s "
          f"(max {sp_a01_nom['v_max_pooled_ticks']:.2f})")
    print("\n=== Summary: A01 latency DR 300 ms (6 seeds, s5 failed) ===")
    print(f"  v_route = {sp_a01_dr300['v_route_mean']:.2f} m/s {sp_a01_dr300['v_route_ci']}")
    print(f"  v_time  = {sp_a01_dr300['v_time_pooled_ticks']:.2f} m/s (ep mean {sp_a01_dr300['v_time_mean_of_laps']:.2f})")
    print(f"  |v| p10/p90 = {sp_a01_dr300['v_p10_pooled_ticks']:.2f} / {sp_a01_dr300['v_p90_pooled_ticks']:.2f} m/s")
    print("\n=== Summary: A02 nominal 0 ms ===")
    print(f"  v_route = {sp_a02_nom['v_route_mean']:.2f} m/s {sp_a02_nom['v_route_ci']}")
    print(f"  v_time  = {sp_a02_nom['v_time_pooled_ticks']:.2f} m/s (ep mean {sp_a02_nom['v_time_mean_of_laps']:.2f})")
    print(f"  |v| p10/p90 = {sp_a02_nom['v_p10_pooled_ticks']:.2f} / {sp_a02_nom['v_p90_pooled_ticks']:.2f} m/s")
    print("\n=== Blind ratio (A01, d0 = 35 ms, W = road surface only) ===")
    print("| d (ms) | d + d0 (ms) | blind dist (m) | ratio (median W) | ratio (min W) |")
    print("| --- | --- | --- | --- | --- |")
    for d, r in result["a01"]["blind_ratio_road_surface_only"].items():
        print(f"| {d} | {r['d_eff_ms']:.0f} | {r['blind_dist_m']:.2f} | {r['ratio_median_W']:.3f} | {r['ratio_min_W']:.3f} |")


if __name__ == "__main__":
    main()
