"""Live-game rung (a): a trained policy drives the real game in paused lockstep through TMInterface.

TMInterface blocks the game on every 10 ms tick, so there is no interface gap: each policy decision sees the state
after the previous hold and its keys are applied for the next 5 ticks, exactly as in TMNF-C (`common.make_env`,
lockstep). The observation is built from the game's own state by `tmnf.live` (validated against a game capture by
`tm_sim/analysis/live_obs_from_capture.py`). The same policy is first rolled out greedily in TMNF-C; the script
then reports both race times, the first decision where the two runs chose different keys, and the position
difference over time. On the Windows-on-ARM laptop the game's physics differ slightly from TMNF-C (Prism ignores
x87 precision control), so any difference here is the ARM physics gap, not an interface gap.

Run through `tm_sim/runs/live_rung_a.sh` (starts the game, waits for TMInterface, runs this, closes the game).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

import common  # noqa: F401  (sys.path)
from common import HOLD_TICKS, make_env, save_json, setup_torch
from tmnf.env import DEFAULT_TMNF_ROOT, NEUTRAL_DISCRETE_ACTION, ObservationBuilder, discrete_to_keys

ORACLE = os.path.join(DEFAULT_TMNF_ROOT, "oracle")
TMI_SITE = os.path.join(DEFAULT_TMNF_ROOT, "third_party", "venv", "lib", "python3.12", "site-packages")


def source_rollout(model, track, hist):
    """Greedy TMNF-C lockstep rollout; per-decision actions and per-tick positions."""
    env = make_env(track, seed=0, hist=hist)
    obs, info = env.reset(seed=0)
    actions, positions = [], [info["state"].position.copy()]
    while True:
        a = int(model.predict(obs, deterministic=True)[0])
        actions.append(a)
        obs, _, term, trunc, info = env.step(a)
        positions.append(info["state"].position.copy())
        if term or trunc:
            break
    env.close()
    return {"actions": actions, "positions": np.array(positions), "finished": bool(info.get("finished")),
            "termination": info.get("termination"), "ticks": int(info.get("episode_ticks", 0)),
            "race_s": int(info.get("episode_ticks", 0)) / 100.0 if info.get("finished") else None}


def live_rollout(model, track, map_name, port, hist, max_ticks):
    sys.path[:0] = [ORACLE, TMI_SITE]
    from determinism_test import TICK_MS, map_command, wait_for_race_start
    from tmi_client import MessageType, TMInterface

    from tmnf.live import RouteTracker, car_state_from_game, game_transform

    builder, tracker = ObservationBuilder("exact"), RouteTracker(track)
    history = np.zeros((hist, 12), np.float32)
    history[:, NEUTRAL_DISCRETE_ACTION] = 1.0
    iface = TMInterface(port, timeout=60)
    actions, positions, decide_s = [], [], []
    finish_ms, ticks = None, 0
    try:
        msg = iface.read_message_type()
        if msg != MessageType.SC_ON_CONNECT_SYNC:
            raise RuntimeError(f"expected connect sync, got {msg.name}")
        iface.set_timeout(300_000)
        iface.set_on_step_period(TICK_MS)
        iface.set_speed(1.0)
        for cmd in ("set countdown_speed 5", "set autorewind false", "set use_valseed false", map_command(map_name)):
            iface.execute_command(cmd)
        iface.respond(msg)
        msg, state = wait_for_race_start(iface)
        tracker.reset(*game_transform(state))
        positions.append(np.asarray(game_transform(state)[1]))
        while finish_ms is None and ticks < max_ticks:
            t0 = time.perf_counter()
            obs = np.concatenate([builder.build(car_state_from_game(state, tracker)), history.ravel()])
            a = int(model.predict(obs, deterministic=True)[0])
            decide_s.append(time.perf_counter() - t0)
            actions.append(a)
            history = np.roll(history, -1, axis=0)
            history[-1] = 0.0
            history[-1, a] = 1.0
            left, right, gas, brake = discrete_to_keys(a)
            for _ in range(HOLD_TICKS):
                iface.set_input_state(left=left, right=right, accelerate=gas, brake=brake)
                iface.respond(msg)
                while True:  # advance one tick; checkpoint / lap events arrive in between
                    msg = iface.read_message_type()
                    if msg == MessageType.SC_RUN_STEP_SYNC:
                        iface.read_run_step()
                        break
                    if msg in (MessageType.SC_CHECKPOINT_COUNT_CHANGED_SYNC, MessageType.SC_LAP_COUNT_CHANGED_SYNC):
                        current, target = iface.read_count_change()
                        if msg == MessageType.SC_CHECKPOINT_COUNT_CHANGED_SYNC and current == target:
                            finish_ms = int(iface.get_simulation_state().race_time)
                            iface.prevent_simulation_finish()
                        iface.respond(msg)
                        continue
                    raise RuntimeError(f"unexpected TMInterface message {msg.name}")
                ticks += 1
                state = iface.get_simulation_state()
                R, p = game_transform(state)
                tracker.step(R, p)
                positions.append(np.asarray(p))
                if finish_ms is not None:
                    break
        iface.set_input_state(left=False, right=False, accelerate=False, brake=False)
        iface.respond(msg)
    finally:
        progress_m = float(tracker.state.unwrapped_progress)
        iface.close()
        tracker.close()
    return {"actions": actions, "positions": np.array(positions), "finished": finish_ms is not None,
            "race_s": finish_ms / 1000.0 if finish_ms is not None else None, "ticks": ticks,
            "progress_m": progress_m,
            "decide_ms_mean": 1000.0 * float(np.mean(decide_s)) if decide_s else None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--track", default="a02")
    p.add_argument("--map", default=None, help="Official Maps stem (default: A02-Race for a02)")
    p.add_argument("--port", type=int, default=8479)
    p.add_argument("--max-ticks", type=int, default=6000)
    p.add_argument("--tag", default="")
    args = p.parse_args()
    setup_torch()
    from stable_baselines3 import PPO

    model = PPO.load(args.model, device="cpu")
    hist = (model.observation_space.shape[0] - 61) // 12
    src = source_rollout(model, args.track, hist)
    print(f"TMNF-C: {src['termination']} race {src['race_s']} s, {len(src['actions'])} decisions", flush=True)
    live = live_rollout(model, args.track, args.map or f"{args.track.upper()}-Race", args.port, hist, args.max_ticks)
    print(f"live game: finished {live['finished']} race {live['race_s']} s, {len(live['actions'])} decisions, "
          f"policy {live['decide_ms_mean']:.2f} ms/decision", flush=True)
    n = min(len(src["actions"]), len(live["actions"]))
    diff = [i for i in range(n) if src["actions"][i] != live["actions"][i]]
    m = min(len(src["positions"]), len(live["positions"]))
    err = np.linalg.norm(src["positions"][:m] - live["positions"][:m], axis=1)
    first_decision = diff[0] if diff else None
    print(f"first decision with different keys: {first_decision} (of {n}); position difference "
          f"max {err.max():.3g} m, at 1/2/5/10 s: "
          + ", ".join(f"{err[k]:.3g}" if k < m else "-" for k in (100, 200, 500, 1000)), flush=True)
    stem = os.path.splitext(os.path.basename(args.model))[0]
    save_json(f"live_rung_a_{stem}{args.tag}.json", {
        "args": vars(args),
        "source": {k: v for k, v in src.items() if k not in ("positions",)},
        "live": {k: v for k, v in live.items() if k not in ("positions",)},
        "first_different_decision": first_decision, "different_decisions": len(diff),
        "position_error_m_every_10_ticks": err[::10].round(5).tolist(),
    })


if __name__ == "__main__":
    main()
