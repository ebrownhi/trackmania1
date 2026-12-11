"""Round-4 items 2-3: live-game finish rates and a live delay ladder, in real time.

One game session (one TMInterface connection) per track; for every policy, injected delay and episode it restarts the
race and drives it in real time, as `live_lockstep.py --realtime`: the game advances at 100 Hz wall clock, the policy
runs in a worker thread on the newest observation every 5 ticks, and its keys apply from the first tick at which both
(a) the worker has answered and (b) the injected delay has elapsed since the observed state. The realized delay of
every decision is recorded, so each cell's delay is measured, not assumed.

Episodes are sampled (stochastic policy), as in TM Exp 3. An episode fails like an Exp 3 evaluation episode:
TMNF-C's race budget for the track (A01 8852 ticks, A02 3406), or 500 ticks below 1 mm of route progress per tick
(the lenient stuck rule; progress from TMNF-C's own route tracker on the game's car transform).

    PYTHONPATH=code code/external/TMNF-C/build/venv/bin/python tm_sim/live_eval.py --track a02 --name a02_nominal \
        --models results/tm_sim/exp1_a02_s{0,1,2}_fast20m_eps02_best.zip --episodes 10
Run through tm_sim/runs/live_round4.sh (starts and closes the game).
"""

from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time

import numpy as np

import common  # noqa: F401  (sys.path)
from common import HOLD_TICKS, save_json, setup_torch
from tmnf.env import DEFAULT_TMNF_ROOT, NEUTRAL_DISCRETE_ACTION, ObservationBuilder, _import_native, discrete_to_keys

ORACLE = os.path.join(DEFAULT_TMNF_ROOT, "oracle")
TMI_SITE = os.path.join(DEFAULT_TMNF_ROOT, "third_party", "venv", "lib", "python3.12", "site-packages")
STUCK_EPS_M, STUCK_TICKS = 0.001, 500


class LiveSession:
    def __init__(self, track: str, port: int):
        sys.path[:0] = [ORACLE, TMI_SITE]
        from determinism_test import TICK_MS, map_command, wait_for_race_start
        from tmi_client import MessageType, TMInterface

        from tmnf.live import RouteTracker, car_state_from_game, game_transform

        self.MT, self.TICK_MS, self.wait_for_race_start = MessageType, TICK_MS, wait_for_race_start
        self.car_state_from_game, self.game_transform = car_state_from_game, game_transform
        native = _import_native(DEFAULT_TMNF_ROOT)
        probe = native.TmnfVectorEnv(1, track=track, thread_count=1, action_repeat=1)
        self.budget_ticks = int(probe.max_race_ticks)
        probe.close()
        self.tracker = RouteTracker(track)
        self.iface = TMInterface(port, timeout=60)
        msg = self.iface.read_message_type()
        if msg != MessageType.SC_ON_CONNECT_SYNC:
            raise RuntimeError(f"expected connect sync, got {msg.name}")
        self.iface.set_timeout(300_000)
        self.iface.set_on_step_period(TICK_MS)
        self.iface.set_speed(1.0)
        for cmd in ("set countdown_speed 5", "set autorewind false", "set use_valseed false",
                    map_command(f"{track.upper()}-Race")):
            self.iface.execute_command(cmd)
        self.iface.respond(msg)
        self.msg, self.state = wait_for_race_start(self.iface)

    def restart(self):
        self.iface.set_input_state(left=False, right=False, accelerate=False, brake=False)
        self.iface.give_up()
        self.iface.respond(self.msg)
        self.msg, self.state = self.wait_for_race_start(self.iface)

    def _advance(self):
        """One tick; returns the finish race time in ms if the car finished on it."""
        MT, finish = self.MT, None
        self.iface.respond(self.msg)
        while True:
            self.msg = self.iface.read_message_type()
            if self.msg == MT.SC_RUN_STEP_SYNC:
                self.iface.read_run_step()
                break
            if self.msg in (MT.SC_CHECKPOINT_COUNT_CHANGED_SYNC, MT.SC_LAP_COUNT_CHANGED_SYNC):
                current, target = self.iface.read_count_change()
                if self.msg == MT.SC_CHECKPOINT_COUNT_CHANGED_SYNC and current == target:
                    finish = int(self.iface.get_simulation_state().race_time)
                    self.iface.prevent_simulation_finish()
                self.iface.respond(self.msg)
                continue
            raise RuntimeError(f"unexpected TMInterface message {self.msg.name}")
        self.state = self.iface.get_simulation_state()
        return finish

    def episode(self, model, hist: int, delay_ticks: int, seed: int) -> dict:
        import torch

        torch.manual_seed(seed)
        builder = ObservationBuilder("exact")
        history = np.zeros((hist, 12), np.float32)
        history[:, NEUTRAL_DISCRETE_ACTION] = 1.0
        jobs, done = queue.Queue(maxsize=1), queue.Queue()

        def worker():
            while True:
                item = jobs.get()
                if item is None:
                    return
                obs, tick = item
                done.put((int(model.predict(obs, deterministic=False)[0]), tick))

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        self.tracker.reset(*self.game_transform(self.state))
        keys = discrete_to_keys(NEUTRAL_DISCRETE_ACTION)
        pending, delays = [], []  # (apply_tick, action, obs_tick)
        ticks, busy, stuck, late, finish, best = 0, False, 0, 0, None, float(self.tracker.state.unwrapped_progress)
        t_start = time.perf_counter()
        try:
            while ticks < self.budget_ticks:
                if ticks % HOLD_TICKS == 0 and not busy:
                    obs = np.concatenate([builder.build(self.car_state_from_game(self.state, self.tracker)),
                                          history.ravel()])
                    jobs.put((obs, ticks))
                    busy = True
                try:
                    a, obs_tick = done.get_nowait()
                    busy = False
                    pending.append((obs_tick + delay_ticks, a, obs_tick))
                    history = np.roll(history, -1, axis=0)  # commanded history, as in training
                    history[-1] = 0.0
                    history[-1, a] = 1.0
                except queue.Empty:
                    pass
                ready = [p for p in pending if p[0] <= ticks]
                if ready:  # the newest effective command wins; older pending ones are superseded
                    _, a, obs_tick = ready[-1]
                    keys = discrete_to_keys(a)
                    delays.append(ticks - obs_tick)
                    pending = [p for p in pending if p[0] > ticks]
                left, right, gas, brake = keys
                self.iface.set_input_state(left=left, right=right, accelerate=gas, brake=brake)
                prev = float(self.tracker.state.unwrapped_progress)
                finish = self._advance()
                ticks += 1
                R, p = self.game_transform(self.state)
                self.tracker.step(R, p)
                progress = float(self.tracker.state.unwrapped_progress)
                best = max(best, progress)
                if finish is not None:
                    break
                stuck = stuck + 1 if progress - prev <= STUCK_EPS_M else 0
                if stuck >= STUCK_TICKS:
                    break
                slack = t_start + ticks * self.TICK_MS / 1000.0 - time.perf_counter()
                if slack > 0:
                    time.sleep(slack)
                else:
                    late += 1
        finally:
            jobs.put(None)
        d = np.array(delays) if delays else np.zeros(1)
        return {"finished": finish is not None, "race_s": finish / 1000.0 if finish is not None else None,
                "termination": "finish" if finish is not None else ("stuck" if stuck >= STUCK_TICKS else "budget"),
                "progress": best / self.tracker.length, "ticks": ticks, "late_ticks": late,
                "wall_s": time.perf_counter() - t_start, "delay_ticks_mean": float(d.mean()),
                "delay_ticks_max": int(d.max()), "delay_ticks_hist": {str(k): int(v) for k, v in
                                                                       zip(*np.unique(d, return_counts=True))}}

    def close(self):
        try:
            self.iface.set_input_state(left=False, right=False, accelerate=False, brake=False)
            self.iface.respond(self.msg)
        finally:
            self.iface.close()
            self.tracker.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--track", required=True)
    p.add_argument("--name", required=True, help="output: results/tm_sim/live_<name>.json")
    p.add_argument("--delays-ms", type=int, nargs="+", default=[0], help="injected on top of the measured live delay")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--port", type=int, default=8479)
    p.add_argument("--resume", action="store_true",
                   help="keep episodes already saved in live_<name>.json and append only missing episodes up to "
                        "--episodes (saved after every episode so interruptions lose no work)")
    args = p.parse_args()
    setup_torch()
    from stable_baselines3 import PPO

    import json

    out_path = os.path.join(common.OUT, f"live_{args.name}.json")
    out = json.load(open(out_path))["results"] if args.resume and os.path.exists(out_path) else {}
    todo = [
        (m, d) for m in args.models for d in args.delays_ms
        if len(out.get(os.path.basename(m), {}).get(str(d), [])) < args.episodes
    ]
    if not todo:
        print("nothing to do")
        return
    session = LiveSession(args.track, args.port)
    t0 = time.time()
    try:
        for path in args.models:
            key = os.path.basename(path)
            delays = [d for m, d in todo if m == path]
            if not delays:
                continue
            model = PPO.load(path, device="cpu")
            hist = (model.observation_space.shape[0] - 61) // 12
            for d_ms in delays:
                rows = list(out.get(key, {}).get(str(d_ms), []))
                for ep in range(len(rows), args.episodes):
                    session.restart()
                    r = session.episode(model, hist, d_ms // 10, seed=20_000 + ep)
                    rows.append(r)
                    out.setdefault(key, {})[str(d_ms)] = rows
                    save_json(f"live_{args.name}.json", {"args": vars(args), "budget_ticks": session.budget_ticks,
                                                         "results": out})
                    print(f"{key:<40} {d_ms:>4} ms ep {ep}: {r['termination']:<6} race {r['race_s']} "
                          f"prog {r['progress']:.2f} delay {r['delay_ticks_mean']:.2f} (max {r['delay_ticks_max']}) "
                          f"late {r['late_ticks']}  [{time.time() - t0:.0f}s]", flush=True)
    finally:
        session.close()


if __name__ == "__main__":
    main()
