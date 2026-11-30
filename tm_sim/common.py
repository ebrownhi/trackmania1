"""Shared helpers for the Trackmania (TMNF-C -> live TMNF) experiments.

Run with the TMNF-C venv (it has torch, gymnasium and stable-baselines3):
    PYTHONPATH=code code/external/TMNF-C/build/venv/bin/python tm_sim/<script>.py
"""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))

import numpy as np  # noqa: E402

from tmnf import (  # noqa: E402
    ActionHistoryWrapper,
    InterfaceGapConfig,
    InterfaceGapWrapper,
    TmnfRacingEnv,
)

OUT = os.path.join(ROOT, "results", "tm_sim")
os.makedirs(OUT, exist_ok=True)


def setup_torch(threads: int = 1):
    """On this ARM CPU oneDNN is slower at every batch size we use (batch-10 forward 0.38 vs 0.07 ms; PPO with
    64 envs 5.6k vs 13.8k decisions/s), so it is always off. One thread suits small batches (per-env
    subprocess training); three threads speed up the large-batch update of `--fast` training (7.8k -> 13.8k/s)."""
    import torch

    torch.set_num_threads(threads)
    torch.backends.mkldnn.enabled = False


HOLD_TICKS = 5  # 50 ms policy period, Linesight's default
HIST = 8  # commanded-action history length (drone H2' guardrail)

# Native TMNF-C recipe uses 0.9999 per tick; at a 5-tick hold that is ~0.9995 per decision.
PPO_KW = dict(
    n_steps=256,  # x 16 envs = 4096 decisions per update
    batch_size=1024,
    n_epochs=4,
    learning_rate=2.5e-4,
    gamma=0.9995,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    vf_coef=0.5,
    max_grad_norm=0.5,
    target_kl=0.05,
    policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
)


def make_env(track: str = "a01", cfg: InterfaceGapConfig | None = None, seed: int = 0,
             observation_mode: str = "exact", hist: int = HIST, snapshot_starts: bool = False,
             stuck_progress_epsilon: float = 0.001):
    cfg = cfg or InterfaceGapConfig(hold_ticks=HOLD_TICKS)
    base = TmnfRacingEnv(track, observation_mode=observation_mode, seed=seed,
                         stuck_progress_epsilon=stuck_progress_epsilon)
    env = InterfaceGapWrapper(base, cfg, seed=seed)
    env = ActionHistoryWrapper(env, hist) if hist > 0 else env
    if snapshot_starts:  # training only; evaluation always starts from the grid
        from snapshots import SnapshotStartWrapper

        env = SnapshotStartWrapper(env, seed=seed)
    return env


def rollout(policy, env, seed: int = 0, deterministic: bool = True, max_steps: int = 100_000) -> dict:
    """One episode. Returns the route distance reached (m and fraction), whether it finished, ticks, return."""
    obs, info = env.reset(seed=seed)
    route = float(env.unwrapped.route_length)
    ret, best, steps, actions = 0.0, 0.0, 0, []
    while steps < max_steps:
        a, _ = policy.predict(obs, deterministic=deterministic)
        a = int(a)
        actions.append(a)
        obs, r, term, trunc, info = env.step(a)
        ret += r
        steps += 1
        best = max(best, float(info["state"].progress))
        if term or trunc:
            break
    return {
        "progress_m": best,
        "progress": best / route,
        "finished": bool(info.get("finished", False)),
        "termination": info.get("termination", "running"),
        "ticks": int(info.get("episode_ticks", info.get("ticks", 0))),
        "race_s": int(info.get("episode_ticks", 0)) / 100.0 if info.get("finished") else None,
        "return": ret,
        "policy_steps": steps,
        "action_changes": int(np.sum(np.diff(actions) != 0)) if len(actions) > 1 else 0,
    }


def save_json(name: str, obj) -> str:
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
    return path
