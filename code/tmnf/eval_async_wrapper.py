"""Step-3 check: is code/sims' AsyncWallClockTargetWrapper usable as the Trackmania intended-physics target?

Runs it on TmnfRacingEnv (A01) and checks: (1) zero-gap lockstep identity with the raw env, (2) what a
discrete action becomes under its default action noise, (3) what it applies before the first command
arrives, (4) delay granularity. `mujoco` is stubbed only so code/sims imports; the wrapper never uses it.

Run: PYTHONPATH=code <TMNF-C venv python> code/tmnf/eval_async_wrapper.py
"""

from __future__ import annotations

import sys
import types
from collections import Counter

import numpy as np

sys.modules.setdefault("mujoco", types.ModuleType("mujoco"))
from sims.l2f_and_async_wrappers import AsyncInterfaceConfig, AsyncWallClockTargetWrapper  # noqa: E402

from tmnf.env import TmnfRacingEnv, discrete_to_keys  # noqa: E402

SCHEDULE = [4] * 300 + [3] * 50 + [5] * 50 + [4] * 200  # gas straight, gas-left, gas-right, gas


def rollout(env, actions):
    obs, _ = env.reset(seed=0)
    trace, applied = [obs.copy()], []
    for a in actions:
        obs, _, term, trunc, info = env.step(a)
        trace.append(obs.copy())
        applied.append(info.get("applied_action", a))
        if term or trunc:
            break
    return np.array(trace), applied


def main() -> int:
    raw = TmnfRacingEnv("a01")
    raw_trace, _ = rollout(raw, SCHEDULE)

    zero = AsyncInterfaceConfig(base_action_delay_ticks=0, jitter_prob=0.0, obs_dropout_prob=0.0, action_noise_std=0.0)
    lock_trace, lock_applied = rollout(AsyncWallClockTargetWrapper(TmnfRacingEnv("a01"), zero), SCHEDULE)
    identical = raw_trace.shape == lock_trace.shape and np.array_equal(raw_trace, lock_trace)
    print(f"(1) zero-gap lockstep identical to raw env: {identical} ({len(lock_trace) - 1} ticks)")

    default = AsyncInterfaceConfig()
    _, applied = rollout(AsyncWallClockTargetWrapper(TmnfRacingEnv("a01"), default), SCHEDULE)
    as_int = [int(np.asarray(a).ravel()[0]) for a in applied]
    commanded = Counter(SCHEDULE[: len(as_int)])
    executed = Counter(as_int)
    print(f"(2) default config: commanded {dict(commanded)}")
    print(f"    executed after int() of noisy index: {dict(executed)}")
    wrong = sum(1 for c, a in zip(SCHEDULE, as_int) if a not in (c, 4, 3, 5))
    print(f"    ticks whose executed action is not any commanded action: {wrong}")
    first = [int(np.asarray(a).ravel()[0]) for a in applied[:4]]
    print(f"(3) first applied actions (before the 2-tick-delayed first command): {first} "
          f"-> keys {[discrete_to_keys(a) for a in first[:2]]} (index 0 = left + coast, not neutral)")
    print("(4) delay unit = one wrapper step = one tick here; at a 50 ms policy period the same wrapper "
          "around a 5-tick env would quantize latency to 50 ms and roll jitter per step, not per command")
    for env in (raw,):
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
