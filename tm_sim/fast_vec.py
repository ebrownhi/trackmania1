"""Fast SB3 VecEnv over TMNF-C's native batched env, for nominal (lockstep) training.

One native `TmnfVectorEnv` with N envs stepped on C threads; the 5-tick hold is the native
`action_repeat`, so Python never runs per tick. Observations come from `build_batch`, a vectorized copy
of `tmnf.ObservationBuilder.build` (exact mode) that `tests/test_tmnf_env.py` checks against the
per-env builder, plus the same 8-step commanded one-hot history as `ActionHistoryWrapper`.

Same as the per-env stack (`common.make_env`, lockstep): observation, action history, hold, termination
rules (stuck/off-track grace, stuck epsilon). One difference: the native env discounts reward within the
hold (per-tick weights 0.9999^k, TMNF-C's recipe); `InterfaceGapWrapper` sums the ticks undiscounted.
The relative difference per decision is below 5e-4. Evaluation always uses the per-env stack.

Action delay (H2 latency randomization): with `delay_ticks=(lo, hi)` each episode draws d ~ U{lo..hi} ticks and a
command issued at tick t takes effect at tick t + d, exactly as `InterfaceGapWrapper(action_delay_ticks=d)` (neutral
until the first command arrives; the newest effective command wins). The native env then runs at
`action_repeat=1` and the hold is a Python loop over 5 ticks, so rewards are summed per tick like the per-env stack.
An env whose episode ends inside a hold is restored to the start snapshot at the end of the hold (the native
same-step autoreset would otherwise advance the new episode by the rest of the hold). Jitter, input drops and
observation gaps are not supported here; train those with `vec.LightSubprocVecEnv`.
"""

from __future__ import annotations

import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

import common  # noqa: F401  (sys.path)
from tmnf.env import DEFAULT_TMNF_ROOT, DISCRETE_ACTION_COUNT, NEUTRAL_DISCRETE_ACTION, _import_native

LOOKAHEAD_M = np.array([5.0, 10.0, 20.0, 35.0, 55.0, 80.0, 110.0, 150.0])


def quat_to_matrix_batch(q: np.ndarray) -> np.ndarray:
    """(N, 4) (x, y, z, w) -> (N, 3, 3) car -> world, same formula as tmnf.env._quat_to_matrix."""
    x, y, z, w = (q[:, i].astype(np.float64) for i in range(4))
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - z * w)
    R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w)
    R[:, 2, 1] = 2 * (y * z + x * w)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def build_batch(obs: dict[str, np.ndarray]) -> np.ndarray:
    """Native observation dict -> (N, 61) float32, exact mode of ObservationBuilder.build."""
    v = obs["vehicle"].astype(np.float64)
    race = obs["race"].astype(np.float64)
    cl = obs["centerline"].astype(np.float64)
    R = quat_to_matrix_batch(v[:, 3:7])
    to_car = lambda vec: np.einsum("nji,nj->ni", R, vec)  # noqa: E731  R^T @ vec per env
    n = len(v)
    half = race[:, 6]
    parts = [
        R[:, 1, :],  # world up (0, 1, 0) in the car frame
        to_car(v[:, 7:10]) / 100.0,
        to_car(v[:, 10:13]) / 10.0,
        v[:, 13:17] / 100.0,
        v[:, 33:34] / 10000.0,
        v[:, 21:25],
        v[:, 25:29],
        v[:, 17:21],
        obs["gear"].astype(np.float64).reshape(n, 1) / 5.0,
        (race[:, 5] / np.maximum(half, 1.0)).reshape(n, 1),
        (half / 50.0).reshape(n, 1),
        (cl[:, :, :3] / LOOKAHEAD_M[None, :, None]).reshape(n, 24),
        cl[:, :, 3] / 50.0,
    ]
    return np.concatenate(parts, axis=1).astype(np.float32)


class FastTmnfVecEnv(VecEnv):
    def __init__(self, track: str, num_envs: int, thread_count: int = 4, hold_ticks: int = 5, hist: int = 8,
                 stuck_grace_ticks: int = 500, off_track_grace_ticks: int = 100,
                 stuck_progress_epsilon: float = 0.001, delay_ticks: tuple[int, int] | None = None, seed: int = 0,
                 root=DEFAULT_TMNF_ROOT):
        import gymnasium as gym

        native = _import_native(root)
        self.names = native.TERMINATION_NAMES
        self.hold_ticks = hold_ticks
        self.delay_range = delay_ticks
        self.rng = np.random.default_rng(seed)
        if delay_ticks is not None:
            lo, hi = delay_ticks
            if not 0 <= lo <= hi:
                raise ValueError("delay_ticks must be (lo, hi) with 0 <= lo <= hi")
            self.max_lag = (hi + hold_ticks - 1) // hold_ticks
            self.commands = np.full((num_envs, self.max_lag + 1), NEUTRAL_DISCRETE_ACTION, np.int32)  # [:, 0] newest
            self.decisions = np.zeros(num_envs, np.int64)  # commands issued this episode
            self.delay = np.zeros(num_envs, np.int64)
        self.native = native.TmnfVectorEnv(
            num_envs, thread_count=thread_count, action_repeat=1 if delay_ticks else hold_ticks,
            action_space="discrete",
            off_track_grace_ticks=off_track_grace_ticks, stuck_grace_ticks=stuck_grace_ticks,
            stuck_progress_epsilon=stuck_progress_epsilon, track=track, root=root)
        self.hist = hist
        self.history = np.zeros((num_envs, hist, DISCRETE_ACTION_COUNT), np.float32)
        size = 61 + hist * DISCRETE_ACTION_COUNT
        super().__init__(num_envs, gym.spaces.Box(-np.inf, np.inf, (size,), np.float32),
                         gym.spaces.Discrete(DISCRETE_ACTION_COUNT))
        self.closed = False
        self._actions = None

    def _neutral_history(self, rows):
        self.history[rows] = 0.0
        self.history[rows, :, NEUTRAL_DISCRETE_ACTION] = 1.0

    def _with_history(self, base):
        return np.concatenate([base, self.history.reshape(self.num_envs, -1)], axis=1)

    def _new_episodes(self, rows):
        if self.delay_range is not None:
            lo, hi = self.delay_range
            self.delay[rows] = self.rng.integers(lo, hi + 1, size=len(self.delay[rows]))
            self.decisions[rows] = 0
            self.commands[rows] = NEUTRAL_DISCRETE_ACTION

    def reset(self):
        obs, _ = self.native.reset(seed=0)
        if self.delay_range is not None:
            self._start = self.native.capture([0])[0]  # every env starts from the same grid state
        self._neutral_history(slice(None))
        self._new_episodes(np.arange(self.num_envs))
        return self._with_history(build_batch(obs))

    def step_async(self, actions):
        self._actions = np.asarray(actions, dtype=np.int32).reshape(self.num_envs)

    def _delayed_hold(self):
        """Run one hold tick by tick with each env's own delay; returns the same tuple as a native step plus the
        final-observation batch of envs that ended (rows of the others are unused)."""
        n = self.num_envs
        rows = np.arange(n)
        self.commands = np.roll(self.commands, 1, axis=1)
        self.commands[:, 0] = self._actions
        current = self.decisions  # index of the command just issued
        self.decisions = self.decisions + 1
        rewards = np.zeros(n, np.float64)
        term = np.zeros(n, bool)
        trunc = np.zeros(n, bool)
        ended = np.zeros(n, bool)
        reasons = np.zeros(n, np.int64)
        ticks = np.zeros(n, np.int64)
        final = None
        for j in range(self.hold_ticks):
            # Command m (issued at tick hold*m) is effective from tick hold*m + d, so at tick hold*n + j the
            # newest effective command is n - ceil((d - j) / hold); before the first arrives the car gets neutral.
            lag = np.maximum(self.delay - j + self.hold_ticks - 1, 0) // self.hold_ticks
            act = np.where(lag <= current, self.commands[rows, np.minimum(lag, self.max_lag)],
                           NEUTRAL_DISCRETE_ACTION).astype(np.int32)
            obs, r, t, tr, _ = self.native.step(act)
            live = ~ended
            rewards[live] += r[live]
            new = live & (t | tr)
            if new.any():
                term[new], trunc[new] = t[new], tr[new]
                reasons[new] = self.native.termination_reasons[new]
                ticks[new] = self.native.completed_episode_ticks[new]
                fin = build_batch(self.native.final_observations)
                final = fin if final is None else np.where(new[:, None], fin, final)
                ended |= new
        if ended.any():
            idx = np.flatnonzero(ended)
            obs = self.native.restore(idx, [self._start] * len(idx))
            self._new_episodes(idx)
        return obs, rewards, term, trunc, final, reasons, ticks

    def step_wait(self):
        if self.delay_range is not None:
            obs, rewards, term, trunc, final_base, reasons, ticks = self._delayed_hold()
        else:
            obs, rewards, term, trunc, _ = self.native.step(self._actions)
            rewards, term, trunc = rewards.copy(), term.copy(), trunc.copy()
        done = term | trunc
        self.history = np.roll(self.history, -1, axis=1)
        self.history[:, -1] = 0.0
        self.history[np.arange(self.num_envs), -1, self._actions] = 1.0
        infos = [{} for _ in range(self.num_envs)]
        if done.any():
            idx = np.flatnonzero(done)
            if self.delay_range is None:
                final_base = build_batch(self.native.final_observations)
                reasons = self.native.termination_reasons
                ticks = self.native.completed_episode_ticks
            final = self._with_history(final_base)
            for i in idx:
                infos[i] = {
                    "terminal_observation": final[i],
                    "TimeLimit.truncated": bool(trunc[i] and not term[i]),
                    "termination": self.names.get(int(reasons[i]), str(int(reasons[i]))),
                    "finished": int(reasons[i]) == 1,
                    "episode_ticks": int(ticks[i]),
                }
            self._neutral_history(idx)
        return self._with_history(build_batch(obs)), rewards.astype(np.float32), done, infos

    def close(self):
        if not self.closed:
            self.native.close()
            self.closed = True

    def get_attr(self, attr_name, indices=None):
        if attr_name == "render_mode":
            return [None] * self.num_envs
        raise NotImplementedError(attr_name)

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError(attr_name)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError(method_name)

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs
