"""Fast SB3 VecEnv over TMNF-C's native batched env, for nominal (lockstep) training.

One native `TmnfVectorEnv` with N envs stepped on C threads; the 5-tick hold is the native
`action_repeat`, so Python never runs per tick. Observations come from `build_batch`, a vectorized copy
of `tmnf.ObservationBuilder.build` (exact mode) that `tests/test_tmnf_env.py` checks against the
per-env builder, plus the same 8-step commanded one-hot history as `ActionHistoryWrapper`.

Same as the per-env stack (`common.make_env`, lockstep): observation, action history, hold, termination
rules (stuck/off-track grace, stuck epsilon). One difference: the native env discounts reward within the
hold (per-tick weights 0.9999^k, TMNF-C's recipe); `InterfaceGapWrapper` sums the ticks undiscounted.
The relative difference per decision is below 5e-4. Evaluation always uses the per-env stack.
Interface gaps (delay, jitter, dropout) are not supported here; train those with `vec.LightSubprocVecEnv`.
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
                 stuck_progress_epsilon: float = 0.001, root=DEFAULT_TMNF_ROOT):
        import gymnasium as gym

        native = _import_native(root)
        self.names = native.TERMINATION_NAMES
        self.native = native.TmnfVectorEnv(
            num_envs, thread_count=thread_count, action_repeat=hold_ticks, action_space="discrete",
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

    def reset(self):
        obs, _ = self.native.reset(seed=0)
        self._neutral_history(slice(None))
        return self._with_history(build_batch(obs))

    def step_async(self, actions):
        self._actions = np.asarray(actions, dtype=np.int32).reshape(self.num_envs)

    def step_wait(self):
        obs, rewards, term, trunc, _ = self.native.step(self._actions)
        rewards, term, trunc = rewards.copy(), term.copy(), trunc.copy()
        done = term | trunc
        self.history = np.roll(self.history, -1, axis=1)
        self.history[:, -1] = 0.0
        self.history[np.arange(self.num_envs), -1, self._actions] = 1.0
        infos = [{} for _ in range(self.num_envs)]
        if done.any():
            idx = np.flatnonzero(done)
            final = self._with_history(build_batch(self.native.final_observations))
            reasons = self.native.termination_reasons
            ticks = self.native.completed_episode_ticks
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
