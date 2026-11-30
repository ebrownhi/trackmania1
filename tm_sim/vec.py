"""Memory-light SB3 VecEnv for TMNF-C: torch-free workers, several envs per worker, slim infos."""

from __future__ import annotations

import multiprocessing as mp

import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

import vec_worker


class LightSubprocVecEnv(VecEnv):
    def __init__(self, specs, envs_per_worker: int = 4):
        """specs: list of (track, seed, make_env kwargs), one per env."""
        ctx = mp.get_context("forkserver")
        groups = [specs[i:i + envs_per_worker] for i in range(0, len(specs), envs_per_worker)]
        self.remotes, self.procs, self.sizes = [], [], [len(g) for g in groups]
        for g in groups:
            remote, work = ctx.Pipe()
            p = ctx.Process(target=vec_worker.worker, args=(work, remote, g), daemon=True)
            p.start()
            work.close()
            self.remotes.append(remote)
            self.procs.append(p)
        self.remotes[0].send(("spaces", None))
        obs_space, act_space = self.remotes[0].recv()
        super().__init__(len(specs), obs_space, act_space)
        self.closed = False

    def _split(self, values):
        out, i = [], 0
        for n in self.sizes:
            out.append(values[i:i + n])
            i += n
        return out

    def reset(self):
        seeds = self._split(list(self._seeds)) if any(s is not None for s in self._seeds) else [None] * len(self.remotes)
        for remote, s in zip(self.remotes, seeds):
            remote.send(("reset", s))
        obs = np.concatenate([r.recv() for r in self.remotes])
        self._reset_seeds()
        self._reset_options()
        return obs

    def step_async(self, actions):
        for remote, a in zip(self.remotes, self._split(list(np.asarray(actions)))):
            remote.send(("step", a))

    def step_wait(self):
        results = [r.recv() for r in self.remotes]
        obs = np.concatenate([x[0] for x in results])
        rews = np.concatenate([x[1] for x in results])
        dones = np.concatenate([x[2] for x in results])
        infos = [i for x in results for i in x[3]]
        return obs, rews, dones, infos

    def close(self):
        if self.closed:
            return
        for r in self.remotes:
            r.send(("close", None))
        for p in self.procs:
            p.join(timeout=10)
        self.closed = True

    # The training loop never needs per-env attribute access.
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
