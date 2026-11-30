"""Torch-free worker for `vec.LightSubprocVecEnv`.

Kept in its own module that imports neither torch nor stable-baselines3, so each worker process holds only
the native env and numpy. Measured on the ARM laptop: a TMNF-C env is ~78 MB resident (track data); SB3's
SubprocVecEnv worker adds ~290 MB of torch per env on top, so 16 envs went from ~5.9 GB to ~1.4 GB.
Each worker hosts several envs and returns only the info keys training needs (no CarState objects).
"""

from __future__ import annotations

import numpy as np

KEEP_INFO = ("termination", "finished", "episode_ticks")


def _make(spec):
    import common  # noqa: F401  (sys.path)
    from common import make_env

    track, seed, kwargs = spec
    return make_env(track, seed=seed, **kwargs)


def worker(remote, parent_remote, specs):
    parent_remote.close()
    envs = [_make(s) for s in specs]
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                obs, rews, dones, infos = [], [], [], []
                for env, a in zip(envs, data):
                    o, r, term, trunc, info = env.step(a)
                    done = term or trunc
                    slim = {k: info[k] for k in KEEP_INFO if k in info}
                    slim["TimeLimit.truncated"] = bool(trunc and not term)
                    if done:
                        slim["terminal_observation"] = o
                        o, _ = env.reset()
                    obs.append(o)
                    rews.append(r)
                    dones.append(done)
                    infos.append(slim)
                remote.send((np.stack(obs), np.array(rews, np.float32), np.array(dones), infos))
            elif cmd == "reset":
                seeds = data or [None] * len(envs)
                remote.send(np.stack([env.reset(seed=s)[0] for env, s in zip(envs, seeds)]))
            elif cmd == "spaces":
                remote.send((envs[0].observation_space, envs[0].action_space))
            elif cmd == "close":
                for env in envs:
                    env.close()
                remote.close()
                break
            else:
                raise ValueError(cmd)
    except KeyboardInterrupt:
        pass
