"""TM Exp 1: nominal PPO on the TMNF-C source (lockstep, 50 ms hold, 8-step commanded history).

The Trackmania analogue of the drone's nominal policy: train in the source with no interface gap and
record greedy progress / finish / race time on the source itself. Later experiments evaluate these
checkpoints across the interface-gap ladder and on the live game.

    PYTHONPATH=code code/external/TMNF-C/build/venv/bin/python tm_sim/exp1_nominal_ppo.py \
        --track a01 --steps 3000000 --seed 0
"""

from __future__ import annotations

import argparse
import os
import time

import common  # noqa: F401  (sys.path)
from common import OUT, PPO_KW, make_env, rollout, save_json, setup_torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--track", default="a01")
    p.add_argument("--steps", type=int, default=3_000_000, help="policy steps (50 ms decisions)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-envs", type=int, default=16)
    p.add_argument("--envs-per-worker", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=250_000)
    p.add_argument("--tag", default="")
    p.add_argument("--recipe", default="v2", choices=("v1", "v2"),
                   help="v1: raw rewards, constant lr (unstable: greedy flips between finishing and crashing). "
                        "v2: reward normalization (not obs), linear lr decay to 0, best-checkpoint saving")
    p.add_argument("--fast", action="store_true",
                   help="native batched TMNF-C env (fast_vec.FastTmnfVecEnv), lockstep only; "
                        "n_steps 128 x n-envs per update, minibatch 2048")
    p.add_argument("--env-threads", type=int, default=2)
    p.add_argument("--torch-threads", type=int, default=None, help="default 3 with --fast, else 1")
    p.add_argument("--stuck-epsilon", type=float, default=0.02,
                   help="m of progress per tick below which a tick counts as stuck. 0.02 is TMNF-C's recipe; the "
                        "TmnfVectorEnv default 0.001 (used by every run before 2026-11-30) let policies dither "
                        "in place without being cut off, and 3 of 6 seeds failed to learn")
    p.add_argument("--resume", action="store_true", help="continue from the newest checkpoint of this run name")
    p.add_argument("--snapshot-starts", action="store_true",
                   help="TMNF-C recipe: half of training resets start from the agent's own earlier states")
    p.add_argument("--train-delay-ticks", type=int, nargs=2, metavar=("LO", "HI"), default=None,
                   help="H2 latency randomization (--fast only): each training episode draws an action delay "
                        "d ~ U{LO..HI} ticks (10 ms each). Evaluation during training stays at 0 ms")
    p.add_argument("--hist", type=int, default=8,
                   help="commanded-action history length in the observation (8 = default; 1 = a_{t-1} only, "
                        "the H2 ablation of Theorem 2.2)")
    args = p.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import VecMonitor, VecNormalize
    from vec import LightSubprocVecEnv

    setup_torch(args.torch_threads or (3 if args.fast else 1))
    name = f"exp1_{args.track}_s{args.seed}{args.tag}"
    kw = dict(PPO_KW)
    if args.fast:
        if args.snapshot_starts:
            raise SystemExit("--snapshot-starts is not supported with --fast")
        from fast_vec import FastTmnfVecEnv

        venv = VecMonitor(FastTmnfVecEnv(args.track, args.n_envs, thread_count=args.env_threads, hist=args.hist,
                                         stuck_progress_epsilon=args.stuck_epsilon,
                                         delay_ticks=tuple(args.train_delay_ticks) if args.train_delay_ticks else None,
                                         seed=args.seed))
        kw.update(n_steps=128, batch_size=2048)
    else:
        if args.train_delay_ticks:
            raise SystemExit("--train-delay-ticks needs --fast")
        env_kw = {"snapshot_starts": True} if args.snapshot_starts else {}
        env_kw["stuck_progress_epsilon"] = args.stuck_epsilon
        venv = VecMonitor(LightSubprocVecEnv([(args.track, 1000 * args.seed + i, env_kw)
                                              for i in range(args.n_envs)], envs_per_worker=args.envs_per_worker))
    if args.recipe == "v2":
        # Observations stay raw so the same ObservationBuilder output feeds the live game unchanged.
        venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=kw["gamma"])
        lr0 = kw["learning_rate"]
        kw["learning_rate"] = lambda frac: lr0 * frac  # frac goes 1 -> 0 over training
    if args.hist != 8 and not args.fast:
        raise SystemExit("--hist other than 8 needs --fast")
    eval_env = make_env(args.track, seed=99, stuck_progress_epsilon=args.stuck_epsilon, hist=args.hist)
    ckpt_dir = os.path.join(OUT, "checkpoints", name)
    os.makedirs(ckpt_dir, exist_ok=True)
    best = {"key": None}

    def score(r):  # finished beats not; then faster; else further
        return (1, -r["race_s"]) if r["finished"] else (0, r["progress"])

    curve, t0 = [], time.time()
    if args.resume:
        # Continue an interrupted run from its newest per-eval checkpoint. Weights, optimizer and step count
        # are restored; RNG and env states are not, so the continuation is not bit-identical to an
        # uninterrupted run (recorded under "resumed_from" in the JSON).
        import json

        latest = sorted(f for f in os.listdir(ckpt_dir) if f.endswith(".zip"))[-1]
        model = PPO.load(os.path.join(ckpt_dir, latest), env=venv, device="cpu")
        with open(os.path.join(OUT, f"{name}.json")) as f:
            curve = [r for r in json.load(f)["curve"] if r["steps"] <= model.num_timesteps]
        for r in curve:
            if best["key"] is None or score(r) > best["key"]:
                best.update(key=score(r), steps=r["steps"], result=r)
        t0 -= curve[-1]["wall_s"] if curve else 0.0
        args.resumed_from = latest
        print(f"[{name}] resumed from {latest} at {model.num_timesteps:,} steps", flush=True)
    else:
        model = PPO("MlpPolicy", venv, seed=args.seed, verbose=0, device="cpu", **kw)

    class Eval(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next = (model.num_timesteps // args.eval_every + 1) * args.eval_every

        def _on_step(self):
            if self.num_timesteps >= self.next:
                self.next += args.eval_every
                r = rollout(self.model, eval_env)
                ep = [e["r"] for e in self.model.ep_info_buffer]
                row = {"steps": self.num_timesteps, "wall_s": round(time.time() - t0, 1),
                       "train_ep_return": float(sum(ep) / len(ep)) if ep else None, **r}
                curve.append(row)
                self.model.save(os.path.join(ckpt_dir, f"{self.num_timesteps:09d}.zip"))
                if best["key"] is None or score(r) > best["key"]:
                    best.update(key=score(r), steps=self.num_timesteps, result=r)
                    self.model.save(os.path.join(OUT, f"{name}_best.zip"))
                tr = row["train_ep_return"]
                print(f"[{name}] {row['steps']:>9,} steps {row['wall_s']:>6.0f}s  greedy {r['progress_m']:6.0f} m "
                      f"({r['progress']:.2f}) {r['termination']:<9} race {r['race_s']}  "
                      f"train ret {tr if tr is None else round(tr, 1)}", flush=True)
                save_json(f"{name}.json", {"args": vars(args), "ppo": {k: str(v) for k, v in kw.items()},
                                           "curve": curve})
            return True

    model.learn(args.steps - model.num_timesteps, callback=Eval(), reset_num_timesteps=not args.resume)
    model.save(os.path.join(OUT, f"{name}.zip"))
    def summarize(m):
        runs = [rollout(m, eval_env, deterministic=True)] + [rollout(m, eval_env, seed=s, deterministic=False)
                                                             for s in range(10)]
        return {
            "greedy": runs[0],
            "sampled_finish_rate": sum(f["finished"] for f in runs[1:]) / 10,
            "sampled_mean_progress": sum(f["progress"] for f in runs[1:]) / 10,
        }

    summary = {"last": summarize(model)}
    if best["key"] is not None:
        summary["best"] = summarize(PPO.load(os.path.join(OUT, f"{name}_best.zip"), device="cpu"))
    save_json(f"{name}.json", {"args": vars(args), "ppo": {k: str(v) for k, v in kw.items()},
                               "curve": curve, "final": summary,
                               "best": {"steps": best.get("steps"), "result": best.get("result")},
                               "wall_s": time.time() - t0})
    print(f"[{name}] final {summary}", flush=True)
    venv.close()


if __name__ == "__main__":
    main()
