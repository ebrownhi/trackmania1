"""
Exp 4c: the Exp 4b drone students on the Trackmania delay grid (TRACKMANIA_NEXT_STEPS.md item 1).

The Trackmania nominal policies are trained at d = 0 with an 8-step commanded history and then evaluated at every
delay. The like-for-like drone policy is therefore Exp 4b's `nominal_d0_buffer16` (trained at d = 0, 16-step action
buffer). The fixed-d `buffer16` and `a_prev` students were trained at the delay they are evaluated at. This
re-runs it, and the latency-randomized students, on a finer grid that matches TM Exp 2/3 (both use 10 ms ticks):
d in {0, 4, 6, 8, 10, 12, 14, 16, 20, 30} ticks = 0-300 ms. Reported as finish rate = 1 - crash rate (2 laps without
exceeding 1 m tracking error), so it reads like the Trackmania finish rate.

Students (3 seeds each, DAgger in L2F exactly as Exp 4b):
  nominal_d0_buffer16   d = 0 in training                      (TM nominal analogue)
  rand_a_prev           d ~ U{0..16}, a_{t-1} only               (Exp 4b)
  rand_buffer16         d ~ U{0..16}, 16-step buffer             (Exp 4b)
  rand30_buffer32       d ~ U{0..30}, 32-step buffer             (the TM H2 range, 0-300 ms)

    PYTHONPATH=code ~/drone_venv/bin/python real_sim/exp4c_delay_grid_vs_tm.py
"""

import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import np, save_json  # noqa: E402
import exp4b_latency_rand as exp4b  # noqa: E402
from exp4b_latency_rand import dagger, evaluate, student_factory  # noqa: E402

# Exp 4b's evaluate() builds a new PyBullet target (a CtrlAviary physics client) per episode and never disconnects
# it. Harmless for 4b's 15 cells; 4c evaluates 60 target episodes per job, and the leaked clients grew one worker to
# 2.4 GB (the kernel OOM killer stopped the first run). Close the previous episode's client before making the next.
_last_env = {}


def _make_env_closing(domain, d, seed):
    prev = _last_env.pop("env", None)
    backend = getattr(prev, "backend", None)
    if backend is not None and getattr(backend, "name", "") == "pybullet":
        backend.env.close()
    env = _orig_make_env(domain, d, seed)
    _last_env["env"] = env
    return env


_orig_make_env = exp4b.make_env
exp4b.make_env = _make_env_closing

DELAYS = [0, 4, 6, 8, 10, 12, 14, 16, 20, 30]
SEEDS = [0, 1, 2]
N_EVAL_EPS = int(os.environ.get("EXP4C_EPS", 6))
N_WORKERS = int(os.environ.get("EXP4C_WORKERS", 4))
STUDENTS = {  # name: (hist, d_max for training; 0 = nominal)
    "nominal_d0_buffer16": (16, 0),
    "rand_a_prev": (1, 16),
    "rand_buffer16": (16, 16),
    "rand30_buffer32": (32, 30),
}


def student_job(args):
    from sims.drone_pair import Course

    name, seed = args
    hist, d_max = STUDENTS[name]
    course = Course()
    t0 = time.time()
    model = dagger(course, hist, 1, lambda r: int(r.integers(0, d_max + 1)), seed=seed)
    ev = {d: {dom: evaluate(student_factory(model), course, dom, d, 3000 + 10 * seed, hist=hist, stack=1,
                            n_eps=N_EVAL_EPS)
              for dom in ("source", "target")} for d in DELAYS}
    return name, seed, time.time() - t0, ev


def two_level_ci(per_seed_rates, n_eps, n_boot=10_000, seed=0):
    """95% CI of the finish rate, resampling seeds and then episodes within each seed, as TM Exp 3
    (tm_sim/summarize_exp3.py). Outcomes are binary, so resampling a seed's n_eps episodes is Binomial(n_eps, p_s)."""
    rng = np.random.default_rng(seed)
    p = np.asarray(per_seed_rates, float)
    idx = rng.integers(0, len(p), (n_boot, len(p)))
    vals = rng.binomial(n_eps, p[idx]).mean(axis=1) / n_eps
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]


def main():
    t0 = time.time()
    jobs = [(n, s) for n in STUDENTS for s in SEEDS]
    with mp.get_context("spawn").Pool(N_WORKERS) as pool:
        outs = pool.map(student_job, jobs, chunksize=1)
    res = {"delays_ticks": DELAYS, "tick_ms": 10, "seeds": SEEDS, "eval_eps_per_seed": N_EVAL_EPS,
           "wall_s": time.time() - t0, "students": {}}
    for name in STUDENTS:
        res["students"][name] = {}
        for dom in ("source", "target"):
            cells = {}
            for d in DELAYS:
                fin = [1.0 - ev[d][dom]["crash"] for n, s, _, ev in outs if n == name]
                cells[str(d)] = {"finish_mean": float(np.mean(fin)), "finish_per_seed": fin,
                                 "finish_ci95": two_level_ci(fin, N_EVAL_EPS),
                                 "gates_mean": float(np.mean([ev[d][dom]["gates"] for n, s, _, ev in outs if n == name]))}
            res["students"][name][dom] = cells
    # The 6-episode run (exp4c_delay_grid_vs_tm.json) is kept; other episode counts get their own file.
    save_json("exp4c_delay_grid_vs_tm.json" if N_EVAL_EPS == 6 else f"exp4c_delay_grid_vs_tm_{N_EVAL_EPS}eps.json", res)
    for dom in ("source", "target"):
        print(f"\n[{dom}] finish rate (1 - crash), mean [95% CI] over 3 seeds x {N_EVAL_EPS} eps")
        print("| Student | " + " | ".join(f"{10 * d} ms" for d in DELAYS) + " |")
        print("| --- |" + " --- |" * len(DELAYS))
        for name in STUDENTS:
            c = res["students"][name][dom]
            print(f"| {name} | " + " | ".join(
                f"{c[str(d)]['finish_mean']:.2f} [{c[str(d)]['finish_ci95'][0]:.2f}, {c[str(d)]['finish_ci95'][1]:.2f}]"
                for d in DELAYS) + " |")


if __name__ == "__main__":
    main()
