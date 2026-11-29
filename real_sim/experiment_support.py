"""Common metrics and seed-level analysis for the post-audit experiments."""
from __future__ import annotations

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from provenance import EpisodeLog, plain
from racing_env import evaluate_racing

COURSES = ('figure8', 'ellipse3d')
DOMAINS = {'source_l2f': ('source', 0, 1.), 'target_nominal': ('target', 2, 1.),
           'target_perturbed': ('target', 3, 1.2)}
METRICS = ('completion', 'clean_completion', 'gate_frac', 'crash_rate', 'median_lap_s', 'track_err_m', 'smoothness')
METRIC_DEFINITIONS = {'completion': 'All 12 gates within radius 0.35m and no failure threshold',
    'clean_completion': 'All 12 gate centers within radius 0.25m; no physical gate contacts simulated',
    'gate_frac': 'Number of passed gates / 12', 'crash_rate': 'Deviation >1.6m, altitude <0.08m, inverted or nonfinite',
    'median_lap_s': 'Within-seed median over completed laps (not necessarily completed episodes)',
    'track_err_m': 'Mean episode mean distance to sampled centerline',
    'smoothness': 'Mean episode mean norm of adjacent policy action differences'}


class TrainingEpisodes(BaseCallback):
    def __init__(self, sink, phase):
        super().__init__()
        self.sink, self.phase = sink, phase
        self.lengths, self.returns = None, None

    def _on_step(self):
        infos = self.locals['infos']
        if self.lengths is None:
            self.lengths, self.returns = np.zeros(len(infos), int), np.zeros(len(infos))
        self.lengths += 1
        self.returns += self.locals['rewards']
        for i, (done, info) in enumerate(zip(self.locals['dones'], infos)):
            if done:
                self.sink({'phase': self.phase, 'env_index': i, 'num_timesteps': self.num_timesteps,
                           'steps': int(self.lengths[i]), 'return': float(self.returns[i]),
                           'completion': info['completed'], 'strict_gate_completion': info['collision_free'],
                           'gates_passed': info['gates_passed'], 'crash': info['crashed'],
                           'track_err_m': info['track_err'], 'lap_times_s': info['lap_times']})
                self.lengths[i], self.returns[i] = 0, 0.
        return True


def evaluate(policy, env, directory, cell, n_eval):
    try:
        with EpisodeLog(directory/f'{cell}.jsonl', {'cell': cell, 'course': env.course.kind}) as sink:
            return plain(evaluate_racing(policy, env, n_eval=n_eval, episode_sink=sink))
    finally:
        env.close()


def stats(values, n_boot=10000):
    v = np.array([x for x in values if x is not None and np.isfinite(x)], float)
    if not len(v):
        return {'mean': None, 'std': None, 'n': 0, 'values': list(values), 'ci95': [None, None]}
    b = np.random.default_rng(0).choice(v, (n_boot, len(v))).mean(1)
    return {'mean': float(v.mean()), 'std': float(v.std()), 'n': len(v), 'values': v.tolist(),
            'ci95': np.percentile(b, [2.5, 97.5]).tolist()}


def aggregate(results, arms, cells):
    return {a: {c: {m: stats([r['ev'][c][m] for r in results if r['arm'] == a]) for m in METRICS}
                for c in cells} for a in arms}


def paired(results, treatment, control, cell, metric='clean_completion'):
    keyed = {(r['arm'], r['seed']): r['ev'][cell][metric] for r in results}
    seeds = sorted({r['seed'] for r in results})
    differences = [keyed[treatment, s] - keyed[control, s] for s in seeds]
    return {'metric': metric, 'treatment': treatment, 'control': control,
            'cell': cell, 'seeds': seeds, **stats(differences)}
