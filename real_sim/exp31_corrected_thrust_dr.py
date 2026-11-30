"""Exp 31: fresh, predeclared ten-seed test of uncompensated thrust-gain DR.

Four arms, requested 450k +100k source steps, 30 episodes on both courses in
three domains. No success-based stopping or seed selection. Legacy defaults
are preserved; only corrected_full_dr uses a nominal firmware thrust inverse.
"""
from __future__ import annotations
import argparse
import contextlib
import io
import multiprocessing as mp
from pathlib import Path
import time

from common import np
from exp10_method_matrix import HIST, TRAIN_DELAYS, SB3PolicyCallable
from exp19_dr_factor_ablation import PartialDynSampler
from exp30_final_matrix import _ppo_kw
from experiment_support import (COURSES, DOMAINS, METRIC_DEFINITIONS, TrainingEpisodes,
                                 aggregate, evaluate, paired)
from provenance import RunStore, EpisodeLog, atomic_json
from racing_env import GateRacingEnv

ARMS = ('nominal', 'latency_dr', 'legacy_full_dr', 'corrected_full_dr')
OUTPUT = Path(__file__).resolve().parents[1]/'results/exp31'


def job(args):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    root, identity, arm, seed = args
    torch.set_num_threads(1)
    store = RunStore(root, None, identity=identity)
    key = f'{arm}_s{seed}'
    cached = store.load(key)
    if cached is not None:
        print(f'{key}: verified cache', flush=True)
        return cached
    cfg, path = identity['config'], store.job(key)
    full, latency = 'full_dr' in arm, arm != 'nominal'
    mapping = 'nominal' if arm == 'corrected_full_dr' else 'recalibrated'
    sampler = PartialDynSampler(['mass', 'thrust', 'motor_lag']) if full else None
    delays = TRAIN_DELAYS if latency else (0,)
    def venv(lam, offset):
        return DummyVecEnv([lambda i=i: GateRacingEnv('figure8', 'source', HIST, lam_da=lam,
            delays=delays, dyn_sampler=sampler, max_ep_s=5.5, seed=offset+i,
            source_thrust_mapping=mapping) for i in range(8)])
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        base_env = venv(.02, 2000*seed)
        model = PPO('MlpPolicy', base_env, **_ppo_kw(seed))
        with EpisodeLog(path/'training_base.jsonl') as sink:
            model.learn(cfg['base_steps'], callback=TrainingEpisodes(sink, 'base'))
        base_actual = model.num_timesteps
        model.save(path/'base.zip')
        base_env.close()
        ft_env = venv(.20, 2100*seed)
        model = PPO.load(path/'base.zip', env=ft_env, device='cpu')
        with EpisodeLog(path/'training_finetune.jsonl') as sink:
            model.learn(cfg['ft_steps'], reset_num_timesteps=False, callback=TrainingEpisodes(sink, 'finetune'))
        model.save(path/'policy.zip')
        actual = model.num_timesteps
        ft_env.close()
        policy = SB3PolicyCallable(model)
        ev = {f'{c}|{d}': evaluate(policy, GateRacingEnv(c, dom, HIST, delays=(delay,), kf_scale=kf,
               random_start_gate=False, max_ep_s=12.5, seed=800+seed), path,
               f'{c}__{d}', cfg['n_eval']) for c in COURSES for d, (dom, delay, kf) in DOMAINS.items()}
    result = {'arm': arm, 'seed': seed, 'ev': ev, 'actual_base_steps': base_actual,
              'actual_total_steps': actual, 'actual_finetune_steps': actual-base_actual,
              'source_mapping': mapping, 'wall_s': time.time()-t0}
    store.finish(key, result)
    print(f'{key}: {time.time()-t0:.0f}s, held-out clean '+
          str({d: ev[f'ellipse3d|{d}']['clean_completion'] for d in DOMAINS}), flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--base-steps', type=int, default=450000)
    ap.add_argument('--ft-steps', type=int, default=100000)
    ap.add_argument('--n-eval', type=int, default=30)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    if args.smoke:
        args.seeds, args.base_steps, args.ft_steps, args.n_eval = 1, 2048, 1024, 1
    config = {'experiment': 31, 'arms': ARMS, 'seeds': list(range(args.seeds)),
              'base_steps': args.base_steps, 'ft_steps': args.ft_steps, 'n_eval': args.n_eval,
              'smoke': args.smoke, 'metric_definitions': METRIC_DEFINITIONS,
              'training_course': 'figure8', 'courses': COURSES, 'domains': DOMAINS,
              'history_length': HIST, 'delays': TRAIN_DELAYS, 'base_lambda': .02, 'finetune_lambda': .2,
              'ppo': _ppo_kw(0) | {'seed': 'job seed'},
              'primary_endpoint': 'ellipse3d|target_nominal clean_completion',
              'contrasts': ['latency_dr - nominal', 'corrected_full_dr - legacy_full_dr',
                            'corrected_full_dr - nominal'],
              'seed_rule': 'Consecutive integers fixed before looking at results; run every arm and seed'}
    store = RunStore(OUTPUT, config)
    atomic_json(OUTPUT/('latest_smoke.json' if args.smoke else 'latest.json'), {'run': str(store.path.relative_to(OUTPUT)),
                'run_id': store.run_id})
    print(f'Exp 31 run: {store.path}', flush=True)
    with mp.get_context('spawn').Pool(args.workers) as pool:
        results = pool.map(job, [(OUTPUT, store.identity, arm, s) for s in config['seeds'] for arm in ARMS], chunksize=1)
    cells = [f'{c}|{d}' for c in COURSES for d in DOMAINS]
    comparisons = [paired(results, a, b, c) for a, b in [('latency_dr','nominal'),
                    ('corrected_full_dr','legacy_full_dr'), ('corrected_full_dr','nominal')]
                    for c in cells]
    atomic_json(store.path/'summary.json', {'agg': aggregate(results, ARMS, cells), 'paired': comparisons,
                'jobs': len(results), 'evaluation_episodes': len(results)*len(cells)*args.n_eval,
                'seeds': config['seeds'], 'run_id': store.run_id,
                'missing_lap_policy': 'Exclude undefined seed lap medians and report the finite count',
                'timing_statistic': 'Mean across finite per-seed lap medians, not a pooled episode median'})
    print('Exp 31 complete:', store.path, flush=True)


if __name__ == '__main__':
    main()
