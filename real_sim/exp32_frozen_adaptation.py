"""Exp 32: freeze nominal-target adaptations before testing unseen target conditions.

Uses the archived Exp 30 residual policies (no new residual PPO training). Students
are regenerated with the Exp 30 GP-only recipe, serialized with both calibration
GPs, then evaluated without updates. Condition-calibrated comparisons exist only
for the two conditions with actual calibration, never for unseen conditions.
"""
from __future__ import annotations
import argparse
import contextlib
import io
import multiprocessing as mp
from pathlib import Path
import time

from common import OUT
from exp10_method_matrix import HIST, TRAIN_DELAYS, SB3PolicyCallable, dyn_sampler
from experiment_support import COURSES, METRIC_DEFINITIONS, evaluate, aggregate
from provenance import RunStore, sha256, atomic_json, load_gp
from racing_env import GateRacingEnv

CONDITIONS = {'nominal': (1., 2), 'perturbed': (1.2, 3),
              'unseen_delay4': (1., 4), 'unseen_low_thrust': (.85, 2)}
LEVELS = {'clean': (0, 0.), 'mid': (1, .1), 'hard': (2, .2)}
OUTPUT = Path(__file__).resolve().parents[1]/'results/exp32'


def exact_job(args):
    import torch
    from stable_baselines3 import PPO
    root, identity, seed = args
    torch.set_num_threads(1)
    store = RunStore(root, None, identity=identity)
    key, t0 = f'exact_s{seed}', time.time()
    cached = store.load(key)
    if cached is not None:
        return cached
    path, cfg, ev = store.job(key), identity['config'], {}
    with contextlib.redirect_stdout(io.StringIO()):
        models = {'nominal_source': PPO.load(f'{OUT}/exp30_nominal_s{seed}.zip', device='cpu'),
                  'nominal_frozen': PPO.load(f'{OUT}/exp30_residual_ft_target_nominal_s{seed}.zip', device='cpu'),
                  'perturbed_frozen': PPO.load(f'{OUT}/exp30_residual_ft_target_perturbed_s{seed}.zip', device='cpu')}
        for arm, model in models.items():
            ev[arm] = {f'{c}|{t}': evaluate(SB3PolicyCallable(model), GateRacingEnv(c, 'target', HIST,
                         delays=(delay,), kf_scale=kf, random_start_gate=False, max_ep_s=12.5, seed=800+seed),
                         path, f'{arm}__{c}__{t}', cfg['n_eval'])
                       for c in COURSES for t, (kf, delay) in CONDITIONS.items()}
    result = {'seed': seed, 'kind': 'exact', 'ev': ev, 'wall_s': time.time()-t0,
              'adaptation_rule': 'Load fixed checkpoints; no fitting or policy updates during evaluation'}
    store.finish(key, result)
    print(f'{key}: done in {time.time()-t0:.0f}s', flush=True)
    return result


def student_job(args):
    import torch
    from stable_baselines3 import PPO
    from asym_policy import PrivStackRacingEnv
    from kin_observer import KinGRU, distill_kin
    from student_plus import PlusStudent, calibrate_bias
    root, identity, level, seed = args
    torch.set_num_threads(1)
    store = RunStore(root, None, identity=identity)
    key, t0 = f'student_{level}_s{seed}', time.time()
    cached = store.load(key)
    if cached is not None:
        return cached
    path, cfg = store.job(key), identity['config']
    od, pd = LEVELS[level]
    with contextlib.redirect_stdout(io.StringIO()):
        teacher = PPO.load(f'{OUT}/exp30_nominal_base_s{seed}.zip', device='cpu')
        est = distill_kin(teacher, recurrent=True, obs_delay=od, p_drop=pd, seed=100+seed,
                         dyn_sampler=dyn_sampler, delays=TRAIN_DELAYS,
                         iters=1 if cfg['smoke'] else 6, eps=2 if cfg['smoke'] else 10,
                         steps=4 if cfg['smoke'] else 800, archive_dir=path/'estimator_training')
        torch.save(est.state_dict(), path/'estimator.pt')
        # Deploy from the serialized estimator and portable GPs, not in-memory training objects.
        deploy_est = KinGRU()
        deploy_est.load_state_dict(torch.load(path/'estimator.pt', weights_only=True))
        deploy_est.eval()
        def env(c, t, calibration=False):
            kf, delay = CONDITIONS[t]
            return PrivStackRacingEnv(c, 'target', HIST, delays=(delay,), kf_scale=kf,
                        obs_delay=od, p_drop=pd, pnp_bias_scale=1., random_start_gate=False,
                        max_ep_s=12.5, seed=850+seed if calibration else 800+seed)
        diagnostics = {}
        for condition in ['nominal', 'perturbed']:
            cal_env = env('figure8', condition, True)
            try:
                _, diagnostics[condition] = calibrate_bias(PlusStudent(deploy_est, teacher, od), cal_env,
                         n_flights=3, seed=seed, archive_dir=path/f'calibration_{condition}')
            finally:
                cal_env.close()
        hooks = {t: load_gp(path/f'calibration_{t}'/'gp.npz') for t in diagnostics}
        ev = {a: {} for a in ['uncorrected', 'nominal_frozen', 'condition_calibrated']}
        for c in COURSES:
            for condition in CONDITIONS:
                for arm in ev:
                    if arm == 'condition_calibrated' and condition not in hooks:
                        continue
                    hook = (None if arm == 'uncorrected' else hooks['nominal'] if arm == 'nominal_frozen'
                            else hooks[condition])
                    ev[arm][f'{c}|{condition}'] = evaluate(PlusStudent(deploy_est, teacher, od, gp_hook=hook),
                           env(c, condition), path, f'{arm}__{c}__{condition}', cfg['n_eval'])
    result = {'seed': seed, 'level': level, 'kind': 'student', 'ev': ev, 'calibration': diagnostics,
              'estimator_training': est.audit_training_stats, 'wall_s': time.time()-t0,
              'sensor_model': 'analytic bias, Gaussian pose/rate noise, fixed delay, ZOH dropout',
              'adaptation_rule': 'GP and estimator frozen across all evaluation conditions'}
    store.finish(key, result)
    print(f'{key}: done in {time.time()-t0:.0f}s', flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--n-eval', type=int, default=30)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    if args.smoke:
        args.seeds, args.n_eval = 1, 1
    config = {'experiment': 32, 'seeds': list(range(args.seeds)), 'n_eval': args.n_eval,
              'conditions': CONDITIONS, 'courses': COURSES, 'levels': LEVELS, 'smoke': args.smoke,
              'metric_definitions': METRIC_DEFINITIONS,
              'calibration': 'Three flights on figure8 per known condition; none on unseen conditions',
              'teacher': 'Exp30 nominal base; frozen 450560 source transitions',
              'checkpoint_rule': 'No policy training, selection or GP fitting during evaluation'}
    inputs = {}
    for s in config['seeds']:
        for name in [f'exp30_nominal_s{s}.zip', f'exp30_nominal_base_s{s}.zip',
                     f'exp30_residual_ft_target_nominal_s{s}.zip', f'exp30_residual_ft_target_perturbed_s{s}.zip']:
            inputs[f'results/real_sim/{name}'] = sha256(Path(OUT)/name)
    store = RunStore(OUTPUT, config, inputs)
    atomic_json(OUTPUT/('latest_smoke.json' if args.smoke else 'latest.json'),
                {'run': str(store.path.relative_to(OUTPUT)), 'run_id': store.run_id})
    print(f'Exp 32 run: {store.path}', flush=True)
    with mp.get_context('spawn').Pool(args.workers) as pool:
        exact = pool.map(exact_job, [(OUTPUT, store.identity, s) for s in config['seeds']], chunksize=1)
        students = pool.map(student_job, [(OUTPUT, store.identity, l, s) for s in config['seeds'] for l in LEVELS], chunksize=1)
    def summarize(rows):
        arms = list(rows[0]['ev'])
        # Condition-calibrated arms intentionally lack unseen-condition cells.
        return {a: aggregate([{'arm':a, 'ev':r['ev'][a]} for r in rows], [a], list(rows[0]['ev'][a]))[a]
                for a in arms}
    atomic_json(store.path/'summary.json', {'exact': summarize(exact),
                'students': {l: summarize([r for r in students if r['level'] == l]) for l in LEVELS},
                'run_id': store.run_id, 'seeds': config['seeds'],
                'jobs': len(exact)+len(students), 'paired_evaluation_initial_seeds': list(range(30000,30000+args.n_eval))})
    print('Exp 32 complete:', store.path, flush=True)


if __name__ == '__main__':
    main()
