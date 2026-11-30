"""Read-only audit of original artifacts; new evidence goes only in results/report_audit.

Run with code/.pixi/envs/default/bin/python real_sim/audit_final_report.py [--reevaluate --workers 8].
Reevaluation loads saved Exp 30 checkpoints, never the experiment's result cache, and records
per-episode terminal outcomes alongside the original evaluator's metrics. It does not retrain.
"""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import io
import json
import multiprocessing as mp
from pathlib import Path
import platform
import re
import time
import zipfile

import common
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / 'results/real_sim'
AUDIT = ROOT / 'results/report_audit'
ARMS = ['nominal', 'latency_dr', 'full_dr', 'hn_thrust_lat', 'motor_sysid',
        'residual_ft', 'oracle', 'classical_expert']


def read(name):
    return json.loads((ORIGINAL / f'{name}.json').read_text())


def bootstrap(values):
    values = np.array(values, float)
    draws = np.random.default_rng(0).choice(values, (10000, len(values))).mean(axis=1)
    return [float(values.mean()), *np.percentile(draws, [2.5, 97.5]).tolist()]


def artifact_checks():
    final = read('exp30_final_matrix')
    failures = []
    count = 0
    for arm, courses in final['agg'].items():
        for course, cells in courses.items():
            for cell, metrics in cells.items():
                jobs = [read(f'exp30_job_{arm}_s{s}')['ev'][course][cell] for s in final['seeds']]
                for metric, summary in metrics.items():
                    raw = np.array([j[metric] for j in jobs])
                    vals = raw[np.isfinite(raw)]
                    expected = ({'mean': vals.mean(), 'std': vals.std(), 'n': len(vals), 'values': vals}
                                if len(vals) else {'mean': np.nan, 'std': np.nan, 'n': 0, 'values': raw})
                    for k, v in expected.items():
                        if not np.allclose(v, summary[k], rtol=0, atol=1e-12, equal_nan=True):
                            failures.append([arm, course, cell, metric, k])
                    count += 1
                for j in jobs:
                    for metric in ['completion', 'clean_completion', 'crash_rate']:
                        n = j[metric] * final['n_eval']
                        if abs(n - round(n)) > 1e-8:
                            failures.append(['noninteger episode count', arm, course, cell, metric, n])
    table = {}
    for arm, courses in final['agg'].items():
        table[arm] = {c: bootstrap(m['clean_completion']['values']) for c, m in courses['ellipse3d'].items()}
    labels = {'Residual fine-tuning *': 'residual_ft', 'Target oracle *': 'oracle',
              'Classical expert': 'classical_expert', 'Latency DR': 'latency_dr',
              'Motor-matched source': 'motor_sysid', 'Nominal PPO': 'nominal',
              'Student, clean sensor *': 'student_f3_clean', 'Student, mid sensor *': 'student_f3_mid',
              'Student, hard sensor *': 'student_f3_hard', 'Hover-normalized DR': 'hn_thrust_lat',
              'Full DR': 'full_dr'}
    table_cells_checked = 0
    report = (ROOT / 'docs/FINAL_REPORT_DRAFT.md').read_text()
    main_table_section = report.split('## Main results: Exp 30', 1)[1].split('## Findings by hypothesis', 1)[0]
    for line in main_table_section.splitlines():
        columns = [x.strip() for x in line.split('|')]
        if len(columns) == 5 and columns[1] in labels:
            for col, cell in zip(columns[2:4], ['target_nominal', 'target_perturbed']):
                actual = re.findall(r'\d+\.\d+', col)
                expected = [f'{x:.2f}' for x in table[labels[columns[1]]][cell]]
                table_cells_checked += 1
                if actual != expected:
                    failures.append(['report table', columns[1], cell, actual, expected])
    if table_cells_checked != 22:
        failures.append(['report table missing cells', table_cells_checked])
    checkpoint_metadata = {}
    for p in sorted(ORIGINAL.glob('exp30*.zip')):
        with zipfile.ZipFile(p) as z:
            d = json.loads(z.read('data'))
            checkpoint_metadata[p.name] = {k: d[k] for k in ['num_timesteps', 'n_envs', 'n_steps', 'seed']}
            checkpoint_metadata[p.name]['obs_dim'] = d['observation_space']['_shape']
            checkpoint_metadata[p.name]['sb3_version'] = z.read('_stable_baselines3_version').decode()
    s = read('exp26_partA_prediction_attribution')['summary']
    attribution = {}
    for key, v in s.items():
        gap = v['E_none'] - v['E_all']
        attribution[key] = {'motor_share_of_removable_gap': v['shapley']['motor'] / gap,
                            'motor_share_of_total_error': v['shapley']['motor'] / v['E_none'],
                            'sum_shapley_minus_gap': sum(v['shapley'].values()) - gap}
    # Paired, exploratory seed bootstrap: comparison uncertainty, not proof of equivalence.
    a = final['agg']['latency_dr']['ellipse3d']['target_nominal']['clean_completion']['values']
    b = final['agg']['nominal']['ellipse3d']['target_nominal']['clean_completion']['values']
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(ORIGINAL.glob('exp30_job*.json'))}
    for p in [ROOT/'docs/FINAL_REPORT_DRAFT.md', ORIGINAL/'exp30_final_matrix.json',
              ROOT/'real_sim/exp30_final_matrix.py', ROOT/'real_sim/racing_env.py',
              ROOT/'code/sims/drone_pair.py', ROOT/'real_sim/student_plus.py',
              ROOT/'real_sim/kin_observer.py', ROOT/'16831_Final_Project.pdf',
              *sorted(ORIGINAL.glob('exp30*.zip'))]:
        hashes[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return {'summary_checks': count, 'failures': failures, 'clean_completion_bootstrap': table,
            'report_table_cells_checked': table_cells_checked,
            'latency_minus_nominal_paired_bootstrap': bootstrap(np.array(a) - b),
            'checkpoint_metadata': checkpoint_metadata, 'attribution': attribution, 'input_sha256': hashes}


def reevaluate_job(args):
    arm, seed, n_eval = args
    import torch
    from stable_baselines3 import PPO
    from exp10_method_matrix import SB3PolicyCallable, HIST
    from exp19_dr_factor_ablation import TARGETS
    from racing_env import GateRacingEnv, GeometricGateController, evaluate_racing
    from hover_norm import HoverNormRacingEnv
    torch.set_num_threads(1)
    out = {'arm': arm, 'seed': seed, 'n_eval': n_eval, 'cells': {}}
    t0 = time.time()
    for cell, (domain, delay, kf) in TARGETS.items():
        policy_cell = 'target_perturbed' if cell == 'target_perturbed' else 'target_nominal'
        checkpoint = ORIGINAL / (f'exp30_{arm}_{policy_cell}_s{seed}.zip' if arm in ['residual_ft', 'oracle']
                                 else f'exp30_{arm}_s{seed}.zip')
        episodes = []
        with contextlib.redirect_stdout(io.StringIO()):
            policy = (GeometricGateController() if arm == 'classical_expert'
                      else SB3PolicyCallable(PPO.load(checkpoint, device='cpu')))
            Env = HoverNormRacingEnv if arm == 'hn_thrust_lat' else GateRacingEnv
            env = Env('ellipse3d', domain, HIST, delays=(delay,), kf_scale=kf,
                      random_start_gate=False, max_ep_s=12.5, seed=800 + seed)
            original_step = env.step
            def recording_step(action):
                result = original_step(action)
                if result[2] or result[3]:
                    info = result[4]
                    episodes.append({k: info[k] for k in ['completed', 'collision_free', 'crashed',
                                     'gates_passed', 'clean_gates_passed', 'lap_times', 'gate_errors']}
                                    | {'steps': env.k, 'frame_grazes': env.frame_grazes,
                                       'reset_seed': 30000 + len(episodes)})
                return result
            env.step = recording_step
            actual = evaluate_racing(policy, env, n_eval=n_eval)
        expected = read(f'exp30_job_{arm}_s{seed}')['ev']['ellipse3d'][cell]
        diffs = {k: {'saved': v, 'rerun': actual[k]} for k, v in expected.items()
                 if not np.allclose(v, actual[k], rtol=0, atol=1e-10, equal_nan=True)} if n_eval == 30 else {}
        out['cells'][cell] = {'actual': actual, 'differences': diffs, 'episodes': episodes,
                             'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                             if checkpoint.exists() else None}
        if hasattr(env.drone.backend, 'env') and hasattr(env.drone.backend.env, 'close'):
            env.drone.backend.env.close()
    out['wall_s'] = time.time() - t0
    (AUDIT / f'reevaluation_{arm}_s{seed}.json').write_text(json.dumps(out, indent=2))
    print(f'{arm} s{seed}: {sum(bool(v["differences"]) for v in out["cells"].values())} differing cells, {out["wall_s"]:.1f}s', flush=True)
    return {k: v for k, v in out.items() if k != 'cells'} | {
        'differences': {c: v['differences'] for c, v in out['cells'].items() if v['differences']}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reevaluate', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--n-eval', type=int, default=30)
    parser.add_argument('--arms', default=','.join(ARMS))
    args = parser.parse_args()
    AUDIT.mkdir(exist_ok=True)
    checks = artifact_checks()
    checks['platform'] = platform.platform()
    (AUDIT/'artifact_checks.json').write_text(json.dumps(checks, indent=2))
    print(f'Checked {checks["summary_checks"]} summaries; {len(checks["failures"])} failures', flush=True)
    if args.reevaluate:
        jobs = [(a, s, args.n_eval) for a in args.arms.split(',') for s in range(args.seeds)]
        with mp.get_context('spawn').Pool(args.workers) as pool:
            results = pool.map(reevaluate_job, jobs, chunksize=1)
        (AUDIT/'reevaluation_summary.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
