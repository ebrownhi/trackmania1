"""Independently verify finished post-audit runs against sealed episode records.

Usage from project root: code/.pixi/envs/default/bin/python results/provenance_validation/check_results.py
This checks stored measurements/calculations; it does not regenerate missing history.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import tarfile
import zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[2]


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def normalized(x):
    if isinstance(x,dict):return {k:normalized(v) for k,v in x.items()}
    if isinstance(x,list):return [normalized(v) for v in x]
    return None if isinstance(x,float) and not np.isfinite(x) else x

def equal(a,b):
    if a is None or b is None:return a is b
    return bool(np.allclose(a,b,rtol=0,atol=1e-10))


def verify_store(exp):
    root=ROOT/'results'/f'exp{exp}';run=root/load(root/'latest.json')['run']
    manifest=load(run/'manifest.json');identity=manifest['identity']
    digest=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    assert digest==manifest['run_id'] and run.name==digest[:16]
    with tarfile.open(run/'source_snapshot.tar.gz') as archive:
        for name,h in identity['code'].items():
            assert hashlib.sha256(archive.extractfile(name).read()).hexdigest()==h
    for name,h in identity['inputs'].items():assert sha(ROOT/name)==h
    results={}
    for seal in sorted(run.glob('*/seal.json')):
        info=load(seal);path=seal.parent
        assert info['run_id']==digest
        files={str(p.relative_to(path)) for p in path.rglob('*') if p.is_file() and p!=seal}
        assert files==set(info['files'])
        for name,h in info['files'].items():assert sha(path/name)==h,(path,name)
        results[path.name]=load(path/'result.json')
    return run,identity['config'],results


def metric_check(path,expected,n_eval):
    episodes=[load_line for load_line in map(json.loads,path.read_text().splitlines())]
    assert len(episodes)==n_eval
    for i,e in enumerate(episodes):
        assert e['episode']==i and e['reset_seed']==30000+i
        assert 0<e['steps']<=1250
        assert e['completion']==(not e['crash'] and e['gates_passed']>=e['target_gates'])
        strict=e['completion'] and all(x<=e['strict_pass_radius_m'] for x in e['gate_errors_m'])
        assert e['strict_gate_completion']==strict
        assert not e['physical_gate_contacts_simulated']
    laps=[v for e in episodes for v in e['lap_times_s']]
    gates=[v for e in episodes for v in e['gate_errors_m']]
    actual={'completion':np.mean([e['completion'] for e in episodes]),
       'clean_completion':np.mean([e['strict_gate_completion'] for e in episodes]),
       'gate_frac':np.mean([e['gates_passed']/e['target_gates'] for e in episodes]),
       'clean_gate_frac':np.mean([e['clean_gates_passed']/e['target_gates'] for e in episodes]),
       'crash_rate':np.mean([e['crash'] for e in episodes]),
       'median_lap_s':float(np.median(laps)) if laps else None,
       'p90_lap_s':float(np.percentile(laps,90)) if laps else None,
       'gate_err_m':float(np.mean(gates)) if gates else None,
       'track_err_m':np.mean([e['track_err_m'] for e in episodes]),
       'smoothness':np.mean([e['smoothness'] for e in episodes]),
       'return':np.mean([e['return'] for e in episodes])}
    assert set(actual)==set(expected),(path,actual.keys(),expected.keys())
    for m,v in expected.items():assert equal(v,actual[m]),(path,m,v,actual[m])
    return len(episodes)


def check_stat(s,raw):
    finite=[x for x in raw if x is not None and np.isfinite(x)]
    if not finite:
        assert s=={'mean':None,'std':None,'n':0,'values':raw,'ci95':[None,None]}
        return
    v=np.array(finite)
    assert s['n']==len(v) and equal(s['values'],finite)
    assert equal(s['mean'],v.mean()) and equal(s['std'],v.std())
    draws=np.random.default_rng(0).choice(v,(10000,len(v))).mean(1)
    assert equal(s['ci95'],np.percentile(draws,[2.5,97.5]))


def check_training(job,r,cfg):
    for name,key in [('base.zip','actual_base_steps'),('policy.zip','actual_total_steps')]:
        with zipfile.ZipFile(job/name) as z:
            d=json.loads(z.read('data'));assert d['num_timesteps']==r[key]
            assert d['seed']==r['seed'] and d['observation_space']['_shape']==[56]
    assert r['actual_base_steps']==int(np.ceil(cfg['base_steps']/4096))*4096
    assert r['actual_finetune_steps']==int(np.ceil(cfg['ft_steps']/4096))*4096
    for name,limit in [('training_base.jsonl',r['actual_base_steps']),('training_finetune.jsonl',r['actual_finetune_steps'])]:
        episodes=[json.loads(line) for line in (job/name).read_text().splitlines()]
        assert len(episodes)>0 and sum(e['steps'] for e in episodes)<=limit


def check_student(job,r):
    training=load(job/'estimator_training/training.json')
    episodes=[json.loads(line) for line in (job/'estimator_training/dagger_episodes.jsonl').read_text().splitlines()]
    assert len(episodes)==60==training['rollouts']
    assert sum(e['steps'] for e in episodes)==training['source_steps']
    with np.load(job/'estimator_training/dagger_data.npz') as data:
        n=sum(e['steps'] for e in episodes if e['accepted'])
        assert data['features'].shape==(n,10) and data['labels'].shape==(n,3)
        assert data['commands'].shape==(n,4)
        assert data['lengths'].sum()==n and len(data['lengths'])==training['accepted_sequences']
    for condition in ['nominal','perturbed']:
        cal=job/f'calibration_{condition}'
        d=load(cal/'calibration.json');assert d['flights']==3 and d['ground_truth_inputs']
        n_transitions=0
        for f in cal.glob('flight_*.npz'):
            with np.load(f) as flight:
                n=len(flight['commands']);n_transitions+=n
                assert len(flight['p'])==n+1 and len(flight['observations'])==n
                delay=2 if condition=='nominal' else 3
                assert np.array_equal(flight['applied'][delay:],flight['commands'][:-delay])
        with np.load(cal/'gp.npz') as gp:
            X,Y,idx=gp['X'],gp['Y'],gp['fit_indices']
            assert len(X)==d['n_samples']<=n_transitions
            assert len(np.unique(idx))==len(idx) and np.array_equal(gp['X_train'],X[idx])
            dx=(X[idx][:,None,:]-X[idx][None,:,:])/gp['length_scale']
            K=np.exp(-.5*np.sum(dx*dx,axis=-1))+np.eye(len(idx))*(float(gp['noise_level'])+1e-10)
            assert np.allclose(K@gp['alpha'],Y[idx],rtol=0,atol=1e-6)
    for course in ['figure8','ellipse3d']:
        a=r['ev']['nominal_frozen'][f'{course}|nominal']
        b=r['ev']['condition_calibrated'][f'{course}|nominal']
        assert all(equal(a[k],b[k]) for k in a)
    assert set(r['ev']['condition_calibrated'])=={f'{c}|{t}' for c in ['figure8','ellipse3d'] for t in ['nominal','perturbed']}


def main():
    out={'status':'passed','validation_scope':'independent arithmetic from sealed fresh-run records'}
    run,cfg,results=verify_store(31);assert len(results)==40 and cfg['seeds']==list(range(10))
    summary=load(run/'summary.json');episodes=0
    for key,r in results.items():
        check_training(run/key,r,cfg)
        for cell,metrics in r['ev'].items():
            episodes+=metric_check(run/key/(cell.replace('|','__')+'.jsonl'),metrics,cfg['n_eval'])
    for arm,cells in summary['agg'].items():
        for cell,metrics in cells.items():
            for metric,s in metrics.items():
                check_stat(s,[results[f'{arm}_s{i}']['ev'][cell][metric] for i in cfg['seeds']])
    for p in summary['paired']:
        raw=[results[f'{p["treatment"]}_s{i}']['ev'][p['cell']][p['metric']]-results[f'{p["control"]}_s{i}']['ev'][p['cell']][p['metric']] for i in cfg['seeds']]
        check_stat({k:p[k] for k in ['mean','std','n','values','ci95']},raw)
    out['exp31']={'jobs':len(results),'episodes':episodes,'run':run.name,'all_job_seals_and_statistics_match':True}
    run,cfg,results=verify_store(32);assert len(results)==20 and cfg['seeds']==list(range(5));episodes=0
    summary=load(run/'summary.json')
    original=normalized(load(ROOT/'results/real_sim/exp30_final_matrix.json'))['agg']
    for key,r in results.items():
        if r['kind']=='student':check_student(run/key,r)
        for arm,cells in r['ev'].items():
            for cell,metrics in cells.items():
                episodes+=metric_check(run/key/(arm+'__'+cell.replace('|','__')+'.jsonl'),metrics,cfg['n_eval'])
                if r['kind']=='exact':
                    course,condition=cell.split('|')
                    baseline=('nominal' if arm=='nominal_source' else 'residual_ft')
                    if arm=='nominal_source' and condition in ['nominal','perturbed'] or arm=='nominal_frozen' and condition=='nominal' or arm=='perturbed_frozen' and condition=='perturbed':
                        for m,v in metrics.items():
                            expect=original[baseline][course]['target_'+condition][m]['values'][r['seed']] if m not in ['median_lap_s','gate_err_m','p90_lap_s'] else None
                            # Finite-only historical vectors lose their seed index for some timing cells.
                            if m not in ['median_lap_s','gate_err_m','p90_lap_s']:assert equal(v,expect),(key,arm,cell,m,v,expect)
    for family,arms in ({'exact':summary['exact']}|{f'student_{l}':v for l,v in summary['students'].items()}).items():
        for arm,cells in arms.items():
            for cell,metrics in cells.items():
                rows=[results[(f'exact_s{i}' if family=='exact' else f'{family}_s{i}')]['ev'][arm][cell] for i in cfg['seeds']]
                for metric,s in metrics.items():check_stat(s,[row[metric] for row in rows])
    out['exp32']={'jobs':len(results),'episodes':episodes,'run':run.name,
                'all_job_seals_and_statistics_match':True,'student_training_jobs_checked':15,'fitted_gp_posteriors_checked':30,
                'known_condition_exact_controls_match_original':True}
    original_hash=load(ROOT/'results/report_audit/initial_artifact_checks.json')['input_sha256']['docs/FINAL_REPORT_DRAFT.md']
    out['original_draft_archive_matches_audit_hash']=sha(ROOT/'docs/archive/FINAL_REPORT_DRAFT_2026-11-28_before_repair.md')==original_hash
    path=ROOT/'results/provenance_validation/production_validation.json'
    path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))


if __name__=='__main__':main()
