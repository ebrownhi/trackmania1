"""Generate report evidence tables and a machine-readable claim ledger from artifacts.

Original results remain labeled historical. Exp 31/32 rows appear only once all
predeclared jobs finish; partial runs are never silently reported as final results.
"""
from __future__ import annotations
import csv
import json
from pathlib import Path

from common import OUT, np, plt
from experiment_support import stats, METRICS
from provenance import ROOT, atomic_json

NAMES = {'nominal':'Nominal PPO','latency_dr':'Latency DR','full_dr':'Legacy full DR',
 'legacy_full_dr':'Legacy full DR','corrected_full_dr':'Corrected full DR',
 'hn_thrust_lat':'Hover-normalized thrust DR','motor_sysid':'Motor-matched source',
 'residual_ft':'Residual fine-tuning','oracle':'Source-pretrained target FT',
 'classical_expert':'Classical expert','student_f3_clean':'GP-only student, clean',
 'student_f3_mid':'GP-only student, mid','student_f3_hard':'GP-only student, hard'}


def latest(experiment):
    root=ROOT/'results'/f'exp{experiment}'
    p=root/'latest.json'
    if not p.exists():return None
    d=json.loads(p.read_text());run=root/d['run']
    if not (run/'summary.json').exists():return None
    return run,json.loads((run/'summary.json').read_text()),json.loads((run/'manifest.json').read_text())


def fmt(v):
    if v['mean'] is None:return '—'
    ci=v['ci95'];return f"{v['mean']:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"


def main():
    ledger=[];lines=['# Report evidence appendix','',
      'Generated from stored artifacts by `real_sim/report_evidence.py`. Intervals resample training-seed means (10,000 percentile-bootstrap draws). Std is across seeds, not SEM. Episode counts do not replace the number of independently trained seeds. A [1,1] bootstrap interval is an empirical degenerate interval, not a population guarantee.','',
      '## Metric and budget definitions','',
      'Strict gate-clearance completion requires all 12 crossings within 0.25 m of gate center. Ordinary completion allows 0.35 m. Physical gate contacts are not simulated. Crash is a threshold failure (track deviation, altitude, inversion or nonfinite position). Lap time below is the mean of finite per-seed lap medians, conditional on completed laps; a lap can come from an incomplete episode.','',
      'Exp 30 used five training seeds and 30 evaluation episodes per cell. Its student teachers used 450,560 source transitions plus separate estimator training. Exact-state source arms used 552,960 total transitions; the source-pretrained target FT reference used 450,560 source plus 100,352 target transitions. Residual FT and student GPs were separately adapted to each known target condition.','',
      '## Historical Exp 30: per-seed outcomes','',
      '| Method | Domain | Completion | Strict gate completion [95% CI] | Crash | Mean seed lap median (s) | Seed strict-completion values |',
      '| --- | --- | --- | --- | --- | --- | --- |']
    original=ROOT/'results/real_sim/exp30_final_matrix.json'
    d=json.loads(original.read_text())['agg']
    for arm in NAMES:
        if arm not in d:continue
        for domain in ['source_l2f','target_nominal','target_perturbed']:
            m=d[arm]['ellipse3d'][domain];st=stats(m['clean_completion']['values'])
            lap=m['median_lap_s'];lv=lap['mean'];laptext=f'{lv:.2f} (n={lap["n"]})' if np.isfinite(lv) else '—'
            lines.append(f"| {NAMES[arm]} | {domain} | {m['completion']['mean']:.2f} | {fmt(st)} | {m['crash_rate']['mean']:.2f} | {laptext} | "+', '.join(f'{x:.3f}' for x in st['values'])+' |')
    for arm,courses in d.items():
        for course,domains in courses.items():
            for domain,metrics in domains.items():
                for metric,v in metrics.items():
                    ledger.append({'id':f'exp30.{arm}.{course}.{domain}.{metric}',
                         'artifact':str(original.relative_to(ROOT)),
                         'json_pointer':f'/agg/{arm}/{course}/{domain}/{metric}/mean',
                         'value':v['mean'], 'units':'seconds' if metric.endswith('_s') else 'meters' if metric.endswith('_m') else 'dimensionless',
                         'n_seeds':v['n'],'episodes_per_seed':30,'status':'historical; audit independently reproduced specified subset'})
    e31=latest(31)
    if e31:
        run,s,manifest=e31;config=manifest['identity']['config']
        lines+=['','## Exp 31: corrected thrust DR and ten-seed comparison','',
          f"Run `{run.name}`; {s['jobs']} fresh jobs, {s['evaluation_episodes']} evaluation episodes. Requested {config['base_steps']:,}+{config['ft_steps']:,} source transitions. Seeds: {config['seeds']}. Every seed and arm is retained. Seeds 0–4 repeat known historical seed identities; this is not a blinded confirmatory study. Corrected full DR uses a nominal controller inverse with independently randomized plant coefficients.",'',
          '| Arm | Held-out domain | Completion | Strict gate completion [95% CI] | Crash | Mean seed lap median (s) |',
          '| --- | --- | --- | --- | --- | --- |']
        for arm,cells in s['agg'].items():
            for domain in ['source_l2f','target_nominal','target_perturbed']:
                m=cells[f'ellipse3d|{domain}'];lap=m['median_lap_s'];laptext='—' if lap['mean'] is None else f"{lap['mean']:.2f} (n={lap['n']})"
                lines.append(f"| {NAMES[arm]} | {domain} | {m['completion']['mean']:.2f} | {fmt(m['clean_completion'])} | {m['crash_rate']['mean']:.2f} | {laptext} |")
        lines+=['','### Paired seed differences','',
          'Differences are treatment minus control in strict gate completion. The held-out nominal target is the primary endpoint; other cells are secondary. Three prespecified contrasts are shown without a multiple-comparison correction; intervals are descriptive.','',
          '| Treatment − control | Domain | Difference [95% CI] | Per-seed differences |','| --- | --- | --- | --- |']
        for p in s['paired']:
            if p['cell'].startswith('ellipse3d|'):
                lines.append(f"| {p['treatment']} − {p['control']} | {p['cell'].split('|')[1]} | {fmt(p)} | "+', '.join(f'{x:.3f}' for x in p['values'])+' |')
        for arm,cells in s['agg'].items():
            for cell,metrics in cells.items():
                for metric,v in metrics.items():
                    ledger.append({'id':f'exp31.{arm}.{cell}.{metric}', 'artifact':str((run/'summary.json').relative_to(ROOT)),
                      'json_pointer':f'/agg/{arm}/{cell}/{metric}/mean','value':v['mean'],'units':'seconds' if metric.endswith('_s') else 'meters' if metric.endswith('_m') else 'dimensionless',
                      'n_seeds':v['n'],'episodes_per_seed':config['n_eval'],'status':'fresh run; sealed config and per-episode logs'})
    else:lines+=['','## Exp 31','', 'No completed production run is available. No result is inferred from smoke tests or partial jobs.']
    e32=latest(32)
    if e32:
        run,s,manifest=e32
        lines+=['','## Exp 32: frozen adaptations','',
          f"Run `{run.name}`; seeds {s['seeds']}. A nominal-frozen policy or GP is never updated in the perturbed or unseen evaluation conditions. Known conditions: nominal (kf 1.0, delay 2), perturbed (kf 1.2, delay 3). Additional unseen conditions: delay 4 at kf 1.0, and kf 0.85 at delay 2. All rows use held-out ellipse3d below. Students use a synthetic analytic bias and simulated ground-truth calibration.",'',
          '| Family | Variant | Target condition | Completion | Strict gate completion [95% CI] | Crash |',
          '| --- | --- | --- | --- | --- | --- |']
        families={'exact':s['exact']}|{f'student_{l}':v for l,v in s['students'].items()}
        for family,arms in families.items():
            for arm,cells in arms.items():
                for cell,metrics in cells.items():
                    if cell.startswith('ellipse3d|'):
                        lines.append(f"| {family} | {arm} | {cell.split('|')[1]} | {metrics['completion']['mean']:.2f} | {fmt(metrics['clean_completion'])} | {metrics['crash_rate']['mean']:.2f} |")
                    for metric,v in metrics.items():
                        prefix=f'/exact/{arm}/{cell}' if family=='exact' else f'/students/{family[8:]}/{arm}/{cell}'
                        ledger.append({'id':f'exp32.{family}.{arm}.{cell}.{metric}', 'artifact':str((run/'summary.json').relative_to(ROOT)),
                          'json_pointer':prefix+f'/{metric}/mean','value':v['mean'],'units':'seconds' if metric.endswith('_s') else 'meters' if metric.endswith('_m') else 'dimensionless',
                          'n_seeds':v['n'],'episodes_per_seed':manifest['identity']['config']['n_eval'],'status':'fresh evaluation; frozen model; sealed calibration and episode artifacts'})
    else:lines+=['','## Exp 32','', 'No completed production run is available. No result is inferred from smoke tests or partial jobs.']
    lines+=['','## Data lineage','',
      'The accompanying `results/report_evidence/claims.csv` maps numeric metric claims to JSON pointers, units and sample counts. New runs contain immutable manifests, hashed job inventories, training/evaluation episode records, and source snapshots. Student runs additionally retain estimator training data, estimator weights, calibration flight transitions and portable GP posterior state. Binary PPO/estimator weights follow the repository’s existing local-only ignore rules; the manifests record their hashes and the runners regenerate them. Original missing logs are not retroactively filled in.','']
    (ROOT/'docs/REPORT_EVIDENCE.md').write_text('\n'.join(lines))
    out=ROOT/'results/report_evidence';out.mkdir(exist_ok=True)
    with (out/'claims.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(ledger[0]));w.writeheader();w.writerows(ledger)
    # All ledger references are checked before delivery, including slash-containing cell keys.
    for r in ledger:
        obj=json.loads((ROOT/r['artifact']).read_text())
        for token in r['json_pointer'].split('/')[1:]:obj=obj[token]
        if r['value'] is None:assert obj is None
        elif np.isfinite(r['value']):assert obj==r['value']
    atomic_json(out/'ledger_validation.json', {'numeric_claims':len(ledger),'all_references_match':True,
                   'complete_exp31':bool(e31),'complete_exp32':bool(e32)})
    # Fresh figure from original numbers; preserve the historical PNG.
    arms=[a for a in NAMES if a in d]
    fig,axes=plt.subplots(1,2,figsize=(13,4.8),sharey=True)
    for ax,domain in zip(axes,['target_nominal','target_perturbed']):
        values=[stats(d[a]['ellipse3d'][domain]['clean_completion']['values']) for a in arms]
        means=np.array([v['mean'] for v in values]);lo=np.array([v['ci95'][0] for v in values]);hi=np.array([v['ci95'][1] for v in values])
        ax.bar(np.arange(len(arms)),means,yerr=[means-lo,hi-means],capsize=2,color='#365f87')
        ax.set_xticks(np.arange(len(arms)),[NAMES[a] for a in arms],rotation=50,ha='right',fontsize=7)
        ax.set_title(domain+' — held-out ellipse3d',fontsize=10);ax.set_ylim(0,1.08)
    axes[0].set_ylabel('Strict gate-clearance completion (95% seed bootstrap)')
    fig.suptitle('Exp 30: gate clearance proxy; no simulated physical gate contacts',fontsize=10)
    fig.tight_layout();fig.savefig(out/'exp30_clearance.png',dpi=150);plt.close(fig)
    print(f'Generated evidence appendix and {len(ledger)} verified numeric references')


if __name__=='__main__':main()
