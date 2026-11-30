"""Add measured production findings and visible per-seed values to the report.

Only completed summaries are read; no missing score is interpolated or inferred.
"""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]


def finished(exp):
 root=ROOT/'results'/f'exp{exp}';run=root/json.loads((root/'latest.json').read_text())['run']
 return run,json.loads((run/'summary.json').read_text()) if (run/'summary.json').exists() else None


def main():
 r31,a=finished(31);r32,b=finished(32)
 lines=['## Measured post-audit results','']
 seeds=['# Post-audit per-seed results','',
        'Generated from completed production summaries by `results/provenance_validation/update_report_results.py`. Scores below are strict gate-clearance completion, with the trained seed values in order. These are not physical-contact measurements.','']
 if a is not None:
  n=a['agg']['nominal'];l=a['agg']['latency_dr']
  contrast=next(p for p in a['paired'] if p['treatment']=='latency_dr' and p['cell']=='ellipse3d|target_nominal')
  assert contrast['ci95'][0] <= 0 <= contrast['ci95'][1], 'Review the uncertainty wording for a changed protocol/result'
  assert l['ellipse3d|target_perturbed']['clean_completion']['mean'] < n['ellipse3d|target_perturbed']['clean_completion']['mean'], 'Review cross-condition wording for changed results'
  assert all(a['agg']['corrected_full_dr']['ellipse3d|'+t][m]['mean']==0 for t in ['target_nominal','target_perturbed'] for m in ['completion','clean_completion']), 'Review DR wording for a changed result'
  lines += [f"**Exp 31 ({len(a['seeds'])} training seeds, {a['evaluation_episodes']:,} evaluation episodes).** On the held-out nominal target, latency DR has strict-clearance completion {l['ellipse3d|target_nominal']['clean_completion']['mean']:.2f} versus nominal PPO {n['ellipse3d|target_nominal']['clean_completion']['mean']:.2f}. The paired mean difference is {contrast['mean']:+.2f}, 95% seed-bootstrap interval [{contrast['ci95'][0]:+.2f},{contrast['ci95'][1]:+.2f}], so these seeds do not resolve an advantage. Ordinary completion is {l['ellipse3d|target_nominal']['completion']['mean']:.2f} versus {n['ellipse3d|target_nominal']['completion']['mean']:.2f}. In the perturbed target, latency DR's strict-clearance mean is {l['ellipse3d|target_perturbed']['clean_completion']['mean']:.2f} versus nominal PPO {n['ellipse3d|target_perturbed']['clean_completion']['mean']:.2f}. Thus a consistent latency-DR benefit is not supported by this expanded comparison.",'',
    'Corrected full DR has zero ordinary and strict-clearance completion in both held-out targets at this requested budget. Fixing the gain cancellation did not rescue this configuration; this does not establish that dynamics DR is universally harmful or that longer training cannot help. The legacy full-DR arm also remains at zero strict clearance. All ten seeds, including unsuccessful ones, are retained.','']
  seeds += ['## Exp 31','',f'Artifact: `results/exp31/{r31.name}/summary.json`; seeds {a["seeds"]}.','',
           '| Arm | Course/domain | Mean | Per-seed values |','| --- | --- | --- | --- |']
  for arm,cells in a['agg'].items():
   for cell,m in cells.items():
    s=m['clean_completion'];seeds.append(f"| {arm} | {cell} | {s['mean']:.3f} | "+', '.join(f'{x:.3f}' for x in s['values'])+' |')
 if b is not None:
  x=b['exact']['nominal_frozen']
  adapted=b['exact']['perturbed_frozen']['ellipse3d|perturbed']['clean_completion']['mean']
  values={k:x['ellipse3d|'+k]['clean_completion']['mean'] for k in ['nominal','perturbed','unseen_delay4','unseen_low_thrust']}
  assert values['perturbed']==adapted, 'Review adaptation comparison wording for a changed result'
  lines += [f"**Exp 32 (five training seeds, frozen adaptations).** The nominal-target residual policy, evaluated unchanged, scores strict clearance {values['nominal']:.2f} in the nominal target, {values['perturbed']:.2f} in the perturbed target, {values['unseen_delay4']:.2f} with four-tick delay and {values['unseen_low_thrust']:.2f} at kf×0.85. Unlike Exp 30's separately adapted columns, these are directly measured frozen-policy transfers. The nominal-frozen and perturbed-adapted policies both average {adapted:.2f} in the perturbed target; separate adaptation does not improve that mean in these seeds, and equality of means is not an equivalence result.",'',
    'The student comparison separately reports uncorrected, nominal-frozen GP and known-condition-calibrated GP variants. Its estimator and calibration arrays are saved, reloaded for deployment and held fixed. Individual seed scores and full completion/clearance/crash tables are in the linked appendices; no condition-specific GP score is reported for an unseen condition.','']
  student_cells=[m for arms in b['students'].values() for cell,m in arms['nominal_frozen'].items() if cell.startswith('ellipse3d|')]
  uncorrected=[m for arms in b['students'].values() for cell,m in arms['uncorrected'].items() if cell.startswith('ellipse3d|')]
  completion=[m['completion']['mean'] for m in student_cells]
  strict=[m['clean_completion']['mean'] for m in student_cells]
  uncorrected_completion=[m['completion']['mean'] for m in uncorrected]
  lines += [f"Across the {len(student_cells)} held-out student sensor×condition cells, nominal-frozen GP completion ranges from {min(completion):.2f} to {max(completion):.2f}, versus {min(uncorrected_completion):.2f}–{max(uncorrected_completion):.2f} without the GP. Strict clearance remains only {min(strict):.2f}–{max(strict):.2f}. The analytic sensor-bias function is unchanged across conditions: this tests transfer under changed dynamics/timing within that sensor family, not robustness to a new real-world perception-error distribution.",'']
  seeds += ['','## Exp 32','',f'Artifact: `results/exp32/{r32.name}/summary.json`; seeds {b["seeds"]}.','',
           '| Family | Variant | Course/condition | Mean | Per-seed values |','| --- | --- | --- | --- | --- |']
  families={'exact':b['exact']}|{f'student_{l}':v for l,v in b['students'].items()}
  for family,arms in families.items():
   for arm,cells in arms.items():
    for cell,m in cells.items():
     s=m['clean_completion'];seeds.append(f"| {family} | {arm} | {cell} | {s['mean']:.3f} | "+', '.join(f'{x:.3f}' for x in s['values'])+' |')
 lines += ['These are measured outcomes for fixed protocols, not demonstrations that a particular mechanism uniquely explains a failure. See [the generated evidence appendix](REPORT_EVIDENCE.md) for all metrics and intervals, and [per-seed tables](POST_AUDIT_SEED_RESULTS.md) for the individual scores.','']
 start='<!-- BEGIN MEASURED POST-AUDIT RESULTS -->';end='<!-- END MEASURED POST-AUDIT RESULTS -->'
 p=ROOT/'docs/FINAL_REPORT_DRAFT.md';text=p.read_text()
 block=start+'\n'+'\n'.join(lines)+'\n'+end+'\n\n'
 if start in text:
  before,rest=text.split(start,1);_,after=rest.split(end,1);text=before+block+after.lstrip('\n')
 else:text=text.replace('## Audit, provenance and limitations',block+'## Audit, provenance and limitations')
 if a is not None:
  abstract=(f"The ten-seed follow-up qualifies the earlier latency-DR interpretation: nominal-target strict clearance is {l['ellipse3d|target_nominal']['clean_completion']['mean']:.2f} versus nominal PPO {n['ellipse3d|target_nominal']['clean_completion']['mean']:.2f}, with paired difference {contrast['mean']:+.2f} [{contrast['ci95'][0]:+.2f},{contrast['ci95'][1]:+.2f}]. In the perturbed target its mean is lower ({l['ellipse3d|target_perturbed']['clean_completion']['mean']:.2f} versus {n['ellipse3d|target_perturbed']['clean_completion']['mean']:.2f}). Corrected full DR has no ordinary or strict-clearance completions in either held-out target at this budget.")
  prefix='<!-- BEGIN UPDATED RESULT ABSTRACT -->';suffix='<!-- END UPDATED RESULT ABSTRACT -->'
  block=prefix+'\n'+abstract+'\n'+suffix+'\n\n'
  if prefix in text:
   before,rest=text.split(prefix,1);_,after=rest.split(suffix,1);text=before+block+after.lstrip('\n')
  else:text=text.replace('## Project and setup',block+'## Project and setup')
  rows=text.splitlines()
  for i,row in enumerate(rows):
   if row.startswith('| H2: latency DR improves transfer |'):
    rows[i]=(f"| H2: latency DR improves transfer | Exp 30 has a higher nominal-target mean, but Exp 31's ten-seed comparison is unresolved: strict clearance {l['ellipse3d|target_nominal']['clean_completion']['mean']:.2f} versus {n['ellipse3d|target_nominal']['clean_completion']['mean']:.2f}, with paired interval crossing zero; perturbed-target means reverse ({l['ellipse3d|target_perturbed']['clean_completion']['mean']:.2f} versus {n['ellipse3d|target_perturbed']['clean_completion']['mean']:.2f}). No consistent benefit is established |")
   if row.startswith('| H1: nominal PPO degrades sharply |'):
    rows[i]=row.replace('| Mixed.', '| Exp 30: mixed.')
  text='\n'.join(rows)+'\n'
 p.write_text(text)
 (ROOT/'docs/POST_AUDIT_SEED_RESULTS.md').write_text('\n'.join(seeds)+'\n')
 print('Report production findings updated:',{'exp31':a is not None,'exp32':b is not None})


if __name__=='__main__':main()
