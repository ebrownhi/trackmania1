import json,pathlib,numpy as np,sys
P=pathlib.Path('results/real_sim'); out={}
load=lambda n:json.load(open(P/(n+'.json')))
# Explicit count, metric and scope behind the two headline win counts.
wins=ties=losses=0
for level in ['clean','mid','hard']:
 d=load('exp22_privileged_critic_trackfree_scratch_'+level)['agg']
 for c in d['asym_critic']:
  for t in d['asym_critic'][c]:
   a=np.array(d['asym_critic'][c][t]['gate_frac']['values']);b=np.array(d['sym_critic'][c][t]['gate_frac']['values'])
   wins+=int((a>b).sum());ties+=int((a==b).sum());losses+=int((a<b).sum())
out['privileged_critic_gate_fraction_pairs']={'wins':wins,'ties':ties,'losses':losses}
d=load('exp28_student_rl_finetune'); out['exp28_levels']=list(d['agg']['student']);diffs=[]
for key,arms in d['per_seed'].items():
 for c in ['figure8','ellipse3d']:
  for t in ['target_nominal','target_perturbed']:
   a=arms['student'][c][t]['clean_completion'];b=arms['student_ft'][c][t]['clean_completion']
   diffs.append(b-a)
out['student_ft_clean_pairs']={'worse':sum(v<0 for v in diffs),'same':sum(v==0 for v in diffs),'better':sum(v>0 for v in diffs),'n':len(diffs)}
d=load('exp21_h3_observer_retest')['agg'];dif=[]
for l in ['clean','mid','hard']:
 for c in ['figure8','ellipse3d']:
  for t in ['target_nominal','target_perturbed']:
   dif.append(d['kin_gru_rand'][l][c][t]['gate_frac']['mean']-d['kin_ff'][l][c][t]['gate_frac']['mean'])
out['gru_minus_ff_gate_fraction_12cells']={'min':min(dif),'max':max(dif),'all_positive':all(v>0 for v in dif)}
d=load('exp24_dr_budget_sweep')['agg'];out['budget_clean']={a:{b:{t:d[a][b]['ellipse3d'][t]['clean_completion']['mean'] for t in ['target_nominal','target_perturbed']} for b in d[a]} for a in d}
out['lap_time_2p2m']={a:d[a]['2200000']['ellipse3d']['target_nominal']['median_lap_s']['mean'] for a in ['none','full']}
d=load('exp30_final_matrix')['agg'];out['student_gp_target_completion_values']={a:{t:d[a]['ellipse3d'][t]['completion']['mean'] for t in ['target_nominal','target_perturbed']} for a in ['student_f3_clean','student_f3_mid','student_f3_hard']}
# Check all stored mean/std arrays for consistency, without confusing std with SEM.
fail=[];count=0
for p in P.glob('exp*.json'):
 def visit(d,path=''):
  global count
  if isinstance(d,dict):
   if set(['mean','std','values','n']).issubset(d):
    v=np.array(d['values'],float);count+=1
    if len(v) and np.isfinite(v).all():
     if not np.allclose(d['mean'],v.mean(),atol=1e-10,rtol=0):fail.append([p.name,path,'mean'])
     if not np.allclose(d['std'],v.std(),atol=1e-10,rtol=0):fail.append([p.name,path,'std',d['std'],float(v.std())])
   for k,v in d.items():visit(v,path+'/'+k)
  elif isinstance(d,list):
   for i,v in enumerate(d):visit(v,path+'/'+str(i))
 visit(json.load(open(p)))
out['all_json_summary_checks']={'count':count,'inconsistencies':fail}
pathlib.Path('results/report_audit/secondary_claim_checks.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
