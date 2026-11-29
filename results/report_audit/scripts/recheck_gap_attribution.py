import contextlib,io,json,pathlib,sys,time
ROOT=pathlib.Path('/Users/ebrownhi/Desktop/Robot Learning/Final Project');sys.path.insert(0,str(ROOT/'real_sim'))
import common
common.OUT=str(ROOT/'results/report_audit/gap_attribution_rerun');pathlib.Path(common.OUT).mkdir(exist_ok=True)
for seed in range(3):
 link=pathlib.Path(common.OUT)/f'exp10_base_nom_s{seed}.zip'
 if not link.exists():link.symlink_to(ROOT/f'results/real_sim/exp10_base_nom_s{seed}.zip')
if __name__=='__main__':
 import exp26_gap_attribution as m
 t=time.time();m.part_a(4)
 a=json.load(open(ROOT/'results/real_sim/exp26_partA_prediction_attribution.json'))['summary']
 b=json.load(open(pathlib.Path(common.OUT)/'exp26_partA_prediction_attribution.json'))['summary']
 import numpy as np
 diff=[]
 def compare(x,y,p=''):
  if isinstance(x,dict):
   for k in x:compare(x[k],y[k],p+'/'+k)
  elif isinstance(x,list):
   if not np.allclose(x,y,rtol=0,atol=1e-10,equal_nan=True):diff.append([p,x,y])
  elif not np.allclose(x,y,rtol=0,atol=1e-10,equal_nan=True):diff.append([p,x,y])
 compare(a,b)
 (ROOT/'results/report_audit/gap_attribution_rerun_summary.json').write_text(json.dumps({'wall_s':time.time()-t,'differences':diff},indent=2))
 print('Shapley rerun:',len(diff),'differences',flush=True)
