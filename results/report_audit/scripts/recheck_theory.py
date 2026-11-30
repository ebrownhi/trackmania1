import contextlib, importlib, io, json, pathlib, sys, time
ROOT=pathlib.Path('/Users/ebrownhi/Desktop/Robot Learning/Final Project')
sys.path.insert(0,str(ROOT/'real_sim'))
import common
common.OUT=str(ROOT/'results/report_audit/theory_reruns')
pathlib.Path(common.OUT).mkdir(exist_ok=True)
results={}
for name in ['exp1_replay_divergence','exp2_delay_stability','exp3_dropout_zoh','exp6_knn_residual']:
 t=time.time()
 with contextlib.redirect_stdout(io.StringIO()):
  mod=importlib.import_module(name);mod.main()
 def compare(a,b,path=''):
  if isinstance(a,dict):
   return sum((compare(a[k],b[k],path+'/'+k) for k in a),[])
  if isinstance(a,list):
   return sum((compare(x,y,path+'/'+str(i)) for i,(x,y) in enumerate(zip(a,b))),[])
  if isinstance(a,(int,float)):
   import numpy as np
   return [] if np.allclose(a,b,rtol=0,atol=1e-10,equal_nan=True) else [(path,a,b)]
  return [] if a==b else [(path,a,b)]
 a=json.load(open(ROOT/'results/real_sim'/f'{name}.json'))
 b=json.load(open(pathlib.Path(common.OUT)/f'{name}.json'))
 diff=compare(a,b)
 results[name]={'wall_s':time.time()-t,'differences':diff}
 print(name,results[name],flush=True)
 (ROOT/'results/report_audit/theory_reruns_summary.json').write_text(json.dumps(results,indent=2))
