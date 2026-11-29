import contextlib,io,json,multiprocessing as mp,pathlib,sys,time
ROOT=pathlib.Path('/Users/ebrownhi/Desktop/Robot Learning/Final Project');sys.path.insert(0,str(ROOT/'real_sim'))
def job(level):
 import torch,numpy as np
 from exp30_final_matrix import _student
 torch.set_num_threads(1);t=time.time()
 with contextlib.redirect_stdout(io.StringIO()):
  actual=_student(level,0,30,str(ROOT/'results/real_sim/exp30_nominal_base_s0.zip'),f3_only=True)
 saved=json.load(open(ROOT/f'results/real_sim/exp30_job_student_f3_{level}_s0.json'))
 differences=[]
 for c,cells in saved['ev'].items():
  for cell,metrics in cells.items():
   for m,v in metrics.items():
    if not np.allclose(v,actual['ev'][c][cell][m],atol=1e-10,rtol=0,equal_nan=True):
     differences.append([c,cell,m,v,actual['ev'][c][cell][m]])
 out={'level':level,'seed':0,'n_eval':30,'wall_s':time.time()-t,'differences':differences,'actual':actual}
 (ROOT/f'results/report_audit/student_regeneration_{level}_s0.json').write_text(json.dumps(out,indent=2))
 print(level,'regenerated in',out['wall_s'],'seconds;',len(differences),'differing metrics',flush=True)
 return {k:v for k,v in out.items() if k!='actual'}
if __name__=='__main__':
 with mp.get_context('spawn').Pool(3) as pool:out=pool.map(job,['clean','mid','hard'])
 (ROOT/'results/report_audit/student_regeneration_summary.json').write_text(json.dumps(out,indent=2))
