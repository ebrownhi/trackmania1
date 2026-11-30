"""Exercise optional residual-calibration archives against simulator-applied commands."""
import contextlib, io, json, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'real_sim'),str(ROOT/'code')]
from provenance import RunStore, sha256, load_gp, atomic_json
from stable_baselines3 import PPO
from exp10_method_matrix import calibrate_racing_target
from sims.drone_pair import CTBRConfig

if __name__=='__main__':
 import torch
 torch.set_num_threads(1)
 checkpoint=ROOT/'results/real_sim/exp30_nominal_base_s0.zip'
 store=RunStore(ROOT/'results/provenance_validation', {'calibration_seed':0,'delay':2,'kf':1.2,
              'checker_sha256':sha256(__file__)}, {'results/real_sim/exp30_nominal_base_s0.zip':sha256(checkpoint)})
 if store.load('residual_calibration') is None:
  path=store.job('residual_calibration')
  with contextlib.redirect_stdout(io.StringIO()):
   model=PPO.load(checkpoint,device='cpu')
   cal=calibrate_racing_target(model,kf_scale=1.2,target_delay=2,pnp_bias_scale=0.,seed=0,archive_dir=path)
  assert cal['d_hat']==2 and cal['tau_hat']==.03
  flights=[]
  for f in sorted(path.glob('*.npz')):
   if f.stem in ['gp','knn']:continue
   with np.load(f) as d:
    a,u=d['commands'],d['applied']
    assert len(d['p'])==len(a)+1 and len(a)==len(u)
    assert np.array_equal(u[2:],a[:-2])
    assert np.allclose(u[:2],CTBRConfig().encode(9.81,np.zeros(3)))
    flights.append({'file':f.name,'transitions':len(a)})
  predict=load_gp(path/'gp.npz')
  with np.load(path/'gp.npz') as d:
   x=d['X'][:20]
   assert np.allclose(np.array([predict(v) for v in x]),cal['gp'].predict(x),atol=1e-10)
  store.finish('residual_calibration',{'flights':flights,'executed_delay_verified':2,
      'gp_reload_matches':True,'d_hat':cal['d_hat'],'tau_hat':cal['tau_hat']})
 atomic_json(ROOT/'results/provenance_validation/latest.json',{'run':store.path.name})
 print('Calibration archive checks passed:',store.path)
