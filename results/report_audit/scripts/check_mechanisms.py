import contextlib,io,json,pathlib,sys
import numpy as np
ROOT=pathlib.Path('/Users/ebrownhi/Desktop/Robot Learning/Final Project');sys.path.insert(0,str(ROOT/'real_sim'))
import common
from sims.drone_pair import L2FBackend
out={}
with contextlib.redirect_stdout(io.StringIO()):
 b=L2FBackend();rows=[]
 for scale in [0.82,1.0,1.22]:
  b.set_dynamics({'thrust_scale':scale}); f=np.array([0.04,0.05,0.06,0.07]);r=b.force_to_rpm(f);c=b.thrust_poly
  rows.append({'thrust_scale':scale,'requested_N':f.tolist(),'normalized_rpm_setpoint':r.tolist(),
               'equilibrium_delivered_N':(c[0]+c[1]*r+c[2]*r*r).tolist(),'f_max_N':b.f_max})
out['source_thrust_scale_cancellation']=rows
# Initial actuator mismatch counterexample to the written lag bound: a_t = 0 for all t,
# z_{t+1}=beta*z_t; target x_{t+1}=z_{t+1}; source x_{t+1}=a_t=0;
# same x0=0 and reward r(x)=-x. No Markov mismatch at actuator equilibrium, no sensor/delay error.
beta,gamma,z0=.5,.9,1.
out['return_bound_initial_lag_counterexample']={'beta':beta,'gamma':gamma,'z0':z0,
 'all_actions_and_action_increments':0,'four_term_claimed_rhs':0,
 'actual_absolute_discounted_return_gap':gamma*beta*z0/(1-gamma*beta)}
z=1.; observed_sum=0.
for t in range(1,201):
 z*=beta;observed_sum+=gamma**t*z
assert np.isclose(observed_sum,gamma*beta*z0/(1-gamma*beta))
out['return_bound_initial_lag_counterexample']['finite_200_step_gap']=observed_sum
(ROOT/'results/report_audit/mechanism_checks.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
