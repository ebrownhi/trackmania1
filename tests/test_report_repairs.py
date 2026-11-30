"""Scientific regression tests for uncompensated gain, provenance and the repaired lemma."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'code'), str(ROOT/'real_sim')]
from sims.drone_pair import L2FBackend, DroneState, make_source
from provenance import RunStore, IntegrityError, load_gp, save_gp
from theory_checks import actuator_errors, discounted_lag_bound


def test_source_thrust_gain_is_not_compensated_in_nominal_mapping():
    f = np.array([.04,.05,.06,.07])
    for mapping in ['nominal','recalibrated']:
        b = L2FBackend(thrust_mapping=mapping)
        for scale in [.82,1.,1.22]:
            b.set_dynamics({'thrust_scale': scale})
            r = b.force_to_rpm(f)
            c0,c1,c2 = b.thrust_poly
            delivered = c0+c1*r+c2*r*r
            assert np.allclose(delivered, f*(scale if mapping=='nominal' else 1.), atol=1e-12)


def test_nominal_mapping_preserves_unrandomized_dynamics():
    a = make_source(thrust_mapping='nominal')
    b = make_source()
    a.reset(DroneState.hover());b.reset(DroneState.hover())
    rng = np.random.default_rng(42)
    for _ in range(30):
        u = a.hover_action + rng.normal(0,.05,4)
        a.step(u);b.step(u)
        assert np.array_equal(a.true_state().p,b.true_state().p)


def test_cache_checks_configuration_and_artifact_contents(tmp_path):
    identity = {'schema':1,'config':{'n_eval':30},'inputs':{'checkpoint':'abc'}}
    s = RunStore(tmp_path,None,identity=identity)
    p=s.job('seed0');(p/'weights.bin').write_bytes(b'original')
    s.finish('seed0',{'score':1.})
    assert s.load('seed0')['score']==1.
    other=RunStore(tmp_path,None,identity=identity|{'config':{'n_eval':10}})
    assert other.path != s.path and other.load('seed0') is None
    (p/'weights.bin').write_bytes(b'changed')
    with pytest.raises(IntegrityError,match='changed'):
        s.load('seed0')


def test_cache_rejects_missing_or_untracked_artifacts(tmp_path):
    s=RunStore(tmp_path,None,identity={'test':'artifacts'})
    p=s.job('a');(p/'data.bin').write_bytes(b'1');s.finish('a',{'x':1})
    (p/'extra').write_text('not sealed')
    with pytest.raises(IntegrityError,match='set changed'):s.load('a')
    (p/'extra').unlink();(p/'data.bin').unlink()
    with pytest.raises(IntegrityError,match='set changed'):s.load('a')


def test_saved_gp_reproduces_sklearn_posterior(tmp_path):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel
    rng=np.random.default_rng(4);X=rng.normal(size=(30,3));Y=np.sin(X)
    gp=GaussianProcessRegressor(RBF(.6)+WhiteKernel(.001),normalize_y=False).fit(X,Y)
    path=tmp_path/'gp.npz';save_gp(path,gp,X,Y,np.arange(len(X)))
    predict=load_gp(path)
    test=rng.normal(size=(10,3))
    assert np.allclose(np.array([predict(x) for x in test]),gp.predict(test),atol=1e-10)


def test_initial_actuator_error_requires_nonzero_term():
    q=np.zeros((1000,1)); beta,gamma=.5,.9
    lhs=(1-gamma)*np.sum(gamma**np.arange(len(q))*actuator_errors(q,[1.],beta))
    bound=discounted_lag_bound(q,[1.],beta,gamma)
    assert bound>0 and np.isclose(lhs,bound)


def test_discounted_lag_bound_with_changing_equilibrium():
    rng=np.random.default_rng(7)
    for beta in [0.,.5,.95]:
        for gamma in [.2,.9,.99]:
            for _ in range(10):
                q=rng.normal(size=(100,4));z0=rng.normal(size=4)
                lhs=(1-gamma)*np.sum(gamma**np.arange(len(q))*actuator_errors(q,z0,beta))
                assert lhs<=discounted_lag_bound(q,z0,beta,gamma)+1e-12


def test_code_and_input_changes_fail_before_sealing(tmp_path, monkeypatch):
    import provenance
    code={'real_sim/provenance.py':provenance.sha256(ROOT/'real_sim/provenance.py')}
    checkpoint=tmp_path/'input.bin';checkpoint.write_bytes(b'checkpoint')
    monkeypatch.setattr(provenance,'implementation',lambda:code.copy())
    identity={'schema':1,'code':code,'inputs':{str(checkpoint):provenance.sha256(checkpoint)}}
    store=RunStore(tmp_path/'runs',None,identity=identity)
    assert (store.path/'source_snapshot.tar.gz').exists()
    monkeypatch.setattr(provenance,'implementation',lambda:code|{'new_module.py':'changed'})
    with pytest.raises(IntegrityError,match='Implementation changed'):
        store.finish('seed0',{'score':1.})
    monkeypatch.setattr(provenance,'implementation',lambda:code.copy())
    checkpoint.write_bytes(b'different checkpoint')
    with pytest.raises(IntegrityError,match='Input checkpoint changed'):
        store.finish('seed0',{'score':1.})


def test_recorded_episodes_match_metrics_and_keep_undefined_laps(tmp_path):
    from experiment_support import evaluate, stats
    from racing_env import GateRacingEnv, GeometricGateController
    env=GateRacingEnv('figure8','source',8,max_ep_s=.05,random_start_gate=False)
    m=evaluate(GeometricGateController(),env,tmp_path,'short',2)
    episodes=[json.loads(x) for x in (tmp_path/'short.jsonl').read_text().splitlines()]
    assert len(episodes)==2 and all(e['steps']==5 and e['truncated'] for e in episodes)
    assert m['completion']==np.mean([e['completion'] for e in episodes])
    assert m['clean_completion']==np.mean([e['strict_gate_completion'] for e in episodes])
    assert m['median_lap_s'] is None
    assert stats([m['median_lap_s']])['n']==0
    assert all(e['physical_gate_contacts_simulated'] is False for e in episodes)


def test_real_l2f_vertical_response_changes_with_uncompensated_gain():
    from sims.drone_pair import GRAVITY
    for mapping in ['recalibrated','nominal']:
        for scale in [.82,1.,1.22]:
            drone=make_source(overrides={'thrust_scale':scale},thrust_mapping=mapping)
            drone.reset(DroneState.hover(p=(0.,0.,10.)))
            for _ in range(50):drone.step(drone.hover_action)
            expected=(scale-1)*GRAVITY*.5 if mapping=='nominal' else 0.
            assert abs(drone.true_state().v[2]-expected)<1e-4
