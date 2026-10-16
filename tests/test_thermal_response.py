"""Physical/numerical and learning contracts, without success thresholds."""
from copy import deepcopy
from unittest.mock import patch
import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp
from experiments.thermal_response import *


@pytest.mark.parametrize('cb',[2.,20.])
@pytest.mark.parametrize('h',[1.,1.2])
def test_exact_ZOH_matches_ODE_heat_balance_and_equilibrium(cb,h):
    a,b,ad,bd=matrices(cb,h);state=np.array([20.,25.]);control=np.array([1.,13.])
    solution=solve_ivp(lambda t,x:a@x+b@control,[0,1],state,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(ad@state+bd@control,solution.y[:,-1],atol=2e-10)
    derivative=a@state+b@control
    np.testing.assert_allclose(10*derivative[0]+cb*derivative[1],12-h*(state[0]-13),atol=1e-12)
    equilibrium=-np.linalg.solve(a,b@control)
    np.testing.assert_allclose(equilibrium,[13+12/h,19+12/h],atol=1e-12)
    assert np.all(np.linalg.eigvals(a).real<0) and max(abs(np.linalg.eigvals(ad)))<1


def test_no_queue_full_state_causal_clock_and_TimeLimit_bootstrap_observation():
    off=environment('long',role='fixture');on=environment('long',role='fixture')
    x,_=off.reset(seed=11);y,_=on.reset(seed=11);np.testing.assert_array_equal(x,y)
    a,*_=off.step(0);b,*_=on.step(1)
    assert b[0]>a[0] and b[1]>a[1]  # finite response in first minute, not pure dead time
    np.testing.assert_allclose(b[2:],[x[2]*np.cos(OMEGA)+x[3]*np.sin(OMEGA),x[3]*np.cos(OMEGA)-x[2]*np.sin(OMEGA)],atol=6e-8)
    for _ in range(239):nxt,r,terminated,truncated,_=on.step(0)
    assert truncated and not terminated and len(nxt)==4 and on._elapsed_steps==240
    assert not any('queue' in k for k in vars(on.unwrapped))
    assert np.isfinite(nxt).all();off.close();on.close()


@pytest.mark.parametrize('capacity',[17,500])
def test_fourD_replay_matches_inherited_sequence_semantics_and_wrap(capacity):
    replay=ThermalReplay(capacity)
    for i in range(600):
        x=np.array([i,i/100,0,1],np.float32);n=x+np.array([1,.01,0,0],np.float32)
        # Exact next observation is reused within each factual episode.
        if i and i%240: x=previous.copy();n=x+np.array([1,.01,0,0],np.float32)
        replay.add(x,i%2,-i/10,n,False,i%240==239,0,i//240,i%240);previous=n
    expected,eh=replay.eligible(10)
    got,ids=replay.sample(np.random.default_rng(4),6,10)
    assert set(ids)<=set(expected)
    np.testing.assert_array_equal(got.horizon.numpy(),eh[np.searchsorted(expected,ids)])
    for i,h in enumerate(got.horizon):
        assert got.valid[i].sum()==h
        assert not got.truncated[i,:h-1].any()
        np.testing.assert_array_equal(got.observation[i,0],replay.obs[ids[i]%capacity])
    td1,_=replay.sample(np.random.default_rng(3),10)
    assert td1.observation.shape==(10,4)


def fixture_batch(seed=2):
    r=np.random.default_rng(seed);x=r.normal(size=(8,4)).astype(np.float32);x[:,:2]+=22
    return TransitionBatch(torch.from_numpy(x),torch.arange(8)%2,-torch.arange(8).float()/10,torch.from_numpy(x+.01),torch.zeros(8,dtype=torch.bool),torch.zeros(8,dtype=torch.bool))


def test_real10_DDQN_manual_target_and_truncated_suffix():
    cfg=read(ROOT/'experiments/thermal_response_config.json');q=make_learner(7,cfg)
    with torch.no_grad():
        for p in q.online_model.parameters():p.zero_()
        for p in q.target_model.parameters():p.zero_()
        q.online_model.estimator.network.bias.copy_(torch.tensor([0.,2.]))
        q.target_model.estimator.network.bias.copy_(torch.tensor([99.,5.]))
    r=ThermalReplay(100)
    for i in range(22):
        x=np.array([i,22,0,1],np.float32);r.add(x,0,-1.,x+np.array([1,0,0,0],np.float32),False,i==11,0,i//12,i%12)
    batch,_=r.sample(np.random.default_rng(9),12,10);_,trace=loss_details(q,batch)
    assert (trace['next_value']==5).all()
    assert min(trace['horizon'])<10
    for i,h in enumerate(trace['horizon']):
        expected=-sum(.99**j for j in range(h))+.99**h*5
        np.testing.assert_allclose(trace['target'][i],expected,atol=2e-6)


def test_combined_loss_single_Adam_and_fixed_normalization():
    cfg=read(ROOT/'experiments/thermal_response_config.json');a=make_learner(1,cfg);b=deepcopy(a)
    real=fixture_batch();plan=fixture_batch(3);target=tensor_sha(a.target_model.state_dict())
    combined_update(a,real,plan,keep=True)
    b.optimizer.zero_grad();x,_=loss_details(b,real);y,_=loss_details(b,plan);(x+y).backward();torch.nn.utils.clip_grad_norm_(b.online_model.parameters(),10);b.optimizer.step()
    for p,q in zip(a.online_model.parameters(),b.online_model.parameters()):torch.testing.assert_close(p,q,atol=0,rtol=0)
    assert tensor_sha(a.target_model.state_dict())==target
    assert int(next(iter(a.optimizer.state.values()))['step'])==1
    x=np.array([12,32,.3,.4],np.float32)
    np.testing.assert_allclose(normalize(x),[-1,1,.3,.4])


def test_framework_WM_hybrid_clock_no_oracle_no_clipping_and_no_Q_gradient():
    w=make_world(3,[.2,.1]);assert isinstance(w,MLPWorldModel)
    assert any(isinstance(x,torch.nn.Tanh) for x in w.network)
    with torch.no_grad():w.delta_head.weight.zero_();w.delta_head.bias.copy_(torch.tensor([1000.,-1000.]))
    r=ThermalReplay(20)
    for i in range(10):
        x=np.array([22+i,22,0,1],np.float32);r.add(x,1,-1.,x+np.array([1,0,0,0],np.float32),False,False,0,0,i)
    factual,ids=r.sample(np.random.default_rng(1),8);before=tensor_sha(w.state_dict())
    with patch.object(ThermalEnv,'step',side_effect=AssertionError('oracle planning')):
        plan,flags,raw=planning(w,factual,ids,r,np.array([[18,18],[30,35]]))
        assert raw[:,0].min()>200 and raw[:,1].max()<-70  # NO clipping to source or physical range
        assert flags['raw_outside_source_range']==8
        assert not plan.terminated.any() and not plan.next_observation.requires_grad
        cfg=read(ROOT/'experiments/thermal_response_config.json');q=make_learner(4,cfg);combined_update(q,factual,plan)
    assert before==tensor_sha(w.state_dict()) and all(x.grad is None for x in w.parameters())
    np.testing.assert_allclose(raw[:,2:],np.tile([np.sin(OMEGA),np.cos(OMEGA)],(8,1)),atol=6e-8)
