"""Deterministic scientific contracts; no learning success thresholds."""
from copy import deepcopy
import math
from unittest.mock import patch
import numpy as np
import pytest
import torch
from torch import nn
from experiments.mountaincar_adaptive import (CONFIG,read,configure,environment,change_dynamics,Replay,Transform,make_world,make_learner,loss_details,combined_update,planning,tensor_sha,create_context,fingerprint,evaluate)
from modular_rl.component.buffer import SequenceReplayBuffer
from modular_rl.data import Transition,TransitionBatch


def test_gravity_shift_preserves_state_clock_and_persists_after_reset():
    e=environment(.0025);obs,_=e.reset(seed=7)
    for _ in range(5):obs,*_=e.step(2)
    state=np.array(e.unwrapped.state);elapsed=e._elapsed_steps;change_dynamics(e,.00275)
    np.testing.assert_array_equal(state,e.unwrapped.state);assert e._elapsed_steps==elapsed
    p,v=state;v=np.clip(v+.001-math.cos(3*p)*.00275,-.07,.07);p=np.clip(p+v,-1.2,.6)
    if p==-1.2 and v<0:v=0
    nxt,_,_,_,_=e.step(2);np.testing.assert_array_equal(nxt,np.array([p,v],np.float32))
    e.reset(seed=8);assert e.unwrapped.gravity==.00275 and e.unwrapped.force==.001;e.close()


@pytest.mark.parametrize('capacity',[8,50])
def test_packed_replay_matches_framework_sequences_and_eviction(capacity):
    a=Replay(capacity);b=SequenceReplayBuffer(capacity,seed=31);rng=np.random.default_rng(31)
    for i in range(25):
        x=np.array([i,i/100],np.float32);nxt=np.array([i+1,(i+1)/100],np.float32);boundary=i%5==4
        a.add(x,i%3,-1.,nxt,boundary and i%2==0,boundary and i%2==1,int(i>=13),i//5,i%5)
        b.add(Transition(x,i%3,-1.,nxt,boundary and i%2==0,boundary and i%2==1))
    aa,ids=a.sample(rng,4,3);bb=b.sample(4,length=3)
    for k in ['observation','next_observation','action','reward','terminated','truncated','horizon','valid']:torch.testing.assert_close(getattr(aa,k),getattr(bb,k),atol=0,rtol=0)
    # One-step ring and n-step readiness have separate support.
    c=Replay(100)
    for i in range(4):c.add(np.array([i,0],np.float32),0,-1.,np.array([i+1,0],np.float32),False,False,0,0,i)
    assert len(c.eligible(1)[0])==4 and len(c.eligible(3)[0])==2


def test_DDQN_nstep_hand_target_terminal_vs_truncation():
    configure();cfg=read(CONFIG);l=make_learner(9,cfg)
    with torch.no_grad():
        for p in l.online_model.parameters():p.zero_()
        for p in l.target_model.parameters():p.zero_()
        l.online_model.estimator.network.bias.copy_(torch.tensor([0.,2.,1.]))
        l.target_model.estimator.network.bias.copy_(torch.tensor([99.,5.,8.]))
    replay=Replay(30)
    for i in range(6):
        x=np.array([i,0],np.float32);replay.add(x,0,-1.,x+np.array([1,0],np.float32),i==2,i==5,0,i//3,i%3)
    b,_=replay.sample(np.random.default_rng(1),6,3);_,d=loss_details(l,b)
    assert np.all(d['next_value']==5.)  # online selects1, target evaluates1, not max99
    for i,h in enumerate(d['horizon']):
        term=bool(d['terminated'][i,h-1]);expected=sum(-.98**k for k in range(h))+(0 if term else .98**h*5)
        assert abs(d['target'][i]-expected)<1e-6


def batch(seed):
    rng=np.random.default_rng(seed);x=rng.normal(size=(8,2)).astype(np.float32)
    return TransitionBatch(torch.from_numpy(x),torch.arange(8)%3,-torch.ones(8),torch.from_numpy(x+.01),torch.zeros(8,dtype=torch.bool),torch.zeros(8,dtype=torch.bool))


def test_sum_at_same_Q_clip_once_single_Adam_and_no_target_update():
    cfg=read(CONFIG);a=make_learner(3,cfg);b=deepcopy(a);real=batch(5);plan=batch(6);target_sha=tensor_sha(a.target_model.state_dict())
    _,qa=combined_update(a,real,plan,keep=True)
    b.optimizer.zero_grad(set_to_none=True);lr,_=loss_details(b,real);lp,_=loss_details(b,plan);(lr+lp).backward();torch.nn.utils.clip_grad_norm_(b.online_model.parameters(),10.);b.optimizer.step()
    for p,q in zip(a.online_model.parameters(),b.online_model.parameters()):torch.testing.assert_close(p,q,atol=0,rtol=0)
    assert tensor_sha(a.target_model.state_dict())==target_sha and int(next(iter(a.optimizer.state.values()))['step'])==1
    assert not any(p.grad is not None for p in a.target_model.parameters())


def test_planning_has_no_environment_access_no_chain_detached_WM():
    tf=Transform(np.zeros(2),np.ones(2),np.zeros(2),np.ones(2)*.001);wm=make_world(1);r=Replay(20)
    for i in range(8):r.add(np.array([-.5,0],np.float32),i%3,-1.,np.array([-.5,0],np.float32),False,False,0,0,i)
    factual,ids=r.sample(np.random.default_rng(4),4);before=tensor_sha(wm.state_dict())
    with patch('gymnasium.envs.classic_control.mountain_car.MountainCarEnv.step',side_effect=AssertionError('planning env query')):
        p,flags,raw=planning(wm,tf,factual,ids,r)
        changed=deepcopy(factual);changed.next_observation.fill_(999.)
        other,_,_=planning(wm,tf,changed,ids,r)
        torch.testing.assert_close(other.next_observation,p.next_observation,atol=0,rtol=0)
    assert p.observation.shape==(4,2) and len(r)==8 and not p.next_observation.requires_grad
    l=make_learner(2,read(CONFIG));combined_update(l,factual,p)
    assert tensor_sha(wm.state_dict())==before and all(x.grad is None for x in wm.parameters())


def test_transform_is_fixed_train_only_and_one_hot():
    d=dict(observation=np.array([[-.5,.01],[-.4,.02],[100.,100.]],np.float32),next_observation=np.array([[-.49,.02],[-.38,.01],[200.,200.]],np.float32))
    t=Transform.fit(d,np.array([True,True,False]));np.testing.assert_allclose(t.mean,[-.45,.015])
    x=t.inputs(d['observation'][:2],[0,2]);np.testing.assert_array_equal(x[:,2:],[[1,0,0],[0,0,1]])
    y=t.targets(d['observation'][:2],d['next_observation'][:2]);np.testing.assert_allclose(t.native(y),d['next_observation'][:2]-d['observation'][:2],atol=1e-8)
    assert tensor_sha(make_world(10).state_dict())!=tensor_sha(make_world(11).state_dict())


def test_bare_CLI_runs_smoke_before_main_worker(monkeypatch,tmp_path):
    import sys
    from experiments import mountaincar_adaptive as api
    from experiments import validate_mountaincar_adaptive as validator
    calls=[];out=tmp_path/'not_created'
    monkeypatch.setattr(sys,'argv',['mountaincar_adaptive'])
    monkeypatch.setattr(api,'prepare',lambda: (calls.append('prepare') or out))
    monkeypatch.setattr(api,'profile_and_freeze',lambda p:calls.append(('profile',p)))
    monkeypatch.setattr(validator,'smoke',lambda p:calls.append(('smoke',p)))
    monkeypatch.setattr(api,'worker',lambda p:calls.append(('worker',p)))
    api.main()
    assert calls==['prepare',('profile',out),('smoke',out),('worker',out)]
    assert not out.exists()
