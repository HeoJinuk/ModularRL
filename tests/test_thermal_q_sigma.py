"""Independent numerical, collection, boundary and optimizer contracts."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from itertools import product
import joblib
import numpy as np
import pytest
import torch
from experiments import thermal_q_sigma as qs
from test_thermal_tree_backup import toy

def check(b,q,mu=None,sigma=.5):
    mu=torch.full_like(b.reward,.5,dtype=torch.float64) if mu is None else mu
    g,d=qs.sigma_target(q,b,mu,sigma,True)
    expected=qs.scalar_reference(b,q.online_model,q.target_model,.9,mu,sigma)
    np.testing.assert_allclose(g,expected,atol=2e-5,rtol=2e-6)
    assert not g.requires_grad
    return float(g[0]),d

@pytest.mark.parametrize('terminal,truncated',[(False,False),(True,False),(False,True)])
def test_n1_expected_DDQN(terminal,truncated):
    b,q=toy((1,),terminal,truncated);g,_=check(b,q)
    assert g==pytest.approx(-1+(0 if terminal else .9*3))

@pytest.mark.parametrize('sigma',[0.,.5,1.])
def test_nongreedy_cut_and_reward_invariance(sigma):
    b,q=toy((1,0,1,0));g,d=check(b,q,sigma=sigma)
    assert d['pi'][0,1]==d['rho'][0,1]==d['c'][0,1]==0 and d['ell'][0]==2
    b.reward[0,2:]=torch.tensor([-999.,888.]);assert check(b,q,sigma=sigma)[0]==g
    _,tb=qs.tb.tree_target(q,b,True);assert d['ell'][0]==tb['ell'][0]

@pytest.mark.parametrize('mu,c',[(1.,1.),(.5,1.5),(.025,20.5)])
def test_greedy_weights_uncapped(mu,c):
    b,q=toy((1,0,0,0));g,d=check(b,q,torch.full_like(b.reward,mu,dtype=torch.float64))
    assert d['c'][0,0]==pytest.approx(c) and np.isfinite(g)
    if mu==1:assert g==pytest.approx(float(qs.tb.tree_target(q,b)[0][0]),abs=2e-6)

def test_sigma0_TB_sigma1_not_uncorrected_and_drift_ties():
    b,q=toy((1,0,0,0),online=[[0,0]]*5)
    assert check(b,q,sigma=0)[0]==pytest.approx(float(qs.tb.tree_target(q,b)[0][0]),abs=2e-6)
    g,_=check(b,q,sigma=1);unc=qs.NStepTargetGenerator(.9).generate(b.reward,torch.tensor([3.]),b.terminated,b.valid)
    assert abs(g-float(unc[0]))>1
    q.online_model.table[1]=torch.tensor([0.,1.]);_,d=check(b,q);assert d['ell'][0]==1

@pytest.mark.parametrize('terminal',[False,True])
def test_suffix_boundary_actual_endpoint_no_duplicate_reward(terminal):
    b,q=toy((0,0,0,0),terminal,not terminal,m=2);b.reward[0,2:]=99999;q.target_model.table[2,0]=7
    g,_=check(b,q,torch.ones_like(b.reward,dtype=torch.float64))
    assert g==pytest.approx(-1-.9*2+(0 if terminal else .9**2*7),abs=2e-6)

def test_behavior_marginal_random_greedy_drift_and_readiness():
    replay=qs.BehaviorReplay(64)
    for i in range(25):
        x=np.array([i,22,0,1],np.float32)
        mu=replay.add_behavior(x,i%2,-i,x+np.array([1,0,0,0],np.float32),False,i%12==11,0,i//12,i%12,.4,0)
        assert mu==pytest.approx(.8 if i%2==0 else .2)
    b,ids=replay.sample(np.random.default_rng(1),24,10);mu=replay.sampled_mu(b,ids)
    assert set(ids)==set(range(24))
    for row,idx in enumerate(ids):
        m=min(10,12-idx%12);assert b.horizon[row]==m
        np.testing.assert_allclose(mu[row,:m],replay.mu[idx:idx+m]);assert (mu[row,m:]==1).all()
    assert replay.collected_greedy[1]==0 and replay.mu[1]==pytest.approx(.2) # remains collected probability despite later Q drift

@pytest.mark.parametrize('sigma',[0.,.5,1.])
def test_stochastic_small_MDP_exact_behavior_enumeration_Qpi_fixedpoint(sigma):
    pi=np.array([[.3,.7],[.6,.4]]);mu=np.array([[.8,.2],[.25,.75]]);reward=np.array([[1.,-2.],[.5,3.]]);gamma=.8
    nxt=np.array([[0,1],[1,0]]);P=np.zeros((2,2))
    for s in range(2):
        for a in range(2):P[s,nxt[s,a]]+=pi[s,a]
    v=np.linalg.solve(np.eye(2)-gamma*P,(pi*reward).sum(1));q=reward+gamma*v[nxt]
    for s0,a0 in product(range(2),repeat=2):
        expected=0.
        for a1,a2 in product(range(2),repeat=2):
            states=[s0];actions=[a0,a1,a2];prob=1.
            for k,a in enumerate(actions):
                if k:prob*=mu[states[-1],a]
                states.append(nxt[states[-1],a])
            rewards=np.array([[reward[s,a] for s,a in zip(states,actions)]])
            vals=np.array([[v[s] for s in states[1:]]]);sel=np.array([[q[states[j],actions[j]] for j in [1,2]]])
            ps=np.array([[pi[states[j],actions[j]] for j in [1,2]]]);ms=np.array([[mu[states[j],actions[j]] for j in [1,2]]])
            g,ratio,c=qs.cv_return(*(torch.from_numpy(z) for z in [rewards,vals,sel,ps,ms]),torch.zeros(1,3,dtype=torch.bool),torch.ones(1,3,dtype=torch.bool),gamma,sigma)
            scalar=rewards[0,-1]+gamma*vals[0,-1]
            for k in [1,0]:scalar=rewards[0,k]+gamma*(vals[0,k]+(sigma*ps[0,k]/ms[0,k]+(1-sigma)*ps[0,k])*(scalar-sel[0,k]))
            assert float(g[0])==pytest.approx(scalar,abs=1e-12);expected+=prob*float(g[0])
        assert expected==pytest.approx(q[s0,a0],abs=1e-12)

def test_detach_factual_WM_and_independent_combined_Adam():
    qs.configure();cfg=qs.read(qs.base.CONFIG);q=qs.make_learner(7,cfg);wm=qs.make_world(7,[.1,.1])
    opt=torch.optim.Adam(wm.parameters(),lr=.001,foreach=False)
    replay=qs.BehaviorReplay(1000)
    for i in range(720):
        x=np.array([20+i%240*.001,22,0,1],np.float32);nxt=np.array([20+(i%240+1)*.001,22,0,1],np.float32)
        replay.add_behavior(x,i%2,-.4,nxt,False,i%240==239,0,i//240,i%240,.4,0)
    real,ids=replay.sample(np.random.default_rng(1),64,10);factual,pids=replay.sample(np.random.default_rng(2),64)
    initial=qs.tensor_sha(wm.state_dict());wm.learn_delta(factual,opt);assert initial!=qs.tensor_sha(wm.state_dict())
    wm.zero_grad(set_to_none=True);before_wm=qs.tensor_sha(wm.state_dict())
    with patch.object(qs.ThermalEnv,'step',side_effect=AssertionError('planning oracle')):
        plan,_,_,pqa=qs.rollout_plan(wm,q.online_model,factual,pids,replay,np.array([[0,0],[100,100]]),1,True)
    assert not plan.next_observation.requires_grad and not plan.reward.requires_grad
    before=deepcopy(q.online_model.state_dict());target=deepcopy(q.target_model.state_dict());optbefore=deepcopy(q.optimizer.state_dict())
    pqa.update(WM_SHA_before=before_wm,WM_SHA_after_Q=before_wm,WM_gradient_SHA_before_Q='none',WM_gradient_SHA_after_Q='none')
    with patch.object(q.optimizer,'step',wraps=q.optimizer.step) as step:
        _,trace=qs.sigma_update(q,real,plan,replay.sampled_mu(real,ids),True);assert step.call_count==1
    assert all(p.grad is None for p in wm.parameters()) and before_wm==qs.tensor_sha(wm.state_dict())
    trace.update(Q_before=before,Q_after=deepcopy(q.online_model.state_dict()),target_weights=target,optimizer_before=optbefore,optimizer_after=deepcopy(q.optimizer.state_dict()),real_batch=real,mu=replay.sampled_mu(real,ids),planning_batch=plan,planning=pqa)
    assert qs.validate_trace(trace,cfg)['manual_Adam']


def test_actual_source_resume_matches_uninterrupted(tmp_path):
    qs.configure();source=qs.base.source_folder(qs.tb.SWEEP/'confirmation',20261028,'long');seed=20390051;cfg=qs.read(qs.base.CONFIG)
    if not source.exists():pytest.skip('source unavailable')
    for name in ['whole','resumed']:qs.copy_source(qs.base.source_folder(tmp_path/name,seed,'long'),source)
    a=qs.train_cell(tmp_path/'whole',seed,'long','D',cfg,120,steps=800,profile=True)
    part=qs.train_cell(tmp_path/'resumed',seed,'long','D',cfg,120,steps=800,profile=True,interrupt_at=640)
    assert part['status']=='partial'
    b=qs.train_cell(tmp_path/'resumed',seed,'long','D',cfg,120,steps=800,profile=True)
    ca=joblib.load(Path(a['folder'])/'resume.joblib');cb=joblib.load(Path(b['folder'])/'resume.joblib')
    for role in ['online_model','target_model']:
        assert qs.tensor_sha(getattr(ca['learner'],role).state_dict())==qs.tensor_sha(getattr(cb['learner'],role).state_dict())
    assert qs.tensor_sha(ca['learner'].optimizer.state_dict())==qs.tensor_sha(cb['learner'].optimizer.state_dict())
    assert qs.tensor_sha(ca['wm'].state_dict())==qs.tensor_sha(cb['wm'].state_dict())
    assert qs.tensor_sha(ca['wm_opt'].state_dict())==qs.tensor_sha(cb['wm_opt'].state_dict())
    assert qs.tensor_sha(vars(ca['replay']))==qs.tensor_sha(vars(cb['replay']))
    assert ca['counts']==cb['counts'] and b['resume_count']==1
    assert all(ca['rng'][k].bit_generator.state==cb['rng'][k].bit_generator.state for k in ca['rng'])



def test_stochastic_pi_nonzero_CV_and_stochastic_MDP_fixedpoint():
    # Arbitrary frozen estimates: residuals nonzero, exposing ratio/index errors.
    r=torch.tensor([[1.,-2.,4.]],dtype=torch.float64);v=torch.tensor([[3.,5.,7.]],dtype=torch.float64);q=torch.tensor([[9.,-3.]],dtype=torch.float64)
    pi=torch.tensor([[.3,.7]],dtype=torch.float64);mu=torch.tensor([[.8,.2]],dtype=torch.float64)
    for sigma in [0.,.5,1.]:
        g,rho,c=qs.cv_return(r,v,q,pi,mu,torch.zeros(1,3,dtype=torch.bool),torch.ones(1,3,dtype=torch.bool),.8,sigma)
        expected=4+.8*7
        for k in [1,0]:expected=float(r[0,k])+.8*(float(v[0,k])+(sigma*float(pi[0,k]/mu[0,k])+(1-sigma)*float(pi[0,k]))*(expected-float(q[0,k])))
        assert float(g[0])==pytest.approx(expected,abs=1e-12)
        np.testing.assert_allclose(rho,pi/mu,atol=0,rtol=0)
    # Two stochastic next states, enumerate both actions AND outcomes exactly.
    pi=np.array([[.3,.7],[.6,.4]]);mu=np.array([[.8,.2],[.25,.75]]);reward=np.array([[1.,-2.],[.5,3.]])
    P=np.array([[[.7,.3],[.2,.8]],[[.4,.6],[.9,.1]]]);gamma=.8
    v=np.linalg.solve(np.eye(2)-gamma*np.einsum('sa,san->sn',pi,P),(pi*reward).sum(1));q=reward+gamma*np.einsum('san,n->sa',P,v)
    for sigma in [0.,.5,1.]:
        for s0,a0 in product(range(2),repeat=2):
            total=0.;sample_values=[]
            for s1,a1,s2,a2,s3 in product(range(2),repeat=5):
                states=[s0,s1,s2,s3];actions=[a0,a1,a2]
                prob=P[s0,a0,s1]*mu[s1,a1]*P[s1,a1,s2]*mu[s2,a2]*P[s2,a2,s3]
                rr=np.array([[reward[s,a] for s,a in zip(states,actions)]]);vv=np.array([[v[s] for s in states[1:]]]);qq=np.array([[q[s1,a1],q[s2,a2]]]);pp=np.array([[pi[s1,a1],pi[s2,a2]]]);mm=np.array([[mu[s1,a1],mu[s2,a2]]])
                g,_,_=qs.cv_return(*(torch.from_numpy(z) for z in [rr,vv,qq,pp,mm]),torch.zeros(1,3,dtype=torch.bool),torch.ones(1,3,dtype=torch.bool),gamma,sigma)
                total+=prob*float(g[0]);sample_values.append(float(g[0]))
            assert np.ptp(sample_values)>0 # Fixed point is an expectation, not a zero-residual fixture.
            assert total==pytest.approx(q[s0,a0],abs=1e-12)
