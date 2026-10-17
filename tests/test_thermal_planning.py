"""Meaningful mathematical/boundary/cache/resume regressions, no score thresholds."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import joblib
import numpy as np
import pandas as pd
import pytest
import torch
from experiments.thermal_response import *
from experiments.thermal_planning import rollout_plan,RolloutNonFinite,train_cell,copy_source,PRIOR
from experiments import thermal_response_run as base
from experiments.validate_thermal_response import qa_check

class ToyWM:
    def __init__(self,terminal=False,nonfinite=False):self.terminal=terminal;self.nonfinite=nonfinite
    def predict(self,x,a):
        nxt=x+torch.stack([torch.ones(len(x)),a.float()+1,torch.zeros(len(x)),torch.zeros(len(x))],1)
        if self.nonfinite:nxt[:]=float('nan')
        p=torch.full((len(x),),float(self.terminal));r=-nxt[:,0]
        return SimpleNamespace(next_observation=nxt,reward=r,terminated_probability=p)

class GreedyQ:
    def __call__(self,x):
        # switches after Ti23, ties select0 by the existing torch.argmax rule.
        return SimpleNamespace(values=SimpleNamespace(q=[torch.stack([x[:,0]-23,23-x[:,0]],1)]))

def fixture(minutes=(0,230,231,238,239)):
    b=len(minutes);x=torch.tensor([[20.,22.,0.,1.]]).repeat(b,1);a=torch.arange(b)%2
    data=TransitionBatch(x,a,torch.full((b,),9999.),torch.full_like(x,-9999.),torch.zeros(b,dtype=torch.bool),torch.zeros(b,dtype=torch.bool))
    replay=SimpleNamespace(minute=np.array(minutes),capacity=b);return data,np.arange(b),replay

@pytest.mark.parametrize('real_n',[1,10])
def test_Hp1_exact_existing_plan_loss_gradient_and_manual_Adam(real_n):
    configure();cfg=read(base.CONFIG);a=make_learner(33,cfg);b=deepcopy(a);wm=make_world(33,[.1,.2]);f,ids,replay=fixture()
    old,flags,raw=planning(wm,f,ids,replay,np.array([[0,0],[50,50]]))
    new,cost,depth,_=rollout_plan(wm,a.online_model,f,ids,replay,np.array([[0,0],[50,50]]),1)
    for name in ['observation','action','reward','next_observation','terminated','truncated']:torch.testing.assert_close(getattr(old,name),getattr(new,name),atol=0,rtol=0)
    assert cost['model_transitions']==len(ids) and cost['imagined_chain_links']==0
    real=f if real_n==1 else SequenceBatch(f.observation[:,None].repeat(1,10,1),f.action[:,None].repeat(1,10),torch.zeros(len(ids),10),f.next_observation[:,None].repeat(1,10,1),torch.zeros(len(ids),10,dtype=torch.bool),torch.zeros(len(ids),10,dtype=torch.bool),torch.ones(len(ids),10,dtype=torch.bool),torch.full((len(ids),),10,dtype=torch.long))
    before=deepcopy(a.online_model.state_dict());target=deepcopy(a.target_model.state_dict());opt=deepcopy(a.optimizer.state_dict())
    _,trace=combined_update(a,real,new,True);combined_update(b,real,old)
    assert tensor_sha(a.online_model.state_dict())==tensor_sha(b.online_model.state_dict())
    trace.update(Q_before=before,Q_after=deepcopy(a.online_model.state_dict()),target_weights=target,optimizer_before=opt,optimizer_after=deepcopy(a.optimizer.state_dict()),real_batch=real,planning_batch=new)
    assert qa_check(trace,cfg)['autograd_evaluations']==2


def test_Hp10_actual_chain_logged_first_action_greedy_and_TimeLimit():
    f,ids,replay=fixture();q=GreedyQ();wm=ToyWM();r,counts,depth,trace=rollout_plan(wm,q,f,ids,replay,np.array([[-100,-100],[100,100]]),10,True)
    np.testing.assert_array_equal(r.horizon,[10,10,9,2,1]);assert counts['model_transitions']==32 and counts['planning_targets']==5
    assert counts['imagined_chain_origins']==4 and counts['imagined_chain_links']==27
    torch.testing.assert_close(r.action[:,0],f.action,atol=0,rtol=0)
    for i,h in enumerate(r.horizon.tolist()):
        assert r.observation[i,0,0]==20 and r.next_observation[i,h-1,0]==20+h
        if h>1:
            torch.testing.assert_close(r.observation[i,1:h],r.next_observation[i,:h-1],atol=0,rtol=0)
            assert r.action[i,1:h].tolist()==q(r.observation[i,1:h]).values.q[0].argmax(1).tolist()
        assert bool(r.truncated[i,h-1])==(int(replay.minute[i])+h==240)
        assert not r.terminated[i].any()
    assert counts['online_greedy_rows']==27 and sum(x['rows'] for x in depth)==32
    assert not r.next_observation.requires_grad and not r.reward.requires_grad
    # Factual future fields are poisoned above. They never enter the rollout.
    assert r.next_observation.max()<9999 and r.reward.min()>-9999

@pytest.mark.parametrize('terminal',[False,True])
def test_discount_bootstrap_actual_short_endpoint_not_reset_or_terminal(terminal):
    f,ids,replay=fixture((238,239));plan,_,_,_=rollout_plan(ToyWM(terminal),GreedyQ(),f,ids,replay,np.array([[0,0],[100,100]]),10)
    target=NStepTargetGenerator(.99).generate(plan.reward,torch.tensor([7.,7.]),plan.terminated,plan.valid)
    for i,h in enumerate(plan.horizon):
        expected=sum(.99**j*float(plan.reward[i,j]) for j in range(h))+(0 if terminal else .99**int(h)*7)
        assert float(target[i])==pytest.approx(expected,abs=1e-5)
    if terminal:assert plan.horizon.tolist()==[1,1] and plan.terminated[:,0].all()
    else:assert plan.horizon.tolist()==[2,1] and plan.truncated[0,1] and plan.truncated[1,0]


def test_nonfinite_fails_no_clipping_or_fallback_and_outside_is_kept():
    f,ids,replay=fixture()
    with pytest.raises(RolloutNonFinite) as e:rollout_plan(ToyWM(nonfinite=True),GreedyQ(),f,ids,replay,np.array([[0,0],[1,1]]),10)
    assert e.value.depth==1 and np.isnan(e.value.raw).all()
    plan,cost,_,_=rollout_plan(ToyWM(),GreedyQ(),f,ids,replay,np.array([[0,0],[1,1]]),10)
    assert cost['raw_outside_source_range']==cost['model_transitions'] and plan.next_observation.max()>1


def test_planning_has_no_environment_access_or_parameter_mutation():
    cfg=read(base.CONFIG);q=make_learner(34,cfg);wm=make_world(34,[.1,.1]);f,ids,replay=fixture();before=tensor_sha(wm.state_dict());qsha=tensor_sha(q.online_model.state_dict())
    with patch.object(ThermalEnv,'step',side_effect=AssertionError('planning oracle')):
        plan,_,_,_=rollout_plan(wm,q.online_model,f,ids,replay,np.array([[0,0],[100,100]]),10)
    assert tensor_sha(wm.state_dict())==before and tensor_sha(q.online_model.state_dict())==qsha
    combined_update(q,f,plan)
    assert tensor_sha(wm.state_dict())==before and all(p.grad is None for p in wm.parameters())
    assert all(not t.requires_grad for t in [plan.observation,plan.next_observation,plan.reward])


def test_direct_replay_bool_path_does_not_use_Transition_to_batch():
    from modular_rl.data import Transition
    r=ThermalReplay(800)
    with patch.object(Transition,'to_batch',side_effect=AssertionError('failing numpy.bool scalar conversion path')):
        for i in range(720):
            x=np.array([i%240,22,0,1],np.float32);nxt=x+[1,0,0,0]
            r.add(x,0,-1.,nxt,np.bool_(False),np.bool_(i%240==239),0,i//240,i%240)
        real,ids=r.sample(np.random.default_rng(1),64,10);factual,pids=r.sample(np.random.default_rng(2),64)
        assert real.terminated.dtype==real.truncated.dtype==torch.bool
        plan,_,_,_=rollout_plan(ToyWM(),GreedyQ(),factual,pids,r,np.array([[0,0],[1000,1000]]),10)
        for b in [real,plan]:
            targets=NStepTargetGenerator(.99).generate(b.reward,torch.ones(64),b.terminated,b.valid)
            assert torch.isfinite(targets).all() and not b.terminated.any()


def test_actual_source_smoke_interruption_resume_matches_uninterrupted(tmp_path):
    # This integration check reuses read-only source artifacts; it does not fit source.
    source=base.source_folder(PRIOR/'confirmation',20261028,'long')
    if not source.exists():pytest.skip('read-only actual source cache not present')
    cfg=read(base.CONFIG);seed=20390021
    for root in [tmp_path/'uninterrupted',tmp_path/'resumed']:copy_source(base.source_folder(root,seed,'long'),source)
    whole=train_cell(tmp_path/'uninterrupted',seed,'long','R10P10',cfg,120,steps=800,profile=True)
    part=train_cell(tmp_path/'resumed',seed,'long','R10P10',cfg,120,steps=800,profile=True,interrupt_at=640)
    assert part['status']=='partial' and part['step']==640
    completed=train_cell(tmp_path/'resumed',seed,'long','R10P10',cfg,120,steps=800,profile=True)
    a=joblib.load(Path(whole['folder'])/'resume.joblib');b=joblib.load(Path(completed['folder'])/'resume.joblib')
    for key in ['learner','wm','wm_opt']:
        obj=lambda x:x[key].online_model.state_dict() if key=='learner' else x[key].state_dict()
        assert tensor_sha(obj(a))==tensor_sha(obj(b))
    assert tensor_sha(a['learner'].optimizer.state_dict())==tensor_sha(b['learner'].optimizer.state_dict())
    assert a['counts']==b['counts'] and a['plan_cost']==b['plan_cost'] and a['plan_hist']==b['plan_hist']
    assert tensor_sha(vars(a['replay']))==tensor_sha(vars(b['replay']))
    assert all(a['rng'][k].bit_generator.state==b['rng'][k].bit_generator.state for k in a['rng'])
    assert completed['resume_count']==1 and completed['step']==800


def test_factorial_contrasts_distinguish_planning_real_and_interaction():
    from experiments.thermal_planning_report import contrasts,summary
    rows=[]
    for seed in [1,2,3]:
        for response,values in [('short',[0,2,1,3,4,8]),('long',[0,2,1,4,8,10])]:
            for arm,value in zip(['DDQN1','DDQN10','R1P1','R10P1','R1P10','R10P10'],values):
                rows.append(dict(seed=seed,response=response,arm=arm,evaluation='new_evaluation',**{k:value+seed for k in ['dense_AUC','coarse_AUC','early_AUC','final_reward_per_minute','final_band_fraction','final_Ti_MAE','final_ON_minutes','final_max_consecutive_ON']}))
    data=pd.DataFrame(rows);effects=contrasts(data);primary=effects[(effects.metric=='dense_AUC')&(effects.seed==1)].set_index('contrast').effect
    assert primary['Delta_P10_long']==6 and primary['real_effect_P10_long']==2
    assert primary['interaction_2x2_long']==-1 and primary['interaction_2x2_short']==2
    assert primary['real_effect_response_interaction_P10']==-2
    assert summary(effects).n_seeds.eq(3).all()
    # Missing one arm removes only comparisons which need that arm, not all seed data.
    partial=data[~((data.seed==3)&(data.response=='long')&(data.arm=='R1P10'))]
    counts=summary(contrasts(partial));counts=counts[counts.metric=='dense_AUC'].set_index('contrast').n_seeds
    assert counts['Delta_P10_long']==3 and counts['real_effect_P10_long']==2
