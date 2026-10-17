"""Deterministic sweep contracts: horizons, boundaries, selection and controls."""
from copy import deepcopy
from unittest.mock import patch
import numpy as np
import pandas as pd
import pytest
import torch
from experiments.thermal_response import *
from experiments.thermal_sweep import eligible_count,select_n,NS,batch_diagnostics,make_context,train_cell
from experiments.validate_thermal_response import qa_check

@pytest.mark.parametrize('n',NS)
@pytest.mark.parametrize('capacity',[113,20000])
def test_every_n_actual_target_lineage_pending_overwrite_and_boundary(n,capacity):
    r=ThermalReplay(capacity)
    # Includes natural terminal and TimeLimit; no reset stitching; suffix pending.
    previous=None
    for i in range(739):
        minute=i%240
        x=np.array([i,22,0,1],np.float32) if minute==0 else previous
        nxt=x+np.array([1,0,0,0],np.float32)
        r.add(x,i%2,-(i%17)/10,nxt,i==239,(i%240==239 and i!=239),0,i//240,minute);previous=nxt
    expected,h=r.eligible(n);assert eligible_count(r,n)==len(expected)
    b,ids=r.sample(np.random.default_rng(31),min(64,len(expected)),n)
    if n==1:
        m=np.ones(len(ids),int);reward=b.reward[:,None];term=b.terminated[:,None];valid=torch.ones_like(term)
        start=b.observation;end=b.next_observation
    else:
        m=b.horizon.numpy();reward=b.reward;term=b.terminated;valid=b.valid;start=b.observation[:,0];end=b.next_observation[torch.arange(len(ids)),b.horizon-1]
    np.testing.assert_array_equal(m,h[np.searchsorted(expected,ids)])
    np.testing.assert_array_equal(start,r.obs[ids%capacity]);np.testing.assert_array_equal(end,r.nxt[(ids+m-1)%capacity])
    assert np.all(ids+m<=r.total) and np.all(ids>=max(0,r.total-capacity))
    v=torch.full((len(ids),),7.);got=NStepTargetGenerator(.99).generate(reward,v,term,valid)
    for j,(origin,length) in enumerate(zip(ids,m)):
        expected_return=sum(.99**k*float(r.reward[(origin+k)%capacity]) for k in range(length))
        if not r.term[(origin+length-1)%capacity]:expected_return+=.99**length*7
        assert float(got[j])==pytest.approx(expected_return,abs=1e-4,rel=2e-6)
        assert len(set(r.episode[np.arange(origin,origin+length)%capacity]))==1
        if length<n:assert r.term[(origin+length-1)%capacity] or r.trunc[(origin+length-1)%capacity]


def test_terminal_vs_TimeLimit_short_suffix_all_n():
    r=ThermalReplay(500)
    for i in range(250):
        x=np.array([i,22,0,1],np.float32)
        r.add(x,0,-1.,x+[1,0,0,0],i==119,i==239,0,i//120,i%120)
    for n in NS:
        ids,h=r.eligible(n)
        for boundary in [119,239]:
            j=np.where(ids==boundary)[0][0];assert h[j]==1
        assert set(ids)==set(range(0,max(251-n,240)))


def test_selector_validation_only_balanced_ties_and_long_Dyna_common():
    rows=[]
    for seed in [1,2,3]:
        for response in ['short','long']:
            for kind in ['DDQN','Dyna']:
                for n in NS:rows.append(dict(seed=seed,response=response,kind=kind,n=n,AUC=0 if n in [3,5] else -1,evaluation='validation'))
    got=select_n(pd.DataFrame(rows));assert len(got)==4
    assert all(x['n_best']==x['n_plus']==3 for x in got)
    for row in rows:row['evaluation']='holdout'
    with pytest.raises(AssertionError):select_n(pd.DataFrame(rows))


def test_G_factual_extra_single_Adam_and_diagnostics_noninterference():
    cfg=read(ROOT/'experiments/thermal_response_config.json');q=make_learner(1,cfg);r=ThermalReplay(1000)
    for i in range(512):
        x=np.array([20+i/1000,22,0,1],np.float32);nxt=np.array([20+(i+1)/1000,22,0,1],np.float32)
        r.add(x, i%2,-.1,nxt,False,i%240==239,0,i//240,i%240)
    real,ids=r.sample(np.random.default_rng(1),64,100);extra,eids=r.sample(np.random.default_rng(2),64)
    before=deepcopy(q.online_model.state_dict());target=deepcopy(q.target_model.state_dict());opt=deepcopy(q.optimizer.state_dict())
    with patch.object(ThermalEnv,'step',side_effect=AssertionError('planning oracle')):
        row,trace=combined_update(q,real,extra,True)
    trace.update(Q_before=before,Q_after=deepcopy(q.online_model.state_dict()),target_weights=target,optimizer_before=opt,optimizer_after=deepcopy(q.optimizer.state_dict()),real_batch=real,planning_batch=extra)
    assert qa_check(trace,cfg)['autograd_evaluations']==2
    fingerprint=tensor_sha(dict(Q=q.online_model.state_dict(),target=q.target_model.state_dict(),optimizer=q.optimizer.state_dict(),replay=vars(r),torch=torch.get_rng_state()))
    d=batch_diagnostics(trace,real,ids,r,100,.99,512)
    assert d['n']==100 and d['actual_reward_terms']==int(real.horizon.sum())
    assert fingerprint==tensor_sha(dict(Q=q.online_model.state_dict(),target=q.target_model.state_dict(),optimizer=q.optimizer.state_dict(),replay=vars(r),torch=torch.get_rng_state()))
    assert row['optimizer_step']==1


def test_random_weight_transform_common_separate_rng_and_frozen():
    scale=[.2,.1];q=make_learner(42,read(ROOT/'experiments/thermal_response_config.json'));qsha=tensor_sha(q.online_model.state_dict());rng=torch.get_rng_state().clone()
    w=make_world(42,scale);random=make_world(800042,scale)
    assert tensor_sha(w.state_dict())!=tensor_sha(random.state_dict())
    torch.testing.assert_close(w.delta_scale,random.delta_scale,atol=0,rtol=0)
    assert torch.equal(rng,torch.get_rng_state()) and qsha==tensor_sha(q.online_model.state_dict())
    opt=torch.optim.Adam(w.parameters(),lr=.001,foreach=False);initial=tensor_sha(w.state_dict());initial_opt=tensor_sha(opt.state_dict())
    x=torch.tensor([[22.,23.,0.,1.]]).repeat(4,1);b=TransitionBatch(x,torch.zeros(4,dtype=torch.long),torch.zeros(4),x,torch.zeros(4,dtype=torch.bool),torch.zeros(4,dtype=torch.bool))
    with torch.no_grad():p=w.predict(x,b.action)
    plan=TransitionBatch(x,b.action,p.reward,p.next_observation,b.terminated,b.truncated)
    combined_update(q,b,plan)
    assert tensor_sha(w.state_dict())==initial and tensor_sha(opt.state_dict())==initial_opt and all(p.grad is None for p in w.parameters())


def test_rollout_common_origins_no_reset_stitch_and_free_running_not_teacher_forced():
    from types import SimpleNamespace
    from experiments.thermal_sweep_diagnostics import rollout_origins,predict_rollout
    minute=np.r_[np.arange(40),np.arange(30)];episode=np.r_[np.zeros(40,int),np.ones(30,int)]
    x=np.column_stack([20+minute,22+minute,np.zeros(70),np.ones(70)]).astype(np.float32);nxt=x+np.array([1,1,0,0],np.float32)
    data=dict(observation=x,next_observation=nxt,action=np.zeros(70,np.int64),reward=np.zeros(70,np.float32),terminated=np.zeros(70,bool),truncated=np.isin(np.arange(70),[39,69]),episode=episode,timestep=minute)
    class ConstantWM:
        def predict(self,obs,actions):
            out=torch.as_tensor(obs).clone()
            return SimpleNamespace(next_observation=out,reward=torch.zeros(len(out)))
    origins=rollout_origins(data);np.testing.assert_array_equal(origins,[0,10,40])
    rows,cost=predict_rollout(ConstantWM(),data,origins)
    df=pd.DataFrame(rows)
    for h in [1,3,5,10,20,30]:
        teacher=df[(df['mode']=='teacher_forced')&(df.target=='Ti')&(df.horizon==h)].iloc[0]
        free=df[(df['mode']=='free_running')&(df.target=='Ti')&(df.horizon==h)].iloc[0]
        assert teacher.endpoint_MAE==1 and free.endpoint_MAE==h
        assert free.trajectory_MAE==pytest.approx((h+1)/2)
    assert cost==dict(forward_calls=60,forward_rows=180,environment_queries=0,optimizer_steps=0,fit_rows=0)


def test_dense_coarse_and_early_AUC_are_distinct_observed_definitions():
    from experiments.thermal_sweep_report import metrics,DENSE
    rows=[]
    for step in DENSE:
        for ep in range(10):
            row=dict(seed=1,response='long',arm='D',step=step,reward_per_minute=1. if step==500 else -1.,band_fraction=.5,Ti_MAE=1.,below_fraction=.2,above_fraction=.3,ON_minutes=100,max_consecutive_ON=20)
            rows.append(row)
    result=metrics(pd.DataFrame(rows)).iloc[0]
    assert result.coarse_AUC==-1
    assert result.dense_AUC==pytest.approx(-1+1/60)
    assert result.early_AUC==pytest.approx(-1+1/15)
    assert result.final_reward_per_minute==-1


def test_paired_H2_and_coupling_do_not_substitute_for_H1():
    from experiments.thermal_sweep_report import confirmation_contrasts
    rows=[]
    for response,values in [('short',[0,1,0,3]),('long',[0,4,0,2])]:
        for arm,value in zip('ABCD',values):rows.append(dict(seed=1,response=response,arm=arm,dense_AUC=value,coarse_AUC=value,early_AUC=value,final_reward_per_minute=value))
    d=confirmation_contrasts(pd.DataFrame(rows));d=d[d.metric=='dense_AUC'].set_index('contrast').effect
    assert d['H1_long_D-C']==2 and d['H2_response_interaction']==-1
    assert d['coupling_long']==-2 and d['coupling_short']==2


def test_selection_score_roundtrip_tolerance_does_not_relax_n_decisions():
    from experiments.validate_thermal_sweep import selection_check
    rows=[dict(seed=seed,response=response,kind=kind,n=n,AUC=-.25563256149175156 if n==5 else -.5,evaluation='validation') for seed in [1,2] for response in ['short','long'] for kind in ['DDQN','Dyna'] for n in NS]
    data=pd.DataFrame(rows);selected=select_n(data);expected=deepcopy(selected)
    expected[0]['best_validation_AUC']+=5.551115123125783e-17
    selection_check(data,expected)
    expected=deepcopy(selected);expected[0]['n_plus']=10
    with pytest.raises(AssertionError):selection_check(data,expected)
    expected=deepcopy(selected);expected[0]['plus_validation_AUC']+=1e-5
    with pytest.raises(AssertionError):selection_check(data,expected)


def test_grid_summary_preserves_nominal_n_and_counts_paired_seeds():
    from experiments.thermal_sweep_report import summarize
    data=pd.DataFrame([dict(n=n,contrast='Dyna(n)-Dyna(1)',effect=value) for n in [1,3,100] for value in [-.2,.1]])
    result=summarize(data,['n','contrast'],'effect')
    assert result.n.tolist()==[1,3,100] and result.paired_seeds.tolist()==[2,2,2]
    np.testing.assert_allclose(result['mean'],-.05)
    assert result.positive.tolist()==[1,1,1]
    ordinary=summarize(data,['contrast'],'effect')
    assert ordinary.n.tolist()==[6] and 'paired_seeds' not in ordinary
