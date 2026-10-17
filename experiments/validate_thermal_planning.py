"""Actual 2x2-run verification, including original cache and independent targets."""
import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
import time
from unittest.mock import patch
import joblib
import numpy as np
import pandas as pd
import torch
from .thermal_response import *
from . import thermal_response_run as base
from .thermal_planning import PRIOR,ARMS,NEW_ARMS,DENSE,rollout_plan,file_sha
from .validate_thermal_response import qa_check
from .validate_thermal_sweep import lineage,validate_cell as validate_cached_cell


def verify_chain(trace,source_range):
    """Rebuild each depth from saved pre-update Q/WM; independently check lineage."""
    p=trace['planning'];batch=trace['planning_batch'];hp=p['horizon'];b=len(p['origin_ids'])
    wm=make_world(0,[1.,1.]);wm.load_state_dict(p['WM_weights']);q=make_learner(0,read(base.CONFIG));q.online_model.load_state_dict(trace['Q_before']);q.target_model.load_state_dict(trace['target_weights'])
    seq=isinstance(batch,SequenceBatch)
    obs=batch.observation if seq else batch.observation[:,None];actions=batch.action if seq else batch.action[:,None]
    nxt=batch.next_observation if seq else batch.next_observation[:,None];rr=batch.reward if seq else batch.reward[:,None]
    valid=batch.valid if seq else torch.ones((b,1),dtype=torch.bool);term=batch.terminated if seq else batch.terminated[:,None];trunc=batch.truncated if seq else batch.truncated[:,None]
    h=batch.horizon.numpy() if seq else np.ones(b,int)
    np.testing.assert_array_equal(h,np.minimum(hp,240-p['episode_minute']))
    np.testing.assert_array_equal(p['actual_horizon'],h);np.testing.assert_array_equal(obs[:,0],p['origins']);np.testing.assert_array_equal(actions[:,0],p['first_actions'])
    assert not term.any();np.testing.assert_array_equal(valid,np.arange(hp)[None,:]<h[:,None])
    count=0;greedy_rows=0
    for j in range(hp):
        ids=np.flatnonzero(h>j)
        if not len(ids):continue
        if j:
            np.testing.assert_array_equal(obs[ids,j],nxt[ids,j-1])
            with torch.no_grad():greedy=q.online_model(obs[ids,j]).values.q[0].argmax(1)
            np.testing.assert_array_equal(actions[ids,j],greedy);greedy_rows+=len(ids)
        with torch.no_grad():pred=wm.predict(obs[ids,j],actions[ids,j])
        np.testing.assert_array_equal(nxt[ids,j],pred.next_observation);np.testing.assert_array_equal(rr[ids,j],pred.reward)
        expected_reward=-torch.maximum(torch.maximum(21.5-nxt[ids,j,0],nxt[ids,j,0]-22.5),torch.zeros(len(ids)))
        torch.testing.assert_close(rr[ids,j],expected_reward,atol=0,rtol=0)
        np.testing.assert_array_equal(trunc[ids,j],p['episode_minute'][ids]+j==239)
        raw=nxt[ids,j,:2].numpy();outside=((raw<source_range[0])|(raw>source_range[1])).any(1)
        receipt=p['depth_counts'][j];assert receipt['rows']==len(ids) and receipt['outside_source_range']==int(outside.sum()) and receipt['nonfinite']==0
        count+=len(ids)
    # Explicit independent Double-DQN chooser/evaluator, not learner._bootstrap.
    for branch in ['real','plan']:
        d=trace[branch];endpoint=torch.as_tensor(d['next_observation'])
        with torch.no_grad():
            selected=q.online_model(endpoint).values.q[0].argmax(1)
            independent=q.target_model(endpoint).values.q[0].gather(1,selected[:,None]).squeeze(1)
        np.testing.assert_array_equal(independent,d['next_value'])
    assert all(not x.requires_grad for x in [batch.observation,batch.next_observation,batch.reward])
    assert p['WM_SHA_before']==p['WM_SHA_after']==p['WM_SHA_after_Q']
    assert p['WM_gradient_SHA_before_Q']==p['WM_gradient_SHA_after_Q']
    assert p['Q_before_SHA']==p['Q_after_rollout_SHA']==tensor_sha(trace['Q_before'])
    assert p['target_before_SHA']==p['target_after_rollout_SHA']==tensor_sha(trace['target_weights'])
    with torch.no_grad():v=q.online_model(torch.as_tensor(p['origins'])).values.q[0].numpy()
    np.testing.assert_array_equal(trace['planning_Q_gap'],np.abs(v[:,1]-v[:,0]))
    return dict(independent_bootstrap_Q_forward_rows=4*b,independent_bootstrap_Q_forward_calls=4,model_forward_rows=count,model_forward_calls=int(max(h)),greedy_Q_rows=greedy_rows,greedy_Q_calls=int(max(h))-1,Q_gap_forward_rows=b,Q_gap_forward_calls=1,chain_origins=int((h>1).sum()),chain_links=int((h-1).sum()))


def verify_Hp1_cache(folder,seed,source_range):
    checks=[]
    for trace in joblib.load(Path(folder)/'actual_batch_QA.joblib'):
        p=trace['planning'];q=make_learner(seed,read(base.CONFIG));q.online_model.load_state_dict(trace['Q_before']);wm=make_world(seed,[1.,1.]);wm.load_state_dict(p['WM_weights'])
        # Existing actual trace records only the required factual origin/action.
        replay=SimpleReplay(pd.read_csv(Path(folder)/'interactions.csv.gz').minute.to_numpy(),trace['step'])
        f=TransitionBatch(torch.from_numpy(p['origins']),torch.from_numpy(p['actions']),torch.zeros(len(p['actions'])),torch.zeros_like(torch.from_numpy(p['origins'])),torch.zeros(len(p['actions']),dtype=torch.bool),torch.zeros(len(p['actions']),dtype=torch.bool))
        new,cost,_,_=rollout_plan(wm,q.online_model,f,p['origin_ids'],replay,source_range,1)
        old=trace['planning_batch']
        for name in ['observation','action','reward','next_observation','terminated','truncated']:torch.testing.assert_close(getattr(new,name),getattr(old,name),atol=0,rtol=0)
        checks.append(dict(step=trace['step'],rows=cost['model_transitions'],identical=True))
    return checks

class SimpleReplay:
    def __init__(self,minutes,step):
        self.capacity=20000;self.minute=np.zeros(20000,np.int16)
        ids=np.arange(max(0,step-20000),step);self.minute[ids%20000]=minutes[ids]


def validate_new(s,profile=False):
    cfg=read(base.CONFIG);f=Path(s['folder']);seed=s['seed'];response=s['response'];steps=s['step'];n=s['real_n'];hp=s['planning_horizon'];src=Path(s['source_root'])
    rows=pd.read_csv(f/'interactions.csv.gz');updates=pd.read_csv(f/'Q_updates.csv.gz');wm_updates=pd.read_csv(f/'WM_updates.csv.gz');init=read(f/'initialization.json');final=torch.load(f/'checkpoint_final.pt',weights_only=True);initial=torch.load(f/'checkpoint_0.pt',weights_only=True)
    assert s['status']=='complete' and steps==(4000 if profile else 60000) and len(rows)==steps
    expected=(steps-512)//4+1;wm_count=(steps-128)//4+1
    assert s['counts']['Q_Adam']==s['counts']['real_backward']==s['counts']['planning_backward']==expected
    assert len(updates)==expected and updates.step.tolist()==list(range(512,steps+1,4));assert updates.optimizer_step.tolist()==list(range(1,expected+1))
    assert s['counts']['WM_gradients']==len(wm_updates)==wm_count
    assert wm_updates.step.tolist()==list(range(128,steps+1,4)) and wm_updates.optimizer_step.tolist()==list(range(1,wm_count+1))
    assert (wm_updates.factual_min_id>=np.maximum(0,wm_updates.step-20000)).all() and (wm_updates.factual_max_id<wm_updates.step).all()
    assert s['target_sync_steps']==list(range(500,steps+1,500))
    assert rows.step.tolist()==list(range(1,steps+1)) and rows.minute.eq((rows.step-1)%240).all() and rows.episode.eq((rows.step-1)//240).all()
    assert not rows.terminated.any() and rows.truncated.eq(rows.minute.eq(239)).all()
    np.testing.assert_allclose(rows.epsilon,1-.95*np.minimum(1.,(rows.step-1)/12000),atol=1e-14,rtol=0)
    assert rows.loc[~rows.random_branch,'action'].eq(rows.loc[~rows.random_branch,'greedy_action']).all()
    obs=rows[['Ti','Tb','sin','cos']].to_numpy(np.float32);nxt=rows[['next_Ti','next_Tb','next_sin','next_cos']].to_numpy(np.float32)
    assert np.isfinite(obs).all() and np.isfinite(nxt).all()
    np.testing.assert_array_equal(obs[1:][~rows.truncated.to_numpy()[:-1]],nxt[:-1][~rows.truncated.to_numpy()[:-1]])
    _,_,ad,bd=matrices(RESPONSES[response],1.2)
    np.testing.assert_allclose(nxt[:,:2],obs[:,:2]@ad.T+np.stack([rows.action,15+2*obs[:,2]],1)@bd.T,atol=4e-6,rtol=1e-7)
    np.testing.assert_allclose(rows.reward,-np.maximum(np.maximum(21.5-nxt[:,0],nxt[:,0]-22.5),0),atol=2e-6,rtol=1e-6)
    assert init['Q_optimizer_empty'] and init['WM_optimizer_empty'] and init['replay_empty']
    assert init['Q_sha']==init['target_sha']==tensor_sha(torch.load(src/'Q_initial.pt',weights_only=True)['online'])
    selected=torch.load(src/'WM_pretrained.pt',weights_only=True)['weights'];assert init['WM_sha']==tensor_sha(initial['wm'])==tensor_sha(selected)
    assert tensor_sha(final['online'])==tensor_sha(final['target'])
    assert all(int(x['step'])==expected for x in final['optimizer']['state'].values())
    assert all(int(x['step'])==wm_count for x in final['wm_optimizer']['state'].values())
    wm=make_world(seed,read(src/'transform.json')['delta_scale']);wm.load_state_dict(final['wm'])
    l2=float(sum((p.detach()-selected[k]).double().square().sum() for k,p in wm.named_parameters()).sqrt());assert l2>0
    assert final['wm']['_extra_state']['training_steps']==selected['_extra_state']['training_steps']+wm_count
    torch.testing.assert_close(final['wm']['delta_scale'],selected['delta_scale'],atol=0,rtol=0)
    pc=s['planning_cost'];assert pc['rollout_origins']==pc['planning_targets']==expected*64
    assert pc['model_transitions']==s['counts']['imagined_transitions']==int(updates.mp_sum.sum())==sum(int(k)*v for k,v in s['plan_horizon_histogram'].items())
    assert pc['imagined_chain_origins']==s['imagined_chains']>0 and pc['imagined_chain_links']==pc['model_transitions']-pc['rollout_origins']>0
    assert s['planning_environment_queries']==s['counts']['nonfinite']==0
    assert sum(d['rows'] for d in s['depth_counts'])==pc['model_transitions']
    assert sum(d['outside_source_range'] for d in s['depth_counts'])==pc['raw_outside_source_range']==s['counts']['raw_outside_source_range']
    assert sum(s['horizon_histogram'].values())==expected*64 and sum(int(k)*v for k,v in s['horizon_histogram'].items())==int(updates.m_sum.sum())
    totals=Counter();traces=joblib.load(f/'actual_batch_QA.joblib')
    # These paths bypass the known np.bool scalar Transition.to_batch bug.
    from modular_rl.data import Transition
    with patch.object(Transition,'to_batch',side_effect=AssertionError('unexpected scalar conversion path')):
        for trace in traces:
            lineage(trace,rows);p=trace['planning'];np.testing.assert_array_equal(p['origins'],obs[p['origin_ids']]);np.testing.assert_array_equal(p['first_actions'],rows.action.to_numpy()[p['origin_ids']]);np.testing.assert_array_equal(p['episode_minute'],rows.minute.to_numpy()[p['origin_ids']])
            receipt=verify_chain(trace,np.asarray(read(src/'transform.json')['source_temperature_range']));totals.update(receipt)
            receipt=qa_check(trace,cfg);totals['autograd_evaluations']+=receipt['autograd_evaluations'];totals['manual_Q_forward_calls']+=3*receipt['autograd_evaluations'];totals['manual_Q_forward_rows']+=3*receipt['Q_input_rows']
    reload=[]
    if not profile:
        evaluation=pd.read_csv(f/'evaluation.csv');assert len(evaluation)==220 and evaluation.groupby(['evaluation','step']).size().eq(10).all();assert all(x['unchanged'] for x in s['evaluation_QA'])
        for t in DENSE:
            cp=torch.load(f/f'checkpoint_{t}.pt',weights_only=True);assert cp['step']==t and tensor_sha(cp['online'])==tensor_sha(cp['target'])
        assert s['environment_queries']==dict(target_training=60000,reference_evaluation=26400,new_evaluation=26400)
        q=make_learner(seed,cfg);q.online_model.load_state_dict(final['online'])
        for role,seeds in [('reference_evaluation',list(range(940001,940011))),('new_evaluation',list(range(980001,980011)))]:
            rr,_=evaluate(q.online_model,response,seeds,role='validator');a=evaluation[(evaluation.evaluation==role)&evaluation.step.eq(60000)].sort_values('eval_seed');b=pd.DataFrame(rr).sort_values('eval_seed')
            assert a.actions_sha256.tolist()==b.actions_sha256.tolist()
            for name in ['return_sum','reward_per_minute','band_fraction','Ti_MAE','ON_minutes','max_consecutive_ON']:np.testing.assert_allclose(a[name],b[name],atol=1e-10,rtol=1e-12)
            reload.append(role)
    return dict(warmup_trajectory_SHA=tensor_sha(rows[['Ti','Tb','sin','cos','action','reward','next_Ti','next_Tb','next_sin','next_cos']].iloc[:512].to_numpy()),seed=seed,response=response,arm=s['arm'],status='pass',steps=steps,Q_Adam=expected,WM_gradients=wm_count,WM_parameter_L2=l2,actual_trace_count=len(traces),actual_trace_diagnostics=dict(totals),checkpoint_reload=reload,planning_cost=pc)


def smoke(out):
    configure();out=Path(out);tick=time.perf_counter();q0=QUERY_COUNTS.copy();cfg=read(base.CONFIG)
    checks=[validate_new(s,True) for s in read(out/'profile_timing.json')['results']]
    cached=[]
    for arm in ['C','D']:
        f=base.source_folder(PRIOR/'confirmation',20261028,'long')/arm;source=f.parent;cached.append(dict(arm=arm,checks=verify_Hp1_cache(f,20261028,np.asarray(read(source/'transform.json')['source_temperature_range']))))
    result=dict(status='pass',actual_profile_cells=checks,actual_Hp1_cache_equivalence=cached,environment_queries=dict(QUERY_COUNTS-q0),wall_seconds=time.perf_counter()-tick,optimizer_steps=0)
    write(out/'smoke_validation.json',result);print({k:v for k,v in result.items() if k not in ['actual_profile_cells','actual_Hp1_cache_equivalence']},flush=True)


def validate(out):
    configure();out=Path(out);tick=time.perf_counter();q0=QUERY_COUNTS.copy();m=read(out/'manifest_frozen.json');assert file_sha(out/'manifest_frozen.json')==read(out/'manifest_sha256.json')['sha256']
    for p,h in m['source_sha256'].items():assert file_sha(ROOT/p)==h
    statuses=read(out/'run_status.json');original=read(PRIOR/'run_status.json');checks=[];cached_equiv=[]
    for s in statuses:
        if s['origin']=='new':
            if s['status']=='complete':checks.append(validate_new(s))
            continue
        old=ARMS[s['arm']][2];prior=next(x for x in original if x['phase']=='confirmation' and (x['seed'],x['response'],x['kind'])==(s['seed'],s['response'],old))
        check=validate_cached_cell(prior,PRIOR,read(base.CONFIG));check['arm']=s['arm'];checks.append(check)
        if s['planning_horizon']:cached_equiv.append(dict(seed=s['seed'],response=s['response'],arm=s['arm'],checks=verify_Hp1_cache(s['folder'],s['seed'],np.asarray(read(Path(s['source_root'])/'transform.json')['source_temperature_range']))))
        evaluation=pd.read_csv(Path(s['evaluation_dest'])/'new_evaluation.csv');assert len(evaluation)==110 and set(evaluation.eval_seed)==set(range(980001,980011))
        q=make_learner(s['seed'],read(base.CONFIG));q.online_model.load_state_dict(torch.load(Path(s['folder'])/'checkpoint_final.pt',weights_only=True)['online']);rr,_=evaluate(q.online_model,s['response'],list(range(980001,980011)),role='validator')
        a=evaluation[evaluation.step.eq(60000)].sort_values('eval_seed');b=pd.DataFrame(rr).sort_values('eval_seed');assert a.actions_sha256.tolist()==b.actions_sha256.tolist()
        for name in ['return_sum','reward_per_minute','band_fraction','Ti_MAE','ON_minutes','max_consecutive_ON']:np.testing.assert_allclose(a[name],b[name],atol=1e-10,rtol=1e-12)
        print(f'validated cached {s["seed"]} {s["response"]} {s["arm"]}',flush=True)
    assert pd.DataFrame(checks).groupby(['seed','response']).warmup_trajectory_SHA.nunique().eq(1).all()
    for seed in m['config']['seeds']:
        for response in ['long','short']:
            group=[x for x in statuses if (x['seed'],x['response'])==(seed,response)]
            starts={s['arm']:read(Path(s['folder'])/'initialization.json') for s in group if s['step']>0}
            for arm in starts:
                for key in ['Q_sha','target_sha','rng','initial_obs']:assert starts[arm][key]==starts['R1P1'][key]
                if arm not in ['DDQN1','DDQN10']:assert starts[arm]['WM_sha']==starts['R1P1']['WM_sha']
    for p in (out/'training').glob('seed_*/*/reuse_provenance.json'):
        reuse=read(p)
        for name,h in reuse['sha256'].items():assert file_sha(p.parent/name)==file_sha(Path(reuse['original'])/name)==h
    for s in read(out/'cache_provenance.json'):
        for p,h in s['checkpoint_sha256'].items():assert file_sha(p)==h
    protected=read(out/'protected_sha256.json');changed=[p for p,h in protected.items() if not Path(p).exists() or file_sha(p)!=h];assert not changed,changed
    c=read(out/'worker_completion.json');assert c['summed_worker_seconds']<=7200
    pd.DataFrame([{k:v for k,v in x.items() if not isinstance(v,(dict,list))} for x in checks]).to_csv(out/'actual_run_validation.csv',index=False)
    result=dict(status='pass',conditions=len(checks),checks=checks,Hp1_cache_equivalence=cached_equiv,protected_files=len(protected),changed_protected_files=changed,environment_queries=dict(QUERY_COUNTS-q0),optimizer_steps=0,wall_seconds=time.perf_counter()-tick,checked_at=now(),prior_failure_relevance=dict(numpy_bool='Transition.to_batch is not called; direct torch.from_numpy bool arrays are checked and all actual replay/planning masks feed target tests',MC_truncation='terminated-only TabularMCControlLearner is not used; thermal DDQN always terminatedFalse, TimeLimit actual final endpoint bootstrap tested',limits='does not repair the general framework scalar-conversion/MC control failures'))
    write(out/'validation.json',result);print({k:v for k,v in result.items() if k not in ['checks','Hp1_cache_equivalence']},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True,type=Path);p.add_argument('--smoke',action='store_true');a=p.parse_args();smoke(a.run) if a.smoke else validate(a.run)
