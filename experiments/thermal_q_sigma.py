"""Thermal Q(sigma)-CV / expected-endpoint double-network variant.

Frozen deterministic target pi; collected marginal mu is stored, never inferred
from current Q/epsilon. Non-greedy actions have c=0 for every sigma.
"""
import argparse,sys,platform,shutil,subprocess,time,json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import Counter
from copy import deepcopy
import joblib
import numpy as np
import pandas as pd
import torch
from .thermal_response import *
from . import thermal_response_run as base
from . import thermal_tree_backup as tb
from .thermal_sweep import DENSE,SOURCE_FILES,file_sha,wm_diagnostics
from .thermal_planning import copy_source,rollout_plan,RolloutNonFinite

PRIOR=ROOT/'runs/thermal_tree_backup/20261020_114451'
CONFIG=Path(__file__).with_name('thermal_q_sigma_config.json')
ARMS={'D':(10,1,None)}

class BehaviorReplay(ThermalReplay):
    """Same origin sampling/readiness; collection metadata does not affect RNG."""
    def __init__(self,capacity=20000):
        super().__init__(capacity)
        self.mu=np.zeros(capacity,np.float64)
        self.epsilon=np.zeros(capacity,np.float64)
        self.collected_greedy=np.zeros(capacity,np.int64)
    def add_behavior(self,obs,a,r,nxt,term,trunc,phase,episode,minute,epsilon,greedy):
        marginal=(1-epsilon)*int(a==greedy)+epsilon/2
        if not np.isfinite(marginal) or marginal<=0:raise ValueError('invalid collected behavior probability')
        slot=self.total%self.capacity
        super().add(obs,a,r,nxt,term,trunc,phase,episode,minute)
        self.mu[slot]=marginal;self.epsilon[slot]=epsilon;self.collected_greedy[slot]=greedy
        return marginal
    def sampled_mu(self,batch,ids):
        slots=(ids[:,None]+np.arange(batch.reward.shape[1]))%self.capacity
        # Padded slots never represent a transition or coefficient.
        return torch.from_numpy(np.where(batch.valid.numpy(),self.mu[slots],1.).copy())


def make_context(root,seed,response,kind,cfg,role):
    c=tb.make_context(root,seed,response,kind,cfg,role)
    c['replay']=BehaviorReplay(cfg['capacity'])
    return c


@torch.no_grad()
def cv_return(rewards,values,selected,pi,mu,terminated,valid,gamma,sigma):
    """Internal successor columns align with next-state columns0..n-2.

    pi/selected/mu have shape(B,n-1). Endpoint is expected V(s_m).
    No origin ratio, global product, ratio clipping or self-normalization.
    This tensor kernel also supports fixed stochastic pi for fixture tests.
    """
    if not 0<=sigma<=1:raise ValueError('sigma outside[0,1]')
    if not torch.isfinite(mu).all() or (mu<=0).any():raise ValueError('mu must be positive finite')
    rho=pi/mu;c=sigma*rho+(1-sigma)*pi
    b,n=rewards.shape;g=torch.zeros_like(rewards[:,0])
    for k in range(n-1,-1,-1):
        continuation=values[:,k]
        if k<n-1:
            continuation=continuation+torch.where(valid[:,k+1],c[:,k]*(g-selected[:,k]),torch.zeros_like(g))
        candidate=rewards[:,k]+gamma*continuation*(~terminated[:,k])
        g=torch.where(valid[:,k],candidate,g)
    if not torch.isfinite(g).all():raise FloatingPointError('nonfinite Q(sigma) target; no clipping/fallback')
    return g.detach(),rho,c


@torch.no_grad()
def sigma_target(learner,batch,mu,sigma=.5,details=False):
    b,n=batch.reward.shape
    online=learner.online_model(batch.next_observation.reshape(-1,4)).values.q[0].reshape(b,n,2)
    target=learner.target_model(batch.next_observation.reshape(-1,4)).values.q[0].reshape(b,n,2)
    greedy=online.argmax(-1);values=target.gather(-1,greedy[...,None]).squeeze(-1)
    pi=(batch.action[:,1:]==greedy[:,:-1]).to(batch.reward.dtype)
    selected=target[:,:-1].gather(-1,batch.action[:,1:,None]).squeeze(-1)
    # Stored mu remains float64 on disk/replay; arithmetic follows existing
    # float32 neural targets. Independent validator uses float64 throughout.
    target_mu=mu[:,1:].to(batch.reward.dtype)
    g,rho,c=cv_return(batch.reward,values,selected,pi,target_mu,batch.terminated,batch.valid,learner.target_generator.gamma,sigma)
    if not details:return g,None
    g0,_,_=cv_return(batch.reward,values,selected,pi,target_mu,batch.terminated,batch.valid,learner.target_generator.gamma,0.)
    # TD residual expansion provides an independent decomposition of return.
    # G0 = Q_target(s0,a0) + sum_k w_k delta_k.
    first=learner.target_model(batch.observation[:,0]).values.q[0].gather(-1,batch.action[:,0,None]).squeeze(-1)
    logged=torch.cat([first[:,None],selected],1)
    delta=batch.reward+learner.target_generator.gamma*values*(~batch.terminated)-logged
    w=torch.ones_like(batch.reward);wtb=torch.ones_like(w)
    for j in range(1,n):
        w[:,j]=w[:,j-1]*learner.target_generator.gamma*c[:,j-1]
        wtb[:,j]=wtb[:,j-1]*learner.target_generator.gamma*pi[:,j-1]
    w*=batch.valid;wtb*=batch.valid
    mismatch=(pi==0)&batch.valid[:,1:]
    positions=torch.arange(1,n).expand(b,-1)
    first_zero=torch.where(mismatch,positions,n).amin(1) if n>1 else batch.horizon.clone()
    ell=torch.minimum(first_zero,batch.horizon)
    data=dict(values=values.numpy(),greedy=greedy.numpy(),online=online.numpy(),target_Q=target.numpy(),pi=pi.numpy(),mu=mu.numpy(),rho=rho.numpy(),c=c.numpy(),weights=w.numpy(),TB_weights=wtb.numpy(),delta=delta.numpy(),contribution=(w*delta).numpy(),TB_contribution=(wtb*delta).numpy(),Q_target_origin=first.numpy(),sigma0=g0.numpy(),m=batch.horizon.numpy(),ell=ell.numpy(),first_zero=torch.where(first_zero<batch.horizon,first_zero,-1).numpy())
    np.testing.assert_allclose(first.numpy()+(w*delta).sum(1).numpy(),g.numpy(),atol=5e-5,rtol=5e-6)
    return g,data


def sigma_loss(learner,batch,mu,keep=False):
    pred=learner.online_model(batch.observation[:,0]).values.q[0].gather(1,batch.action[:,0,None]).squeeze(1)
    target,data=sigma_target(learner,batch,mu,.5,keep)
    loss=learner.update_rule.compute(pred,target).loss
    return loss,dict(target=target.numpy(),prediction=pred.detach().numpy(),**data) if keep else None


def sigma_update(learner,real,plan,mu,keep=False):
    opt=learner.optimizer;opt.zero_grad(set_to_none=True)
    loss,rt=sigma_loss(learner,real,mu,keep);loss.backward()
    gr=torch.cat([p.grad.flatten().clone() for p in learner.online_model.parameters()]) if keep else None
    pl,pt=loss_details(learner,plan);pl.backward()
    total=torch.cat([p.grad.flatten().clone() for p in learner.online_model.parameters()]) if keep else None
    norm=torch.nn.utils.clip_grad_norm_(learner.online_model.parameters(),10.)
    if not torch.isfinite(norm):raise FloatingPointError('nonfinite Q gradient; no cap/fallback')
    opt.step()
    row=dict(real_loss=float(loss.detach()),plan_loss=float(pl.detach()),grad_norm_before=float(norm),optimizer_step=int(next(iter(opt.state.values()))['step']),clip_active=bool(norm>10))
    trace=dict(real=rt,plan=pt,real_gradient=gr.numpy(),total_gradient=total.numpy()) if keep else None
    return row,trace


def sigma_diagnostics(trace,batch,ids,replay,step):
    d=trace['real'];gr=trace['real_gradient'];gp=trace['total_gradient']-gr;nr=np.linalg.norm(gr);np_=np.linalg.norm(gp);rows=[]
    for i,origin in enumerate(ids):
        for k in range(int(d['m'][i])):
            rows.append(dict(step=step,origin_id=int(origin),action=int(batch.action[i,0]),depth=k,m=int(d['m'][i]),ell=int(d['ell'][i]),first_zero=int(d['first_zero'][i]),TB_first_zero=int(d['first_zero'][i]),age=int(replay.total-1-origin),mu=float(d['mu'][i,k]),pi=np.nan if k==0 else float(d['pi'][i,k-1]),rho=np.nan if k==0 else float(d['rho'][i,k-1]),c=np.nan if k==0 else float(d['c'][i,k-1]),weight=float(d['weights'][i,k]),TB_weight=float(d['TB_weights'][i,k]),delta=float(d['delta'][i,k]),contribution=float(d['contribution'][i,k]),TB_contribution=float(d['TB_contribution'][i,k]),sigma_target=float(d['target'][i]),TB_target=float(d['sigma0'][i]),target_difference=float(d['target'][i]-d['sigma0'][i]),current_mismatch=False if k==0 else not bool(d['pi'][i,k-1]),Q_target_disagreement=float(np.abs(d['online'][i,k]-d['target_Q'][i,k]).mean()),TD_error=float(d['target'][i]-d['prediction'][i]),real_gradient_norm=float(nr),planning_gradient_norm=float(np_),gradient_cosine=float(np.dot(gr,gp)/(nr*np_)) if nr*np_ else None,clip_active=bool(np.linalg.norm(trace['total_gradient'])>10)))
    return rows


def scalar_reference(batch,online,target,gamma,mu,sigma=.5):
    """Float64 scalar recursion, independent of the tensor production kernel."""
    b,n=batch.reward.shape
    with torch.no_grad():
        oq=online(batch.next_observation.reshape(-1,4)).values.q[0].numpy().reshape(b,n,2).astype(np.float64)
        tq=target(batch.next_observation.reshape(-1,4)).values.q[0].numpy().reshape(b,n,2).astype(np.float64)
    result=[]
    for i,m in enumerate(batch.horizon.tolist()):
        greedy=oq[i].argmax(1);v=tq[i,np.arange(n),greedy]
        g=float(batch.reward[i,m-1])+gamma*(not bool(batch.terminated[i,m-1]))*v[m-1]
        for k in range(m-2,-1,-1):
            a=int(batch.action[i,k+1]);p=float(a==greedy[k]);ratio=p/float(mu[i,k+1]);coef=sigma*ratio+(1-sigma)*p
            g=float(batch.reward[i,k])+gamma*(not bool(batch.terminated[i,k]))*(v[k]+coef*(g-tq[i,k,a]))
        result.append(g)
    return np.array(result)


def validate_trace(sample,cfg):
    q=make_learner(0,cfg);q.online_model.load_state_dict(sample['Q_before']);q.target_model.load_state_dict(sample['target_weights'])
    b=sample['real_batch'];mu=sample['mu'];expected=scalar_reference(b,q.online_model,q.target_model,cfg['gamma'],mu)
    np.testing.assert_allclose(expected,sample['real']['target'],atol=5e-5,rtol=5e-6)
    # Reuse the already independent manual Adam/gradient validator with a
    # separately computed scalar reference, never by changing cached files.
    return validate_gradient_Adam(sample,cfg,expected)

def validate_gradient_Adam(sample,cfg,expected):
    q=make_learner(0,cfg);q.online_model.load_state_dict(sample['Q_before']);q.target_model.load_state_dict(sample['target_weights']);q.optimizer.load_state_dict(sample['optimizer_before'])
    b=sample['real_batch']
    np.testing.assert_allclose(expected,sample['real']['target'],atol=5e-5,rtol=5e-6)
    pred=q.online_model(b.observation[:,0]).values.q[0].gather(1,b.action[:,0,None]).squeeze(1)
    loss=q.update_rule.compute(pred,torch.as_tensor(expected,dtype=pred.dtype)).loss
    gr=torch.cat([g.flatten() for g in torch.autograd.grad(loss,list(q.online_model.parameters()))])
    loss,_=loss_details(q,sample['planning_batch'])
    gp=torch.cat([g.flatten() for g in torch.autograd.grad(loss,list(q.online_model.parameters()))])
    torch.testing.assert_close(gr,torch.from_numpy(sample['real_gradient']),atol=3e-6,rtol=5e-4)
    total=gr+gp;torch.testing.assert_close(total,torch.from_numpy(sample['total_gradient']),atol=3e-6,rtol=5e-4)
    # Use recorded production gradient after separately validating its target and
    # gradient. This isolates Adam rounding from scalar-reference summation.
    total=torch.from_numpy(sample['total_gradient']);clipped=total*min(1.,10/(float(total.norm())+1e-6))
    before=sample['optimizer_before'];after=sample['optimizer_after'];group=before['param_groups'][0];b1,b2=group['betas'];offset=0
    for idx,(name,p) in zip(group['params'],q.online_model.named_parameters()):
        g=clipped[offset:offset+p.numel()].reshape(p.shape);offset+=p.numel();old=before['state'].get(idx,{})
        step=int(old.get('step',0))+1;ma=old.get('exp_avg',torch.zeros_like(p))*b1+g*(1-b1);va=old.get('exp_avg_sq',torch.zeros_like(p))*b2+g.square()*(1-b2)
        state=after['state'][idx];assert int(state['step'])==step
        torch.testing.assert_close(state['exp_avg'],ma,atol=2e-6,rtol=3e-5);torch.testing.assert_close(state['exp_avg_sq'],va,atol=1e-7,rtol=3e-5)
        updated=p.detach()-group['lr']/(1-b1**step)*ma/(va.sqrt()/np.sqrt(1-b2**step)+group['eps'])
        torch.testing.assert_close(sample['Q_after'][name],updated,atol=4e-6,rtol=3e-5)
    assert offset==len(total)
    p=sample['planning'];assert p['WM_SHA_before']==p['WM_SHA_after_Q']
    assert p['WM_gradient_SHA_before_Q']==p['WM_gradient_SHA_after_Q']
    return dict(rows=len(b.action),max_target_error=float(np.max(np.abs(expected-sample['real']['target']))),manual_Adam=True)


def fixed_probe(q,wm,probe,step):
    """First64 complete n10 saved factual origins; never applied to Adam."""
    assert (probe['policy'][:73]=='random').all()
    x=torch.from_numpy(probe['observation'][:64]);a=torch.from_numpy(probe['action'][:64])
    with torch.no_grad():
        gap=q.online_model(x).values.q[0];prediction=wm.predict(x,a)
    factual=TransitionBatch(x,a,torch.from_numpy(probe['reward'][:64]),torch.from_numpy(probe['next_observation'][:64]),torch.from_numpy(probe['terminated'][:64]),torch.from_numpy(probe['truncated'][:64]))
    imagined=TransitionBatch(x,a,prediction.reward,prediction.next_observation,torch.zeros(64,dtype=torch.bool),factual.truncated)
    grads=[]
    slots=np.arange(64)[:,None]+np.arange(10)
    assert not probe['truncated'][slots[:,:-1]].any()
    sequence=SequenceBatch(*(torch.from_numpy(probe[key][slots].copy()) for key in ['observation','action','reward','next_observation','terminated','truncated']),torch.ones(64,10,dtype=torch.bool),torch.full((64,),10,dtype=torch.long))
    for label,batch in [('real',sequence),('plan',imagined)]:
        loss,_=sigma_loss(q,batch,torch.full((64,10),.5,dtype=torch.float64)) if label=='real' else loss_details(q,batch)
        grads.append(torch.cat([g.flatten() for g in torch.autograd.grad(loss,list(q.online_model.parameters()))]).numpy())
    nr=np.linalg.norm(grads[0]);np_=np.linalg.norm(grads[1])
    return dict(step=step,Q_ON_minus_OFF=float((gap[:,1]-gap[:,0]).mean()),real_sigma_probe_gradient=float(nr),planning_TD1_probe_gradient=float(np_),cosine=float(np.dot(*grads)/(nr*np_)) if nr*np_ else None,probe='fixed first64 factual complete10-step origins; sigma-CV real(mu=.5 random probe) + independent modelTD1 planning gradients; no optimizer')

def train_cell(root,seed,response,arm,cfg,remaining,steps=60000,profile=False,interrupt_at=None):
    """Resume a cell without changing roles/RNG or redoing recorded evaluations."""
    real_n,hp,_=ARMS[arm];folder=base.source_folder(root,seed,response)/arm;folder.mkdir(parents=True,exist_ok=True)
    status_path=folder/'status.json'
    if status_path.exists() and read(status_path)['status'] in ['complete','failed']:return read(status_path)
    if interrupt_at is not None and not profile:raise ValueError('controlled smoke interruption is profile-only')
    tick=time.perf_counter();q0=QUERY_COUNTS.copy();resume=folder/'resume.joblib'
    c=joblib.load(resume) if resume.exists() else make_context(root,seed,response,'D',cfg,'profile' if profile else 'target_training')
    if 'plan_hist' not in c:
        c.update(plan_hist=Counter(),depth_counts=Counter(),plan_cost=Counter(),previous_wall=0.,previous_queries=Counter(),resume_count=0)
    else:c['resume_count']+=1
    torch.set_rng_state(c['torch_rng']);initial_step=c['step'];q=c['learner'];wm=c['wm'];src=base.source_folder(root,seed,response)
    source=dict(np.load(src/'source.npz'));val=np.load(src/'source_split.npz')['validation'];probe=dict(np.load(src/'target_probe.npz'))
    c0=folder/'checkpoint_0.pt';w0=torch.load(c0,weights_only=True)['wm'] if c0.exists() else deepcopy(wm.state_dict())
    checkpoints=[] if profile else DENSE;diagnostic_steps={512,*[max(512,4*((t+3)//4)) for t in DENSE if t>0]}
    status='complete';reason=None;warm_tick=None
    c.setdefault('fixed_probes',[])
    c.setdefault('cost_seconds',Counter())
    if initial_step==0:c['fixed_probes'].append(fixed_probe(q,wm,probe,0))
    def assess():
        assess_tick=time.perf_counter()
        for role,seeds in [('new_evaluation',list(range(980001,980011)))]:
            before=base.fingerprint(c);eval_tick=time.perf_counter();rows,curves=evaluate(q.online_model,response,seeds,role=role,curves=c['step']==steps);c['cost_seconds']['evaluation']+=time.perf_counter()-eval_tick
            assert before==base.fingerprint(c)
            for r in rows:r.update(seed=seed,response=response,arm=arm,real_n=real_n,planning_horizon=hp,step=c['step'],evaluation=role)
            for r in curves:r.update(seed=seed,response=response,arm=arm,step=c['step'],evaluation=role)
            c['evaluations']+=rows;c['evaluation_curves']+=curves;c['evaluation_QA'].append(dict(step=c['step'],role=role,unchanged=True,fingerprint=before))
        before=base.fingerprint(c)
        c['wm_metrics']+=world_metrics(wm,source,val,'source_validation',c['step'])+world_metrics(wm,probe,np.ones(len(probe['action']),bool),'target_probe',c['step'])
        c['WM_diagnostics'].append(wm_diagnostics(wm,c['wm_opt'],w0,c['step']));assert before==base.fingerprint(c)
        c['cost_seconds']['assessment_including_evaluation']+=time.perf_counter()-assess_tick
    if initial_step==0 and not c0.exists():
        base.checkpoint(folder,c,0)
        write(folder/'initialization.json',dict(Q_sha=tensor_sha(q.online_model.state_dict()),target_sha=tensor_sha(q.target_model.state_dict()),WM_sha=tensor_sha(w0),Q_optimizer_empty=not q.optimizer.state,WM_optimizer_empty=not c['wm_opt'].state,replay_empty=len(c['replay'])==0,initial_obs=c['obs'].tolist(),rng={k:v.bit_generator.state for k,v in c['rng'].items()},real_n=real_n,planning_horizon=hp))
        if not profile:assess()
    for t in range(initial_step+1,steps+1):
        if time.perf_counter()-tick>remaining-15:status='partial';reason='worker_cap';break
        obs=c['obs'];eps=1-.95*min(1.,(t-1)/12000)
        with torch.no_grad():values=q.online_model(obs).values.q[0].numpy()
        random=bool(c['rng']['behavior'].random()<eps);a=int(c['rng']['behavior'].integers(2)) if random else int(values.argmax())
        # Prequential error uses the factual logged action, as in the preserved runner.
        with torch.no_grad():pred=wm.predict(obs[None,:],np.array([a])).next_observation[0,:2].numpy()
        nxt,r,term,trunc,_=c['env'].step(a);mu_collect=c['replay'].add_behavior(obs,a,r,nxt,term,trunc,0,c['episode'],c['minute'],eps,int(values.argmax()))
        c['interactions'].append(dict(step=t,episode=c['episode'],minute=c['minute'],Ti=float(obs[0]),Tb=float(obs[1]),sin=float(obs[2]),cos=float(obs[3]),action=a,reward=r,next_Ti=float(nxt[0]),next_Tb=float(nxt[1]),next_sin=float(nxt[2]),next_cos=float(nxt[3]),terminated=term,truncated=trunc,epsilon=eps,mu_collect=mu_collect,random_branch=random,greedy_action=int(values.argmax()),prequential_Ti_error=float(abs(pred[0]-nxt[0])),prequential_Tb_error=float(abs(pred[1]-nxt[1]))))
        if len(c['replay'])>=128 and t%4==0:
            batch,wids=c['replay'].sample(c['rng']['wm'],128);loss=wm.learn_delta(batch,c['wm_opt']);c['counts']['WM_gradients']+=1
            c['wm_updates'].append(dict(step=t,loss=loss,optimizer_step=int(next(iter(c['wm_opt'].state.values()))['step']),factual_min_id=int(wids.min()),factual_max_id=int(wids.max())))
        failure=False
        if t>=512 and t%4==0:
            batch,ids=c['replay'].sample(c['rng']['real'],64,real_n);factual,pids=c['replay'].sample(c['rng']['plan'],64);keep=t in diagnostic_steps
            if keep:
                before=deepcopy(q.online_model.state_dict());target=deepcopy(q.target_model.state_dict());opt_before=deepcopy(q.optimizer.state_dict());wm_before=deepcopy(wm.state_dict());wm_sha=tensor_sha(wm_before);wm_grad_sha=tensor_sha([p.grad for p in wm.parameters()])
            try:plan,pcost,depth,pqa=rollout_plan(wm,q.online_model,factual,pids,c['replay'],c['source_range'],hp,keep)
            except RolloutNonFinite as error:
                status='failed';reason=str(error);failure=True;c['counts']['nonfinite']+=error.counts.get('nonfinite',1);c['plan_cost'].update(error.counts);c['counts']['imagined_transitions']+=error.counts.get('model_transitions',0)
                joblib.dump(dict(step=t,depth=error.depth,raw=error.raw,WM=wm.state_dict(),Q=q.online_model.state_dict(),origins=pids,counts=error.counts,depth_counts=error.depth_counts),folder/'nonfinite_failure.joblib',compress=3)
            if not failure:
                c['plan_cost'].update(pcost);c['counts']['raw_outside_source_range']+=pcost['raw_outside_source_range'];c['counts']['imagined_transitions']+=pcost['model_transitions']
                for d in depth:
                    for field in ['rows','outside_source_range','nonfinite']:c['depth_counts'][d['depth'],field]+=d[field]
                if keep:
                    assert wm_sha==tensor_sha(wm.state_dict()) and tensor_sha(before)==tensor_sha(q.online_model.state_dict()) and tensor_sha(target)==tensor_sha(q.target_model.state_dict())
                    with torch.no_grad():qvalues=q.online_model(factual.observation).values.q[0].numpy()
                    qgap=np.abs(qvalues[:,1]-qvalues[:,0]);pqa.update(WM_weights=wm_before,WM_SHA_before=wm_sha,WM_SHA_after=tensor_sha(wm.state_dict()),Q_before_SHA=tensor_sha(before),Q_after_rollout_SHA=tensor_sha(q.online_model.state_dict()),target_before_SHA=tensor_sha(target),target_after_rollout_SHA=tensor_sha(q.target_model.state_dict()))
                mu=c['replay'].sampled_mu(batch,ids)
                update,trace=sigma_update(q,batch,plan,mu,keep)
                c['counts']['Q_Adam']+=1;c['counts']['real_backward']+=1;c['counts']['planning_backward']+=1
                m=batch.horizon.numpy() if isinstance(batch,SequenceBatch) else np.ones(64,int);mp=plan.horizon.numpy() if isinstance(plan,SequenceBatch) else np.ones(64,int)
                c['horizon_hist'].update(m.tolist());c['plan_hist'].update(mp.tolist());c['sampled_reward_terms']+=int(m.sum())
                c['updates'].append(dict(step=t,real_n=real_n,planning_horizon=hp,m_sum=int(m.sum()),mp_sum=int(mp.sum()),full_plan_rows=int((mp==hp).sum()),**update))
                if keep:
                    assert wm_sha==tensor_sha(wm.state_dict()) and wm_grad_sha==tensor_sha([p.grad for p in wm.parameters()])
                    pqa.update(WM_SHA_after_Q=tensor_sha(wm.state_dict()),WM_gradient_SHA_before_Q=wm_grad_sha,WM_gradient_SHA_after_Q=tensor_sha([p.grad for p in wm.parameters()]))
                    trace.update(step=t,Q_before=before,Q_after=deepcopy(q.online_model.state_dict()),target_weights=target,optimizer_before=opt_before,optimizer_after=deepcopy(q.optimizer.state_dict()),real_ids=ids,mu=mu.clone(),real_batch=batch,planning_batch=plan,planning=pqa,planning_Q_gap=qgap)
                    c['qa'].append(trace);
                    if t in {512,30000,60000}:c['fixed_probes'].append(fixed_probe(q,wm,probe,t))
                    c['diagnostics'].extend(sigma_diagnostics(trace,batch,ids,c['replay'],t))
        if t%500==0:q.sync_target();c['sync_steps'].append(t)
        c['step']=t;c['obs']=nxt;c['minute']+=1
        if term or trunc:
            assert not term and c['minute']==240
            c['episode']+=1;c['minute']=0;c['obs'],_=c['env'].reset(seed=seed+20000+c['episode'])
        if t==1000:warm_tick=time.perf_counter()
        if failure:break
        if not profile and t in checkpoints:base.checkpoint(folder,c,t);assess()
        if interrupt_at is not None and t==interrupt_at:status='partial';reason='controlled_profile_resume_test';break
        if not profile and (t%15000==0 or t in checkpoints):
            c['torch_rng']=torch.get_rng_state().clone();joblib.dump(c,resume,compress=3);base.log(f'{seed} {response} {arm} {t}/{steps}, wall {time.perf_counter()-tick:.1f}s')
    base.checkpoint(folder,c,'final');c['torch_rng']=torch.get_rng_state().clone()
    elapsed=time.perf_counter()-tick;new_queries=QUERY_COUNTS-q0;c['previous_wall']+=elapsed;c['previous_queries'].update(new_queries)
    joblib.dump(c,resume,compress=3)
    for key,name in [('interactions','interactions.csv.gz'),('updates','Q_updates.csv.gz'),('wm_updates','WM_updates.csv.gz'),('evaluations','evaluation.csv'),('evaluation_curves','final_evaluation_curves.csv'),('wm_metrics','WM_metrics.csv'),('diagnostics','batch_diagnostics.csv'),('fixed_probes','fixed_probes.csv'),('WM_diagnostics','WM_diagnostics.csv')]:pd.DataFrame(c[key]).to_csv(folder/name,index=False)
    joblib.dump(c['qa'],folder/'actual_batch_QA.joblib',compress=3)
    result=dict(status=status,reason=reason,seed=seed,response=response,arm=arm,kind='Q(sigma)-CV_expected_endpoint_double_network',real_n=real_n,n=real_n,planning_horizon=hp,step=c['step'],planned_steps=steps,new_interactions=c['step'],counts=c['counts'],planning_cost=dict(c['plan_cost']),plan_horizon_histogram=dict(c['plan_hist']),horizon_histogram=dict(c['horizon_hist']),sampled_reward_terms=c['sampled_reward_terms'],depth_counts=[dict(depth=d,**{k:c['depth_counts'][d,k] for k in ['rows','outside_source_range','nonfinite']}) for d in range(1,hp+1)],WM_start_sha=tensor_sha(w0),WM_final_sha=tensor_sha(wm.state_dict()),target_sync_steps=c['sync_steps'],evaluation_QA=c['evaluation_QA'],worker_wall_seconds=c['previous_wall'],last_invocation_seconds=elapsed,profile_update_region_seconds=None if warm_tick is None else time.perf_counter()-warm_tick,profile_update_region_steps=c['step']-1000 if warm_tick else None,environment_queries=dict(c['previous_queries']),source_root=str(src),folder=str(folder),origin='new',resume_count=c['resume_count'],cost_seconds=dict(c['cost_seconds']),diagnostic_rule=sorted(diagnostic_steps),planning_environment_queries=0,imagined_chains=c['plan_cost']['imagined_chain_origins'])
    result['full_invocation_seconds']=time.perf_counter()-tick
    write(status_path,result);return result



def prepare():
    configure();tick=time.perf_counter();cfg=read(CONFIG)
    out=ROOT/'runs/thermal_q_sigma'/datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True)
    paths=set(tb.protected_paths())
    paths.update(p for p in PRIOR.rglob('*') if p.is_file())
    paths.update(p for p in (ROOT/'experiments').glob('*thermal_tree_backup*') if p.is_file())
    paths={p for p in paths if p.is_file() and 'thermal_q_sigma' not in p.name}
    write(out/'protected_sha256.json',{str(p):file_sha(p) for p in sorted(paths)})
    write(out/'config.json',cfg)
    versions={n:__import__(n).__version__ for n in ['torch','numpy','gymnasium','scipy','pandas','joblib']}
    prior=read(PRIOR/'manifest_frozen.json');source_checks={p:file_sha(ROOT/p)==h for p,h in prior['source_sha256'].items()}
    assert all(source_checks.values()),source_checks
    assert all(versions[n]==v for n,v in prior['versions'].items())
    statuses=[];provenance=[];sigma0=[];q=make_learner(0,read(base.CONFIG))
    oldprovenance=read(PRIOR/'cache_provenance.json')
    for s in read(PRIOR/'run_status.json'):
        f=Path(s['folder']);init=read(f/'initialization.json');sf=f.parent
        checks=dict(source_hashes=all(source_checks.values()),dependencies=versions==prior['versions'],complete=s['status'] in ['complete','cached_complete'] and s['step']==60000)
        q0=torch.load(sf/'Q_initial.pt',weights_only=True);w0=torch.load(sf/'WM_pretrained.pt',weights_only=True)['weights']
        ctx=base.context(PRIOR/'training',s['seed'],s['response'],'C',read(base.CONFIG),'cache_no_step')
        checks.update(cold_Q=init['Q_sha']==init['target_sha']==tensor_sha(q0['online'])==tensor_sha(ctx['learner'].online_model.state_dict()),empty=init['Q_optimizer_empty'] and init['WM_optimizer_empty'] and init['replay_empty'],source_WM=init['WM_sha']==tensor_sha(w0)==tensor_sha(ctx['wm'].state_dict()),RNG=init['rng']=={k:v.bit_generator.state for k,v in ctx['rng'].items()},reset=init['initial_obs']==ctx['obs'].tolist())
        evfile=Path(s.get('evaluation_file',f/'evaluation.csv'));ev=pd.read_csv(evfile)
        checks['cohort']=sorted(ev.step.unique())==DENSE and set(ev.eval_seed)==set(cfg['evaluation_seeds']) and ev.groupby('step').size().eq(10).all()
        if s['arm'] in ['A','B']:
            prov=next(x for x in oldprovenance if all(x[k]==s[k] for k in ['seed','response','arm']))
            checks['prior_cache_checks']=all(prov['checks'].values())
            checks['prior_cache_SHA']=all(file_sha(p)==h for p,h in prov['sha256'].items())
        else:
            checks['sync']=s['target_sync_steps']==list(range(500,60001,500))
            for trace in joblib.load(f/'actual_batch_QA.joblib'):
                q.online_model.load_state_dict(trace['Q_before']);q.target_model.load_state_dict(trace['target_weights']);b=trace['real_batch']
                g,_=sigma_target(q,b,torch.ones_like(b.reward,dtype=torch.float64),0.)
                t,_=tb.tree_target(q,b)
                np.testing.assert_allclose(g,t,atol=5e-5,rtol=5e-6);np.testing.assert_allclose(g,trace['real']['target'],atol=5e-5,rtol=5e-6)
                sigma0.append(dict(seed=s['seed'],response=s['response'],step=trace['step'],rows=len(g),max_error=float((g-t).abs().max())))
            checks['sigma0_actual_C']=True
        updates=pd.read_csv(f/'Q_updates.csv.gz');rows=pd.read_csv(f/'interactions.csv.gz')
        checks.update(schedule=updates.step.tolist()==list(range(512,60001,4)),epsilon=bool(np.allclose(rows.epsilon,1-.95*np.minimum(1.,(rows.step-1)/12000),atol=1e-14,rtol=0)))
        files=[f/'status.json',f/'initialization.json',evfile,*[f/f'checkpoint_{t}.pt' for t in DENSE]]
        ok=all(checks.values());state=dict(seed=s['seed'],response=s['response'],arm=s['arm'],status='cached_complete' if ok else 'blocked',reason=None if ok else str([k for k,v in checks.items() if not v]),origin='cached',step=60000 if ok else 0,folder=str(f),evaluation_file=str(evfile),counts=s['counts'])
        statuses.append(state);provenance.append(dict(**state,checks=checks,sha256={str(p):file_sha(p) for p in files}))
    for seed in cfg['seeds']:
        for response in cfg['responses']:
            dest=base.source_folder(out/'training',seed,response);copy_source(dest,base.source_folder(PRIOR/'training',seed,response))
            statuses.append(dict(seed=seed,response=response,arm='D',status='not_run',step=0,origin='new',folder=str(dest/'D')))
    write(out/'cache_provenance.json',provenance);write(out/'sigma0_actual_C.json',sigma0)
    pd.DataFrame([{**{k:x[k] for k in ['seed','response','arm','status']},**x['checks']} for x in provenance]).to_csv(out/'cache_equivalence.csv',index=False)
    shutil.copy2(PRIOR/'source_information_budget.json',out/'source_information_budget.json')
    shutil.copy2('/private/tmp/thermal_qsigma_work/literature_provenance.json',out/'literature_provenance.json')
    shutil.copy2(ROOT/'experiments/THERMAL_Q_SIGMA.md',out/'protocol_before_fit.md')
    write(out/'run_status.json',statuses)
    science=[Path(__file__),CONFIG,ROOT/'experiments/THERMAL_Q_SIGMA.md',*[ROOT/p for p in prior['source_sha256']]]
    science=list(dict.fromkeys(science))
    for p in science:
        dest=out/'source_frozen'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    manifest=dict(created=now(),base_HEAD=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),python=sys.executable,python_version=sys.version,versions=versions,source_checks=source_checks,source_sha256={str(p.relative_to(ROOT)):file_sha(p) for p in science},config=cfg,base_config=read(base.CONFIG),primary=cfg['primary'],secondary=cfg['secondary'],structural_fact=cfg['structural_fact'],literature_sha256=file_sha(out/'literature_provenance.json'),post_hoc_exploratory=True,long_fit_limit=6,no_new_source_or_pretraining=True)
    write(out/'manifest_frozen.json',manifest);write(out/'manifest_sha256.json',dict(sha256=file_sha(out/'manifest_frozen.json')))
    write(out/'prepare_cost.json',dict(seconds=time.perf_counter()-tick,environment_queries=dict(QUERY_COUNTS),created=now()))
    print(out,flush=True);return out


def profile(out):
    configure();out=Path(out);cfg=read(out/'config.json');seed=cfg['profile_seed']
    copy_source(base.source_folder(out/'profile',seed,'long'),base.source_folder(out/'training',cfg['seeds'][0],'long'))
    tick=time.perf_counter();s=train_cell(out/'profile',seed,'long','D',read(base.CONFIG),7200,steps=cfg['profile_steps'],profile=True);wall=time.perf_counter()-tick
    vt=time.perf_counter();checks=[validate_trace(t,read(base.CONFIG)) for t in joblib.load(Path(s['folder'])/'actual_batch_QA.joblib')]
    assert s['step']==4000 and s['counts']['Q_Adam']>100
    estimate=1.3*s['profile_update_region_seconds']/s['profile_update_region_steps']*6*60000+6*45
    receipt=dict(status='pass' if estimate+wall<7200 else 'blocked',profile=s,profile_outer_seconds=wall,validator_seconds=time.perf_counter()-vt,validator=checks,estimated_fit_seconds=estimate,estimated_profile_plus_fit=estimate+wall,cap=7200,selection='Timing only; no evaluation or selection; fresh main initializations; fixed sigma/seeds/steps',created=now())
    receipt['profile']['full_invocation_seconds']=wall
    write(out/'profile_timing.json',receipt);print({k:v for k,v in receipt.items() if k not in ['profile','validator']},flush=True)


def worker(out):
    configure();out=Path(out);m=read(out/'manifest_frozen.json')
    assert file_sha(out/'manifest_frozen.json')==read(out/'manifest_sha256.json')['sha256']
    for p,h in m['source_sha256'].items():assert file_sha(ROOT/p)==h,p
    assert read(out/'profile_timing.json')['status']=='pass'
    ledger=read(out/'worker_receipts.json') if (out/'worker_receipts.json').exists() else []
    assert not any(r['status']=='active' for r in ledger),'Account interrupted phase before restarting worker'
    statuses=read(out/'run_status.json');profile_seconds=read(out/'profile_timing.json')['profile']['full_invocation_seconds']
    def remaining():return 7200-profile_seconds-sum(r.get('seconds',0.) for r in ledger)
    for i,s in enumerate(statuses):
        if s['origin']!='new' or s['status'] in ['complete','failed']:continue
        if remaining()<30:break
        tick=time.perf_counter();r=dict(seed=s['seed'],response=s['response'],started=now(),status='active');ledger.append(r);write(out/'worker_receipts.json',ledger)
        try:
            result=train_cell(out/'training',s['seed'],s['response'],'D',read(base.CONFIG),remaining())
            statuses[i]=result;write(out/'run_status.json',statuses);r['status']=result['status']
        except Exception as e:r['status']='failed';r['error']=repr(e);raise
        finally:r['seconds']=time.perf_counter()-tick;r['finished']=now();write(out/'worker_receipts.json',ledger)
        if result['status']=='partial':break
    summary=dict(status='complete' if all(s['status'] in ['complete','cached_complete'] for s in statuses) else 'partial',profile_plus_fit_worker_seconds=profile_seconds+sum(r.get('seconds',0.) for r in ledger),cap=7200,new_complete=sum(s['origin']=='new' and s['status']=='complete' for s in statuses),cached_complete=sum(s['status']=='cached_complete' for s in statuses),new_source_queries=0,new_pretraining=0,environment_queries=dict(QUERY_COUNTS),finished=now())
    write(out/'worker_completion.json',summary);print(summary,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','profile','worker']);p.add_argument('--run',type=Path);args=p.parse_args()
    if args.mode=='prepare':prepare()
    elif args.mode=='profile':profile(args.run)
    else:worker(args.run)

if __name__=='__main__':
    from experiments import thermal_q_sigma as api
    api.main()
