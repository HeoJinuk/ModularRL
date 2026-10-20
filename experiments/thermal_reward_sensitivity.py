"""Fixed two-reward sensitivity experiment; previous trainers/core stay unchanged."""
import argparse,sys,platform,shutil,subprocess,time,json,hashlib
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from unittest.mock import patch
import joblib
import numpy as np
import pandas as pd
import torch
from .thermal_response import *
from . import thermal_response as core
from . import thermal_response_run as base
from . import thermal_tree_backup as tb
from . import thermal_q_sigma as qs
from .thermal_sweep import DENSE,SOURCE_FILES,file_sha,wm_diagnostics
from .thermal_planning import copy_source,rollout_plan,RolloutNonFinite
PRIOR=ROOT/'runs/thermal_q_sigma/20261020_130200'
CONFIG=Path(__file__).with_name('thermal_reward_sensitivity_config.json')
ARMS={'A':(1,1,None),'B':(10,1,None),'C':(10,1,None),'D':(10,1,None)}
REWARDS=('R_band','R_abs')
FORWARDS=Counter()


def reward_value(ti_next,reward_id):
    """Pure native next-temperature reward. Never normalize or access an env."""
    if reward_id not in REWARDS:raise ValueError('unknown reward_id')
    if reward_id=='R_abs':return -(ti_next-22.).abs() if isinstance(ti_next,torch.Tensor) else -np.abs(ti_next-22.)
    if isinstance(ti_next,torch.Tensor):return -torch.maximum(torch.maximum(21.5-ti_next,ti_next-22.5),torch.zeros_like(ti_next))
    return -np.maximum(np.maximum(21.5-ti_next,ti_next-22.5),0.)


class RewardEnv(ThermalEnv):
    def __init__(self,cb,h,role,reward_id):
        super().__init__(cb,h,role);self.reward_id=reward_id
    def step(self,action):
        obs,_,term,trunc,info=super().step(action)
        ti,tb=self.state[:2];info.update(native_next_Ti=float(ti),native_next_Tb=float(tb),reward_id=self.reward_id)
        return obs,float(reward_value(ti,self.reward_id)),term,trunc,info


def environment(response,h=1.2,role='target',reward_id='R_band'):
    return gym.wrappers.TimeLimit(RewardEnv(RESPONSES[response],h,role,reward_id),max_episode_steps=240)


class RewardWorldModel(ThermalWorldModel):
    """Identical dynamics state_dict; task reward lives outside learned weights."""
    def __init__(self,scale,reward_id):
        super().__init__(scale);self.reward_id=reward_id
    def _predict(self,observation,action):
        p=super()._predict(observation,action)
        return WorldModelPrediction(p.delta,reward_value(p.next_observation[:,0],self.reward_id),p.termination_logit,p.next_observation,p.terminated_probability)


class RewardReplay(qs.BehaviorReplay):
    def __init__(self,capacity,reward_id,config_hash):
        super().__init__(capacity);self.reward_id=reward_id;self.config_hash=config_hash


def cell_config(reward_id):
    if reward_id not in REWARDS:raise ValueError('unknown reward_id')
    cfg=read(base.CONFIG);frozen=dict(base=cfg,experiment=read(CONFIG),reward_id=reward_id)
    cfg.update(reward_id=reward_id,config_hash=hashlib.sha256(json.dumps(frozen,sort_keys=True).encode()).hexdigest())
    return cfg


def make_context(root,seed,response,kind,cfg,role):
    c=qs.make_context(root,seed,response,'D',cfg,role);rid=cfg['reward_id'];c['env'].close()
    c['env']=environment(response,1.2,role,rid);c['obs'],_=c['env'].reset(seed=seed+20000)
    with torch.random.fork_rng():
        torch.manual_seed(seed+90);wm=RewardWorldModel(c['wm'].delta_scale,rid)
    wm.load_state_dict(c['wm'].state_dict());c['wm']=wm;c['wm_opt']=torch.optim.Adam(wm.parameters(),lr=cfg['WM_lr'],foreach=False)
    c['replay']=RewardReplay(cfg['capacity'],rid,cfg['config_hash']);c.update(reward_id=rid,config_hash=cfg['config_hash'])
    return c


def guard_resume(c,cfg):
    if c.get('reward_id')!=cfg['reward_id'] or c.get('config_hash')!=cfg['config_hash']:raise ValueError('reward/config resume mismatch')
    if c['replay'].reward_id!=cfg['reward_id'] or c['replay'].config_hash!=cfg['config_hash']:raise ValueError('replay reward/config mismatch')
    if c['wm'].reward_id!=cfg['reward_id'] or c['env'].unwrapped.reward_id!=cfg['reward_id']:raise ValueError('reward routing mismatch')


def checkpoint(folder,c,label):
    q=c['learner'];torch.save(dict(online=q.online_model.state_dict(),target=q.target_model.state_dict(),optimizer=q.optimizer.state_dict(),wm=c['wm'].state_dict(),wm_optimizer=c['wm_opt'].state_dict(),step=c['step'],counts=deepcopy(c['counts']),reward_id=c['reward_id'],config_hash=c['config_hash']),folder/f'checkpoint_{label}.pt')


@contextmanager
def count_forwards():
    """Read-only call/row counters; no RNG, extra inference or gradient change."""
    oq=Model.forward;ow=ThermalWorldModel.standardized_delta;op=ThermalWorldModel.predict
    def cq(self,x,*a,**k):
        FORWARDS['Q_calls']+=1;FORWARDS['Q_rows']+=1 if len(np.shape(x))==1 else len(x)
        return oq(self,x,*a,**k)
    def cw(self,x,*a,**k):
        FORWARDS['WM_calls']+=1;FORWARDS['WM_rows']+=len(x)
        return ow(self,x,*a,**k)
    def cp(self,x,*a,**k):
        FORWARDS['WM_predict_calls']+=1;FORWARDS['WM_predict_rows']+=len(x)
        return op(self,x,*a,**k)
    with patch.object(Model,'forward',cq),patch.object(ThermalWorldModel,'standardized_delta',cw),patch.object(ThermalWorldModel,'predict',cp):yield


def evaluate(model,response,seeds,role='evaluation',curves=False,reward_id='R_band'):
    """Common metrics use native float64 temperatures, including cached policies.

    Original observation32 MAE is also saved to audit old cache equality.
    Full240 minutes are always retained. No segment/best selection.
    """
    env=environment(response,1.2,role,reward_id);rows=[];trajectory=[]
    for seed in seeds:
        obs,_=env.reset(seed=seed);initial=obs.copy();actions=[];temp=[];observed=[];ret=0.;max_on=0;on=0
        for minute in range(240):
            with torch.no_grad():a=int(model(obs).values.q[0].argmax())
            before=obs.copy();obs,reward,term,trunc,info=env.step(a);ti=info['native_next_Ti'];tb=info['native_next_Tb']
            ret+=reward;actions.append(a);temp.append(ti);observed.append(obs[0]);on=on+1 if a else 0;max_on=max(max_on,on)
            if curves:trajectory.append(dict(eval_seed=seed,minute=minute,action=a,Ti=float(before[0]),Tb=float(before[1]),next_Ti=ti,next_Tb=tb,next_Ti_observation=float(obs[0]),reward=reward,reward_id=reward_id))
            assert not term and (trunc==(minute==239))
        t=np.array(temp,np.float64);error=t-22;absolute=np.abs(error);band=-reward_value(t,'R_band');obs32=np.array(observed,np.float32)
        row=dict(eval_seed=seed,reward_id=reward_id,return_sum=ret,reward_per_minute=ret/240,Ti_MAE=float(absolute.mean()),band_distance_cost=float(band.mean()),R_band_score=float(reward_value(t,'R_band').mean()),R_abs_score=float(reward_value(t,'R_abs').mean()),band_fraction=float(((t>=21.5)&(t<=22.5)).mean()),below_fraction=float((t<21.5).mean()),above_fraction=float((t>22.5).mean()),Ti_error_q05=float(np.quantile(error,.05)),Ti_error_q50=float(np.quantile(error,.5)),Ti_error_q95=float(np.quantile(error,.95)),Ti_abs_error_q90=float(np.quantile(absolute,.9)),Ti_abs_error_q99=float(np.quantile(absolute,.99)),max_overshoot_C=float(np.maximum(error,0).max()),max_undershoot_C=float(np.maximum(-error,0).max()),ON_minutes=int(sum(actions)),max_consecutive_ON=max_on,length=240,terminated=False,truncated=True,actions_sha256=hashlib.sha256(np.array(actions,np.int8).tobytes()).hexdigest(),observation32_Ti_MAE=float(np.abs(obs32-22).mean()),observation32_band_fraction=float(((obs32>=21.5)&(obs32<=22.5)).mean()),initial_Ti=float(initial[0]),initial_Tb=float(initial[1]),initial_sin=float(initial[2]),initial_cos=float(initial[3]))
        if reward_id=='R_abs':np.testing.assert_allclose(row['reward_per_minute'],-row['Ti_MAE'],atol=1e-12,rtol=1e-12)
        rows.append(row)
    env.close();return rows,trajectory


def update(q,real,plan,mu,arm,keep):
    if arm=='D':return qs.sigma_update(q,real,plan,mu,keep)
    if arm=='C':return tb.tree_update(q,real,plan,keep)
    return combined_update(q,real,plan,keep)


def scalar_target(batch,online,target,gamma,arm,mu=None):
    """Independent scalar float64 target for all four existing algorithms."""
    if arm=='D':return qs.scalar_reference(batch,online,target,gamma,mu)
    if arm=='C':return tb.scalar_reference(batch,online,target,gamma)
    seq=isinstance(batch,SequenceBatch);b=len(batch.action)
    nxt=batch.next_observation[torch.arange(b),batch.horizon-1] if seq else batch.next_observation
    with torch.no_grad():
        a=online(nxt).values.q[0].argmax(1);v=target(nxt).values.q[0].gather(1,a[:,None]).squeeze(1).numpy().astype(np.float64)
    result=[]
    for i in range(b):
        m=int(batch.horizon[i]) if seq else 1;rewards=batch.reward[i,:m].numpy().astype(np.float64) if seq else [float(batch.reward[i])];term=bool(batch.terminated[i,m-1]) if seq else bool(batch.terminated[i])
        result.append(sum(gamma**k*float(r) for k,r in enumerate(rewards))+(0 if term else gamma**m*v[i]))
    return np.array(result)


def validate_trace(trace,cfg,arm):
    q=make_learner(0,cfg);q.online_model.load_state_dict(trace['Q_before']);q.target_model.load_state_dict(trace['target_weights'])
    expected=scalar_target(trace['real_batch'],q.online_model,q.target_model,cfg['gamma'],arm,trace.get('mu'))
    np.testing.assert_allclose(expected,trace['real']['target'],atol=5e-5,rtol=5e-6)
    if 'WM_SHA_after_Q' in trace['planning']:return manual_gradient_adam(trace,cfg,expected)
    from .validate_thermal_response import qa_check
    qa_check(trace,cfg)
    return dict(rows=len(trace['real_ids']),max_target_error=float(np.max(np.abs(expected-trace['real']['target']))),manual_Adam=True,legacy_metadata=True)


def manual_gradient_adam(sample,cfg,expected):
    q=make_learner(0,cfg);q.online_model.load_state_dict(sample['Q_before']);q.target_model.load_state_dict(sample['target_weights']);q.optimizer.load_state_dict(sample['optimizer_before'])
    b=sample['real_batch']
    np.testing.assert_allclose(expected,sample['real']['target'],atol=5e-5,rtol=5e-6)
    seq=isinstance(b,SequenceBatch);obs=b.observation[:,0] if seq else b.observation;action=b.action[:,0] if seq else b.action
    pred=q.online_model(obs).values.q[0].gather(1,action[:,None]).squeeze(1)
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


def diagnostics(trace,batch,ids,replay,step,arm):
    """Saved actual batch; common magnitude fields and algorithm-specific depth."""
    d=trace['real'];gr=trace['real_gradient'];gp=trace['total_gradient']-gr;nr=np.linalg.norm(gr);np_=np.linalg.norm(gp);rows=[];seq=isinstance(batch,SequenceBatch)
    if arm=='D':rows=qs.sigma_diagnostics(trace,batch,ids,replay,step)
    else:
        for i,origin in enumerate(ids):
            m=int(batch.horizon[i]) if seq else 1;ell=int(d['ell'][i]) if arm=='C' else m
            for k in range(m):
                rows.append(dict(step=step,origin_id=int(origin),action=int(batch.action[i,0] if seq else batch.action[i]),depth=k,m=m,ell=ell,age=int(replay.total-1-origin),weight=.99**k*(k<ell),contribution=np.nan,first_zero=int(d['first_non_greedy'][i]) if arm=='C' else -1))
    for row in rows:
        i=int(np.flatnonzero(ids==row['origin_id'])[0]);m=int(batch.horizon[i]) if seq else 1;rewards=batch.reward[i,:m].numpy() if seq else np.array([float(batch.reward[i])]);prefix=float(np.dot(.99**np.arange(m),rewards));effective=int(d['ell'][i]) if arm in ['C','D'] else m
        row.update(arm=arm,reward_id=replay.reward_id,nominal_reward_prefix=prefix,bootstrap_or_CV_residual=float(d['target'][i]-prefix),target=float(d['target'][i]),TD_error=float(d['target'][i]-d['prediction'][i]),real_loss=float(np.mean(np.where(np.abs(d['target']-d['prediction'])<1,.5*(d['target']-d['prediction'])**2,np.abs(d['target']-d['prediction'])-.5))),real_gradient_norm=float(nr),planning_gradient_norm=float(np_),gradient_cosine=float(np.dot(gr,gp)/(nr*np_)) if nr*np_ else None,clip_active=bool(np.linalg.norm(trace['total_gradient'])>10),window_reward_min=float(rewards.min()),window_reward_max=float(rewards.max()),effective_reward_prefix=float(d['reward_prefix'][i]) if arm=='C' else prefix,planning_Q_gap=float(trace['planning_Q_gap'][i]))
    return rows

def train_cell(root,seed,response,arm,cfg,remaining,steps=60000,profile=False,interrupt_at=None):
    """Resume a cell without changing roles/RNG or redoing recorded evaluations."""
    real_n,hp,_=ARMS[arm];folder=base.source_folder(root,seed,response)/arm;folder.mkdir(parents=True,exist_ok=True)
    rid=cfg['reward_id'];status_path=folder/'status.json'
    if status_path.exists() and (read(status_path).get('reward_id')!=rid or read(status_path).get('config_hash')!=cfg['config_hash']):raise ValueError('status reward/config mismatch')
    if status_path.exists() and read(status_path)['status'] in ['complete','failed']:return read(status_path)
    if interrupt_at is not None and not profile:raise ValueError('controlled smoke interruption is profile-only')
    tick=time.perf_counter();q0=QUERY_COUNTS.copy();f0=FORWARDS.copy();resume=folder/'resume.joblib'
    c=joblib.load(resume) if resume.exists() else make_context(root,seed,response,arm,cfg,'profile' if profile else 'target_training')
    guard_resume(c,cfg)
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
    c.setdefault('previous_forwards',Counter())
    def assess():
        assess_tick=time.perf_counter()
        for role,seeds in [('new_evaluation',list(range(980001,980011)))]:
            before=base.fingerprint(c);eval_tick=time.perf_counter();rows,curves=evaluate(q.online_model,response,seeds,role=role,curves=c['step']==steps,reward_id=rid);c['cost_seconds']['evaluation']+=time.perf_counter()-eval_tick
            assert before==base.fingerprint(c)
            for r in rows:r.update(seed=seed,response=response,arm=arm,real_n=real_n,planning_horizon=hp,step=c['step'],evaluation=role)
            for r in curves:r.update(seed=seed,response=response,arm=arm,step=c['step'],evaluation=role)
            c['evaluations']+=rows;c['evaluation_curves']+=curves;c['evaluation_QA'].append(dict(step=c['step'],role=role,unchanged=True,fingerprint=before))
        before=base.fingerprint(c)
        c['wm_metrics']+=world_metrics(wm,source,val,'source_validation',c['step'])+world_metrics(wm,probe,np.ones(len(probe['action']),bool),'target_probe',c['step'])
        c['WM_diagnostics'].append(wm_diagnostics(wm,c['wm_opt'],w0,c['step']));assert before==base.fingerprint(c)
        c['cost_seconds']['assessment_including_evaluation']+=time.perf_counter()-assess_tick
    if initial_step==0 and not c0.exists():
        checkpoint(folder,c,0)
        write(folder/'initialization.json',dict(Q_sha=tensor_sha(q.online_model.state_dict()),target_sha=tensor_sha(q.target_model.state_dict()),WM_sha=tensor_sha(w0),Q_optimizer_empty=not q.optimizer.state,WM_optimizer_empty=not c['wm_opt'].state,replay_empty=len(c['replay'])==0,initial_obs=c['obs'].tolist(),rng={k:v.bit_generator.state for k,v in c['rng'].items()},real_n=real_n,planning_horizon=hp,reward_id=rid,config_hash=cfg['config_hash']))
        if not profile:assess()
    for t in range(initial_step+1,steps+1):
        if time.perf_counter()-tick>remaining-15:status='partial';reason='worker_cap';break
        obs=c['obs'];eps=1-.95*min(1.,(t-1)/12000)
        with torch.no_grad():values=q.online_model(obs).values.q[0].numpy()
        random=bool(c['rng']['behavior'].random()<eps);a=int(c['rng']['behavior'].integers(2)) if random else int(values.argmax())
        # Prequential error uses the factual logged action, as in the preserved runner.
        with torch.no_grad():pred=wm.predict(obs[None,:],np.array([a])).next_observation[0,:2].numpy()
        nxt,r,term,trunc,info=c['env'].step(a);mu_collect=c['replay'].add_behavior(obs,a,r,nxt,term,trunc,0,c['episode'],c['minute'],eps,int(values.argmax()))
        c['interactions'].append(dict(reward_id=rid,config_hash=cfg['config_hash'],next_Ti_native=info['native_next_Ti'],next_Tb_native=info['native_next_Tb'],step=t,episode=c['episode'],minute=c['minute'],Ti=float(obs[0]),Tb=float(obs[1]),sin=float(obs[2]),cos=float(obs[3]),action=a,reward=r,next_Ti=float(nxt[0]),next_Tb=float(nxt[1]),next_sin=float(nxt[2]),next_cos=float(nxt[3]),terminated=term,truncated=trunc,epsilon=eps,mu_collect=mu_collect,random_branch=random,greedy_action=int(values.argmax()),prequential_Ti_error=float(abs(pred[0]-nxt[0])),prequential_Tb_error=float(abs(pred[1]-nxt[1]))))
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
                mu=c['replay'].sampled_mu(batch,ids) if isinstance(batch,SequenceBatch) else torch.from_numpy(c['replay'].mu[ids%c['replay'].capacity].copy())[:,None]
                update_row,trace=update(q,batch,plan,mu,arm,keep)
                c['counts']['Q_Adam']+=1;c['counts']['real_backward']+=1;c['counts']['planning_backward']+=1
                m=batch.horizon.numpy() if isinstance(batch,SequenceBatch) else np.ones(64,int);mp=plan.horizon.numpy() if isinstance(plan,SequenceBatch) else np.ones(64,int)
                c['horizon_hist'].update(m.tolist());c['plan_hist'].update(mp.tolist());c['sampled_reward_terms']+=int(m.sum())
                c['updates'].append(dict(step=t,real_n=real_n,planning_horizon=hp,m_sum=int(m.sum()),mp_sum=int(mp.sum()),full_plan_rows=int((mp==hp).sum()),**update_row))
                if keep:
                    assert wm_sha==tensor_sha(wm.state_dict()) and wm_grad_sha==tensor_sha([p.grad for p in wm.parameters()])
                    pqa.update(WM_SHA_after_Q=tensor_sha(wm.state_dict()),WM_gradient_SHA_before_Q=wm_grad_sha,WM_gradient_SHA_after_Q=tensor_sha([p.grad for p in wm.parameters()]))
                    trace.update(step=t,Q_before=before,Q_after=deepcopy(q.online_model.state_dict()),target_weights=target,optimizer_before=opt_before,optimizer_after=deepcopy(q.optimizer.state_dict()),real_ids=ids,mu=mu.clone(),real_batch=batch,planning_batch=plan,planning=pqa,planning_Q_gap=qgap)
                    c['qa'].append(trace);
                    diag_start=FORWARDS.copy();diag_tick=time.perf_counter()
                    c['diagnostics'].extend(diagnostics(trace,batch,ids,c['replay'],t,arm))
                    c['cost_seconds']['diagnostics']+=time.perf_counter()-diag_tick;c['counts']['diagnostic_Q_rows']=c['counts'].get('diagnostic_Q_rows',0)+(FORWARDS-diag_start).get('Q_rows',0)
        if t%500==0:q.sync_target();c['sync_steps'].append(t)
        c['step']=t;c['obs']=nxt;c['minute']+=1
        if term or trunc:
            assert not term and c['minute']==240
            c['episode']+=1;c['minute']=0;c['obs'],_=c['env'].reset(seed=seed+20000+c['episode'])
        if t==1000:warm_tick=time.perf_counter()
        if failure:break
        if not profile and t in checkpoints:checkpoint(folder,c,t);assess()
        if interrupt_at is not None and t==interrupt_at:status='partial';reason='controlled_profile_resume_test';break
        if not profile and (t%15000==0 or t in checkpoints):
            c['torch_rng']=torch.get_rng_state().clone();joblib.dump(c,resume,compress=3);base.log(f'{seed} {response} {arm} {t}/{steps}, wall {time.perf_counter()-tick:.1f}s')
    checkpoint(folder,c,'final');c['torch_rng']=torch.get_rng_state().clone()
    elapsed=time.perf_counter()-tick;new_queries=QUERY_COUNTS-q0;c['previous_wall']+=elapsed;c['previous_queries'].update(new_queries);c['previous_forwards'].update(FORWARDS-f0)
    joblib.dump(c,resume,compress=3)
    for key,name in [('interactions','interactions.csv.gz'),('updates','Q_updates.csv.gz'),('wm_updates','WM_updates.csv.gz'),('evaluations','evaluation.csv'),('evaluation_curves','final_evaluation_curves.csv'),('wm_metrics','WM_metrics.csv'),('diagnostics','batch_diagnostics.csv'),('fixed_probes','fixed_probes.csv'),('WM_diagnostics','WM_diagnostics.csv')]:pd.DataFrame(c[key]).to_csv(folder/name,index=False)
    joblib.dump(c['qa'],folder/'actual_batch_QA.joblib',compress=3)
    result=dict(reward_id=rid,config_hash=cfg['config_hash'],forward_counts=dict(c['previous_forwards']),status=status,reason=reason,seed=seed,response=response,arm=arm,kind={'A':'DDQN1+plan1','B':'uncorrected10+plan1','C':'TB10+plan1','D':'sigmaCV10+plan1'}[arm],real_n=real_n,n=real_n,planning_horizon=hp,step=c['step'],planned_steps=steps,new_interactions=c['step'],counts=c['counts'],planning_cost=dict(c['plan_cost']),plan_horizon_histogram=dict(c['plan_hist']),horizon_histogram=dict(c['horizon_hist']),sampled_reward_terms=c['sampled_reward_terms'],depth_counts=[dict(depth=d,**{k:c['depth_counts'][d,k] for k in ['rows','outside_source_range','nonfinite']}) for d in range(1,hp+1)],WM_start_sha=tensor_sha(w0),WM_final_sha=tensor_sha(wm.state_dict()),target_sync_steps=c['sync_steps'],evaluation_QA=c['evaluation_QA'],worker_wall_seconds=c['previous_wall'],last_invocation_seconds=elapsed,profile_update_region_seconds=None if warm_tick is None else time.perf_counter()-warm_tick,profile_update_region_steps=c['step']-1000 if warm_tick else None,environment_queries=dict(c['previous_queries']),source_root=str(src),folder=str(folder),origin='new',resume_count=c['resume_count'],cost_seconds=dict(c['cost_seconds']),diagnostic_rule=sorted(diagnostic_steps),planning_environment_queries=0,imagined_chains=c['plan_cost']['imagined_chain_origins'])
    result['full_invocation_seconds']=time.perf_counter()-tick
    write(status_path,result);return result


def prepare():
    configure();tick=time.perf_counter();cfg=read(CONFIG)
    out=ROOT/'runs/thermal_reward_sensitivity'/datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True)
    prior=read(PRIOR/'manifest_frozen.json');versions={n:__import__(n).__version__ for n in ['torch','numpy','gymnasium','scipy','pandas','joblib']}
    source_checks={p:file_sha(ROOT/p)==h for p,h in prior['source_sha256'].items()};assert all(source_checks.values()) and versions==prior['versions']
    paths=set(Path(p) for p in read(PRIOR/'protected_sha256.json'))
    for directory in [PRIOR,ROOT/'modular_rl',ROOT/'experiments',ROOT/'tests',ROOT/'notebooks']:
        paths.update(p for p in directory.rglob('*') if p.is_file() and not any(x in p.parts for x in ['__pycache__','.mplcache','.ipython','.runtime']) and 'thermal_reward_sensitivity' not in p.name.lower())
    paths={p for p in paths if p.is_file()};write(out/'protected_sha256.json',{str(p):file_sha(p) for p in sorted(paths)})
    write(out/'config.json',cfg);statuses=[];provenance=[];old=read(PRIOR/'run_status.json');oldprov=read(PRIOR/'cache_provenance.json');artifact=read(PRIOR/'artifact_manifest.json')
    historical_checks=[dict(path=str(PRIOR/p),same=file_sha(PRIOR/p)==v['sha256']) for p,v in artifact.items() if p.startswith('training/')]
    for seed in cfg['seeds']:
        for response in cfg['responses']:
            src=base.source_folder(PRIOR/'training',seed,response);dest=base.source_folder(out/'training/R_abs',seed,response);copy_source(dest,src)
            context=make_context(out/'training/R_abs',seed,response,'D',cell_config('R_abs'),'preflight_no_step');q0=torch.load(src/'Q_initial.pt',weights_only=True);w0=torch.load(src/'WM_pretrained.pt',weights_only=True)['weights']
            for arm in cfg['arms']:
                s=next(x for x in old if (x['seed'],x['response'],x['arm'])==(seed,response,arm));f=Path(s['folder']);init=read(f/'initialization.json');evfile=Path(s.get('evaluation_file',f/'evaluation.csv'));ev=pd.read_csv(evfile);interactions=pd.read_csv(f/'interactions.csv.gz');updates=pd.read_csv(f/'Q_updates.csv.gz')
                checks=dict(source=all(source_checks.values()),dependency=versions==prior['versions'],complete=s['status'] in ['complete','cached_complete'] and s['step']==60000,initial_Q=init['Q_sha']==init['target_sha']==tensor_sha(q0['online'])==tensor_sha(context['learner'].online_model.state_dict()),initial_WM=init['WM_sha']==tensor_sha(w0)==tensor_sha(context['wm'].state_dict()),empty=init['Q_optimizer_empty'] and init['WM_optimizer_empty'] and init['replay_empty'],RNG=init['rng']=={k:v.bit_generator.state for k,v in context['rng'].items()},reset=init['initial_obs']==context['obs'].tolist(),schedule=updates.step.tolist()==list(range(512,60001,4)),epsilon=bool(np.allclose(interactions.epsilon,1-.95*np.minimum(1.,(interactions.step-1)/12000),atol=1e-14,rtol=0)),common_cohort=set(ev.eval_seed)==set(cfg['evaluation_seeds']) and sorted(ev.step.unique())==DENSE and ev.groupby('step').size().eq(10).all())
                if arm!='D':
                    p=next(x for x in oldprov if (x['seed'],x['response'],x['arm'])==(seed,response,arm));checks['previous_equivalence']=all(p['checks'].values());checks['previous_checkpoint_SHA']=all(file_sha(p)==h for p,h in p['sha256'].items())
                else:checks['previous_checkpoint_SHA']=all(x['same'] for x in historical_checks)
                ok=all(checks.values());state=dict(seed=seed,response=response,arm=arm,reward_id='R_band',origin='cached',status='cached_complete' if ok else 'blocked',reason=None if ok else str([k for k,v in checks.items() if not v]),step=60000 if ok else 0,folder=str(f),prior_evaluation_file=str(evfile),evaluation_file=str(out/'cached_evaluation'/f'{seed}_{response}_{arm}.csv'),counts=s['counts'])
                statuses.append(state);provenance.append(dict(**state,checks=checks,sha256={str(p):file_sha(p) for p in [f/'status.json',f/'initialization.json',evfile,*[f/f'checkpoint_{t}.pt' for t in DENSE]]}))
                statuses.append(dict(seed=seed,response=response,arm=arm,reward_id='R_abs',config_hash=cell_config('R_abs')['config_hash'],origin='new',status='not_run',step=0,folder=str(dest/arm)))
    write(out/'cache_provenance.json',provenance);write(out/'historical_checkpoint_SHA_checks.json',historical_checks);pd.DataFrame([{**{k:p[k] for k in ['seed','response','arm','status']},**p['checks']} for p in provenance]).to_csv(out/'cache_equivalence.csv',index=False)
    write(out/'run_status.json',statuses);shutil.copy2(PRIOR/'source_information_budget.json',out/'source_information_budget.json')
    source=[Path(__file__),CONFIG,ROOT/'experiments/THERMAL_REWARD_SENSITIVITY.md',*[ROOT/p for p in prior['source_sha256']]];source=list(dict.fromkeys(source))
    for p in source:
        dest=out/'source_frozen'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    manifest=dict(created=now(),base_HEAD=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),python=sys.executable,python_version=sys.version,versions=versions,config=cfg,base_config=read(base.CONFIG),source_checks=source_checks,source_sha256={str(p.relative_to(ROOT)):file_sha(p) for p in source},reward_config_hashes={rid:cell_config(rid)['config_hash'] for rid in REWARDS},long_fit_limit=24,post_hoc_exploratory=True,wm='Dynamics-only standardized_delta MSE. Source rewards ignored by learn_delta and temperature probe; known task reward computed outside learned head. Identical state_dict/transform reused.',precision='Environment reward from integrated native float64 state; planning from predicted native float32 state; common evaluation native float64. observation32 metrics audit legacy cache; no physical change.',order=cfg['order'])
    write(out/'manifest_frozen.json',manifest);write(out/'manifest_sha256.json',dict(sha256=file_sha(out/'manifest_frozen.json')));write(out/'prepare_cost.json',dict(seconds=time.perf_counter()-tick,queries=dict(QUERY_COUNTS),forward_counts=dict(FORWARDS)))
    print(out,flush=True);return out


def cache_evaluate(out):
    out=Path(out);configure();tick=time.perf_counter();q0=QUERY_COUNTS.copy();f0=FORWARDS.copy();q=make_learner(0,read(base.CONFIG));checks=[];curves=[];(out/'cached_evaluation').mkdir(exist_ok=True)
    for s in read(out/'run_status.json'):
        if s['origin']!='cached' or s['status']!='cached_complete':continue
        original=pd.read_csv(s['prior_evaluation_file']);results=[]
        for t in DENSE:
            cp=Path(s['folder'])/f'checkpoint_{t}.pt';q.online_model.load_state_dict(torch.load(cp,weights_only=True)['online']);before=tensor_sha(q.online_model.state_dict());rng=torch.get_rng_state().clone()
            repeated,tr=evaluate(q.online_model,s['response'],list(range(980001,980011)),role='cached_common_evaluation',curves=t==60000,reward_id='R_band');a=pd.DataFrame(repeated).sort_values('eval_seed');b=original[original.step.eq(t)].sort_values('eval_seed')
            assert a.actions_sha256.tolist()==b.actions_sha256.tolist();np.testing.assert_allclose(a.reward_per_minute,b.reward_per_minute,atol=1e-10,rtol=1e-12);np.testing.assert_allclose(a.observation32_Ti_MAE,b.Ti_MAE,atol=1e-12,rtol=1e-12);np.testing.assert_allclose(a.observation32_band_fraction,b.band_fraction,atol=1e-12,rtol=1e-12)
            assert before==tensor_sha(q.online_model.state_dict()) and torch.equal(rng,torch.get_rng_state())
            for row in repeated:row.update(seed=s['seed'],response=s['response'],arm=s['arm'],step=t)
            for row in tr:row.update(seed=s['seed'],response=s['response'],arm=s['arm'],step=t)
            results+=repeated;curves+=tr;checks.append(dict(seed=s['seed'],response=s['response'],arm=s['arm'],step=t,sha256=file_sha(cp),status='pass'))
        pd.DataFrame(results).to_csv(s['evaluation_file'],index=False);base.log(f"cached common metrics {s['seed']} {s['response']} {s['arm']}")
    pd.DataFrame(curves).to_csv(out/'cached_final_trajectories.csv.gz',index=False);pd.DataFrame(checks).to_csv(out/'cached_checkpoint_evaluation_checks.csv',index=False)
    receipt=dict(status='pass',checkpoints=len(checks),queries=dict(QUERY_COUNTS-q0),forward_counts=dict(FORWARDS-f0),seconds=time.perf_counter()-tick,new_training=0,precision='Common native float64 metrics; legacy observation32 metric matches exactly; action hashes/original reward reproduce')
    write(out/'cache_evaluation.json',receipt);print(receipt,flush=True)


def profile(out):
    configure();out=Path(out);cfg=read(out/'config.json');seed=cfg['profile_seed'];tick=time.perf_counter();source=base.source_folder(out/'training/R_abs',cfg['seeds'][0],'long');copy_source(base.source_folder(out/'profile/R_abs',seed,'long'),source);results=[];checks=[]
    for arm in cfg['arms']:
        started=time.perf_counter();s=train_cell(out/'profile/R_abs',seed,'long',arm,cell_config('R_abs'),7200,steps=cfg['profile_steps'],profile=True);s['profile_outer_seconds']=time.perf_counter()-started;vt=time.perf_counter()
        for tr in joblib.load(Path(s['folder'])/'actual_batch_QA.joblib'):checks.append(dict(arm=arm,**validate_trace(tr,cell_config('R_abs'),arm)))
        s['profile_validator_seconds']=time.perf_counter()-vt;results.append(s);assert s['step']==4000 and s['counts']['Q_Adam']==873
    profile_wall=sum(s['profile_outer_seconds'] for s in results);estimate=1.3*sum(s['profile_update_region_seconds']/s['profile_update_region_steps'] for s in results)*6*60000+24*15
    receipt=dict(status='pass' if profile_wall+estimate<7200 else 'blocked',profiles=results,validator=checks,profile_worker_seconds=profile_wall,phase_seconds=time.perf_counter()-tick,estimated_fit_seconds=estimate,estimated_profile_plus_fit=estimate+profile_wall,cap=7200,selection='Timing/route correctness only; no evaluation selection; all main fits fresh Q0/WM0/empty replay/optimizers',queries=dict(QUERY_COUNTS),forward_counts=dict(FORWARDS))
    write(out/'profile_timing.json',receipt);print({k:v for k,v in receipt.items() if k not in ['profiles','validator']},flush=True)


def worker(out):
    configure();out=Path(out);manifest=read(out/'manifest_frozen.json');assert file_sha(out/'manifest_frozen.json')==read(out/'manifest_sha256.json')['sha256']
    for p,h in manifest['source_sha256'].items():assert file_sha(ROOT/p)==h,p
    assert read(out/'profile_timing.json')['status']=='pass' and read(out/'related_tests.json')['exitcode']==0
    ledger=read(out/'worker_receipts.json') if (out/'worker_receipts.json').exists() else [];assert not any(r['status']=='active' for r in ledger),'Reconcile interrupted receipt before resume'
    statuses=read(out/'run_status.json');profile_wall=read(out/'profile_timing.json')['profile_worker_seconds'];remaining=lambda:7200-profile_wall-sum(r.get('seconds',0.) for r in ledger)
    for seed in manifest['config']['seeds']:
        for response in manifest['config']['responses']:
            for arm in manifest['config']['arms']:
                i=next(i for i,s in enumerate(statuses) if s['origin']=='new' and (s['seed'],s['response'],s['arm'])==(seed,response,arm));s=statuses[i]
                if s['status'] in ['complete','failed']:continue
                if remaining()<30:break
                tick=time.perf_counter();receipt=dict(seed=seed,response=response,arm=arm,reward_id='R_abs',status='active',started=now());ledger.append(receipt);write(out/'worker_receipts.json',ledger)
                try:
                    result=train_cell(out/'training/R_abs',seed,response,arm,cell_config('R_abs'),remaining());statuses[i]=result;write(out/'run_status.json',statuses);receipt['status']=result['status']
                except Exception as e:
                    receipt.update(status='failed',error=repr(e));statuses[i].update(status='failed',reason=repr(e));write(out/'run_status.json',statuses);raise
                finally:receipt.update(seconds=time.perf_counter()-tick,finished=now());write(out/'worker_receipts.json',ledger)
                if result['status']=='partial':break
    summary=dict(status='complete' if all(s['status'] in ['complete','cached_complete'] for s in statuses) else 'partial',profile_plus_fit_worker_seconds=profile_wall+sum(r['seconds'] for r in ledger),cap=7200,new_complete=sum(s['origin']=='new' and s['status']=='complete' for s in statuses),cached_complete=sum(s['status']=='cached_complete' for s in statuses),queries=dict(QUERY_COUNTS),forward_counts=dict(FORWARDS),new_source_queries=0,new_pretraining=0,finished=now())
    write(out/'worker_completion.json',summary);print(summary,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','cache-evaluate','profile','worker']);p.add_argument('--run',type=Path);a=p.parse_args()
    with count_forwards():
        if a.mode=='prepare':prepare()
        elif a.mode=='cache-evaluate':cache_evaluate(a.run)
        elif a.mode=='profile':profile(a.run)
        else:worker(a.run)
if __name__=='__main__':
    from experiments import thermal_reward_sensitivity as api
    api.main()
