"""Post-hoc paired real horizon × recursive planning horizon experiment.

The thermal environment, WM, replay, DDQN loss and combined Adam are reused.
Only the model rollout construction differs from the preserved Hp=1 design.
"""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime,timedelta
from pathlib import Path
import shutil,subprocess,time
from zoneinfo import ZoneInfo
import joblib
import numpy as np
import pandas as pd
import torch
from .thermal_response import *
from . import thermal_response_run as base
from .thermal_sweep import DENSE,COARSE,SOURCE_FILES,file_sha,source_copy,make_context,eligible_count,batch_diagnostics,wm_diagnostics,stats

PRIOR=ROOT/'runs/thermal_sweep/20261017_092316'
CONFIG=Path(__file__).with_name('thermal_planning_config.json')
ARMS={'DDQN1':(1,0,'A'),'DDQN10':(10,0,'B'),'R1P1':(1,1,'C'),'R10P1':(10,1,'D'),'R1P10':(1,10,None),'R10P10':(10,10,None)}
NEW_ARMS=['R1P10','R10P10']

class RolloutNonFinite(FloatingPointError):
    def __init__(self,depth,raw):
        super().__init__(f'nonfinite model rollout at depth {depth}; no clipping/fallback')
        self.depth=depth;self.raw=raw.detach().numpy().copy();self.counts={};self.depth_counts=[]


def rollout_plan(wm,online,batch,origin_ids,replay,source_range,horizon=10,keep=False):
    """One detached n-step loss per factual origin; only minute context is read.

    First action is logged. Later actions greedily use the same frozen online Q.
    No actual next state, reward, future readiness or environment is accessible.
    The thermal WM has exact false natural termination. Predicted natural terminal
    is nevertheless handled for the explicit boundary regression fixture.
    """
    if horizon not in (1,10):raise ValueError('prespecified planning horizons are1/10')
    minute=replay.minute[origin_ids%replay.capacity].copy()
    if not ((minute>=0)&(minute<240)).all():raise ValueError('invalid episode decision index')
    b=len(origin_ids);device=batch.observation.device
    maximum=torch.as_tensor(np.minimum(horizon,240-minute),dtype=torch.long,device=device)
    x=batch.observation.detach().clone();a=batch.action.detach().clone()
    observations=torch.zeros((b,horizon,4),dtype=x.dtype,device=device)
    next_states=torch.zeros_like(observations);actions=torch.zeros((b,horizon),dtype=torch.long,device=device)
    rewards=torch.zeros((b,horizon),dtype=x.dtype,device=device)
    valid=torch.zeros((b,horizon),dtype=torch.bool,device=device);term=torch.zeros_like(valid);trunc=torch.zeros_like(valid)
    active=torch.ones(b,dtype=torch.bool,device=device);depth_counts=[];greedy_rows=0;greedy_calls=0
    with torch.no_grad():
        for j in range(horizon):
            ids=torch.nonzero(active,as_tuple=True)[0]
            if not len(ids):break
            if j:
                qvalues=online(x[ids]).values.q[0]
                if not torch.isfinite(qvalues).all():
                    error=RolloutNonFinite(j,qvalues);error.counts=dict(model_transitions=sum(d['rows'] for d in depth_counts),WM_rollout_calls=len(depth_counts),online_greedy_rows=greedy_rows+len(ids),online_greedy_calls=greedy_calls+1,nonfinite=int((~torch.isfinite(qvalues)).any(1).sum()));error.depth_counts=depth_counts;raise error
                a[ids]=qvalues.argmax(1);greedy_rows+=len(ids);greedy_calls+=1
            pred=wm.predict(x[ids],a[ids]);raw=pred.next_observation
            if not torch.isfinite(raw).all() or not torch.isfinite(pred.reward).all() or not torch.isfinite(pred.terminated_probability).all():
                invalid=(~torch.isfinite(raw)).any(1)|~torch.isfinite(pred.reward)|~torch.isfinite(pred.terminated_probability)
                error=RolloutNonFinite(j+1,raw);error.counts=dict(model_transitions=sum(d['rows'] for d in depth_counts)+len(ids),WM_rollout_calls=len(depth_counts)+1,online_greedy_rows=greedy_rows,online_greedy_calls=greedy_calls,nonfinite=int(invalid.sum()));error.depth_counts=depth_counts+[dict(depth=j+1,rows=len(ids),outside_source_range=0,nonfinite=int(invalid.sum()))];raise error
            terminal=pred.terminated_probability>=.5
            boundary=(torch.as_tensor(minute[ids.cpu().numpy()],device=device)+j==239)&~terminal
            observations[ids,j]=x[ids];actions[ids,j]=a[ids];next_states[ids,j]=raw;rewards[ids,j]=pred.reward
            valid[ids,j]=True;term[ids,j]=terminal;trunc[ids,j]=boundary
            native=raw[:,:2].numpy();outside=((native<source_range[0])|(native>source_range[1])).any(1)
            depth_counts.append(dict(depth=j+1,rows=len(ids),outside_source_range=int(outside.sum()),nonfinite=0))
            x[ids]=raw;active[ids]=~terminal&((j+1)<maximum[ids])
    lengths=valid.sum(1)
    if horizon==1:
        plan=TransitionBatch(observations[:,0],actions[:,0],rewards[:,0],next_states[:,0],term[:,0],trunc[:,0])
    else:
        plan=SequenceBatch(observations,actions,rewards,next_states,term,trunc,valid,lengths)
    counts=dict(model_transitions=int(valid.sum()),rollout_origins=b,planning_targets=b,WM_rollout_calls=len(depth_counts),online_greedy_rows=greedy_rows,online_greedy_calls=greedy_calls,imagined_chain_origins=int((lengths>1).sum()),imagined_chain_links=int((lengths-1).sum()),raw_outside_source_range=sum(d['outside_source_range'] for d in depth_counts),nonfinite=0)
    trace=None
    if keep:
        trace=dict(origin_ids=np.asarray(origin_ids).copy(),episode_minute=minute,origins=batch.observation.numpy().copy(),first_actions=batch.action.numpy().copy(),depth_counts=depth_counts,actual_horizon=lengths.numpy().copy(),horizon=horizon)
    return plan,counts,depth_counts,trace


def plan_diagnostics(trace,plan,first_actions,gamma):
    p=trace['plan'];m=p['horizon'];rr=p['reward'];rr=rr[:,None] if rr.ndim==1 else rr
    discounted=(rr*gamma**np.arange(rr.shape[1])[None,:]).sum(1)
    terminal=p['terminated'];terminal=terminal if terminal.ndim==1 else terminal[np.arange(len(m)),m-1]
    boot=np.where(terminal,0,gamma**m*p['next_value'])
    row={}
    for a in [-1,0,1]:
        use=np.ones(len(m),bool) if a==-1 else first_actions==a
        row[f'plan_action{a}_rows']=int(use.sum())
        if not use.any():continue
        for v,label in [(discounted,'reward_term'),(boot,'bootstrap_term'),(p['target'],'target'),(p['target']-p['prediction'],'TD_error'),(p['prediction'],'Q_selected'),(trace['planning_Q_gap'],'Q_gap')]:row.update(stats(v[use],f'plan_action{a}_{label}'))
    row.update(stats(m,'planning_m'));row.update(stats(gamma**m,'planning_gamma_m'))
    return row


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
    def assess():
        for role,seeds in [('reference_evaluation',list(range(940001,940011))),('new_evaluation',list(range(980001,980011)))]:
            before=base.fingerprint(c);rows,curves=evaluate(q.online_model,response,seeds,role=role,curves=c['step']==steps)
            assert before==base.fingerprint(c)
            for r in rows:r.update(seed=seed,response=response,arm=arm,real_n=real_n,planning_horizon=hp,step=c['step'],evaluation=role)
            for r in curves:r.update(seed=seed,response=response,arm=arm,step=c['step'],evaluation=role)
            c['evaluations']+=rows;c['evaluation_curves']+=curves;c['evaluation_QA'].append(dict(step=c['step'],role=role,unchanged=True,fingerprint=before))
        before=base.fingerprint(c)
        c['wm_metrics']+=world_metrics(wm,source,val,'source_validation',c['step'])+world_metrics(wm,probe,np.ones(len(probe['action']),bool),'target_probe',c['step'])
        c['WM_diagnostics'].append(wm_diagnostics(wm,c['wm_opt'],w0,c['step']));assert before==base.fingerprint(c)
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
        nxt,r,term,trunc,_=c['env'].step(a);c['replay'].add(obs,a,r,nxt,term,trunc,0,c['episode'],c['minute'])
        c['interactions'].append(dict(step=t,episode=c['episode'],minute=c['minute'],Ti=float(obs[0]),Tb=float(obs[1]),sin=float(obs[2]),cos=float(obs[3]),action=a,reward=r,next_Ti=float(nxt[0]),next_Tb=float(nxt[1]),next_sin=float(nxt[2]),next_cos=float(nxt[3]),terminated=term,truncated=trunc,epsilon=eps,random_branch=random,greedy_action=int(values.argmax()),prequential_Ti_error=float(abs(pred[0]-nxt[0])),prequential_Tb_error=float(abs(pred[1]-nxt[1]))))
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
                update,trace=combined_update(q,batch,plan,keep)
                c['counts']['Q_Adam']+=1;c['counts']['real_backward']+=1;c['counts']['planning_backward']+=1
                m=batch.horizon.numpy() if isinstance(batch,SequenceBatch) else np.ones(64,int);mp=plan.horizon.numpy() if isinstance(plan,SequenceBatch) else np.ones(64,int)
                c['horizon_hist'].update(m.tolist());c['plan_hist'].update(mp.tolist());c['sampled_reward_terms']+=int(m.sum())
                c['updates'].append(dict(step=t,real_n=real_n,planning_horizon=hp,m_sum=int(m.sum()),mp_sum=int(mp.sum()),full_plan_rows=int((mp==hp).sum()),**update))
                if keep:
                    assert wm_sha==tensor_sha(wm.state_dict()) and wm_grad_sha==tensor_sha([p.grad for p in wm.parameters()])
                    pqa.update(WM_SHA_after_Q=tensor_sha(wm.state_dict()),WM_gradient_SHA_before_Q=wm_grad_sha,WM_gradient_SHA_after_Q=tensor_sha([p.grad for p in wm.parameters()]))
                    trace.update(step=t,Q_before=before,Q_after=deepcopy(q.online_model.state_dict()),target_weights=target,optimizer_before=opt_before,optimizer_after=deepcopy(q.optimizer.state_dict()),real_ids=ids,real_batch=batch,planning_batch=plan,planning=pqa,planning_Q_gap=qgap)
                    c['qa'].append(trace);d=batch_diagnostics(trace,batch,ids,c['replay'],real_n,.99,t);d.update(plan_diagnostics(trace,plan,factual.action.numpy(),.99));c['diagnostics'].append(d)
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
    for key,name in [('interactions','interactions.csv.gz'),('updates','Q_updates.csv.gz'),('wm_updates','WM_updates.csv.gz'),('evaluations','evaluation.csv'),('evaluation_curves','final_evaluation_curves.csv'),('wm_metrics','WM_metrics.csv'),('diagnostics','batch_diagnostics.csv'),('WM_diagnostics','WM_diagnostics.csv')]:pd.DataFrame(c[key]).to_csv(folder/name,index=False)
    joblib.dump(c['qa'],folder/'actual_batch_QA.joblib',compress=3)
    result=dict(status=status,reason=reason,seed=seed,response=response,arm=arm,kind='recursive_Dyna',real_n=real_n,n=real_n,planning_horizon=hp,step=c['step'],planned_steps=steps,new_interactions=c['step'],counts=c['counts'],planning_cost=dict(c['plan_cost']),plan_horizon_histogram=dict(c['plan_hist']),horizon_histogram=dict(c['horizon_hist']),sampled_reward_terms=c['sampled_reward_terms'],depth_counts=[dict(depth=d,**{k:c['depth_counts'][d,k] for k in ['rows','outside_source_range','nonfinite']}) for d in range(1,hp+1)],WM_start_sha=tensor_sha(w0),WM_final_sha=tensor_sha(wm.state_dict()),target_sync_steps=c['sync_steps'],evaluation_QA=c['evaluation_QA'],worker_wall_seconds=c['previous_wall'],last_invocation_seconds=elapsed,profile_update_region_seconds=None if warm_tick is None else time.perf_counter()-warm_tick,profile_update_region_steps=c['step']-1000 if warm_tick else None,environment_queries=dict(c['previous_queries']),source_root=str(src),folder=str(folder),origin='new',resume_count=c['resume_count'],diagnostic_rule=sorted(diagnostic_steps),planning_environment_queries=0,imagined_chains=c['plan_cost']['imagined_chain_origins'])
    write(status_path,result);return result


def copy_source(dst,origin):
    dst.mkdir(parents=True,exist_ok=True);hashes={}
    for name in SOURCE_FILES:
        if not (dst/name).exists():shutil.copy2(origin/name,dst/name)
        assert file_sha(dst/name)==file_sha(origin/name)
        hashes[name]=file_sha(origin/name)
    write(dst/'reuse_provenance.json',dict(original=str(origin),sha256=hashes,new_source_queries=0,new_pretrain_gradients=0))


def prepare():
    configure();cfg=read(CONFIG);out=ROOT/'runs/thermal_planning'/datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True)
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    prior_manifest=read(PRIOR/'amendment_frozen.json')
    for name,h in prior_manifest['source_sha256'].items():assert file_sha(ROOT/name)==h
    assert read(PRIOR/'validation.json')['status']=='pass'
    protected={}
    for directory in [ROOT/'modular_rl',ROOT/'notebooks',PRIOR,ROOT/'runs/thermal_response',ROOT/'runs/mountaincar_adaptive']:
        for p in directory.rglob('*'):
            if p.is_file():protected[str(p)]=file_sha(p)
    for p in [ROOT/'AGENTS.md',*list((ROOT/'experiments').glob('thermal*')),ROOT/'experiments/mountaincar_adaptive.py']:
        if p.is_file():protected[str(p)]=file_sha(p)
    write(out/'protected_sha256.json',protected);write(out/'config.json',cfg)
    write(out/'prior_selection_history.json',read(PRIOR/'selection_frozen.json'))
    # Existing reset generation is seed+role_offset+episode. Compare actual vectors.
    prior_seeds=list(range(20261025,20261031));existing=set(range(72001,72011))|set(range(930001,930011))|set(range(940001,940011))
    namespace=[]
    for seed in prior_seeds+[cfg['profile_seed']]:
        for role,offset,count in [('source',10000,84),('target',20000,251),('probe',70000,5)]:
            for ep in range(count):existing.add(seed+offset+ep);namespace.append(dict(seed=seed,role=role,episode=ep,reset_seed=seed+offset+ep))
    new=cfg['new_evaluation_seeds'];assert not set(new)&existing
    env=environment('short',role='namespace_reset_only');vectors=set()
    for seed in sorted(existing):
        x,_=env.reset(seed=seed);vectors.add(tuple(x))
    initials=[]
    for seed in new:
        x,_=env.reset(seed=seed);assert tuple(x) not in vectors;vectors.add(tuple(x));initials.append(dict(reset_seed=seed,Ti=float(x[0]),Tb=float(x[1]),sin=float(x[2]),cos=float(x[3])))
    env.close();pd.DataFrame(namespace).to_csv(out/'RNG_namespaces.csv',index=False);pd.DataFrame(initials).to_csv(out/'new_evaluation_initial_conditions.csv',index=False)
    status=[];provenance=[]
    for seed in cfg['seeds']:
        for response in ['long','short']:
            source=base.source_folder(PRIOR/'confirmation',seed,response);copy_source(base.source_folder(out/'training',seed,response),source)
            q0=torch.load(source/'Q_initial.pt',weights_only=True);w0=torch.load(source/'WM_pretrained.pt',weights_only=True)['weights']
            for arm,(n,hp,old) in ARMS.items():
                dest=base.source_folder(out/'training',seed,response)/arm
                if old is None:
                    status.append(dict(seed=seed,response=response,arm=arm,real_n=n,planning_horizon=hp,status='not_run',step=0,origin='new',folder=str(dest)));continue
                f=source/old;s=read(f/'status.json');init=read(f/'initialization.json');assert s['status']=='complete' and s['step']==60000
                assert init['Q_sha']==tensor_sha(q0['online'])==init['target_sha'] and init['Q_optimizer_empty'] and init['replay_empty']
                if hp:assert init['WM_sha']==tensor_sha(w0) and init['WM_optimizer_empty']
                cpfiles={}
                for t in DENSE:
                    cp=f/f'checkpoint_{t}.pt';assert cp.exists();cpfiles[str(cp)]=file_sha(cp)
                provenance.append(dict(seed=seed,response=response,arm=arm,real_n=n,planning_horizon=hp,folder=str(f),original_arm=old,status_sha256=file_sha(f/'status.json'),initialization_sha256=file_sha(f/'initialization.json'),checkpoint_sha256=cpfiles,source=str(source),source_reuse='same prior source/split/train-only scale/Q0/selected WM0; source fit0'))
                dest.mkdir(parents=True,exist_ok=True)
                status.append(dict(seed=seed,response=response,arm=arm,real_n=n,planning_horizon=hp,status='cached_complete',step=60000,origin='cached',folder=str(f),evaluation_dest=str(dest),counts=s['counts'],source_root=str(source)))
    write(out/'run_status.json',status);write(out/'cache_provenance.json',provenance)
    science=[Path(__file__),CONFIG,Path(base.__file__),ROOT/'experiments/thermal_response.py',ROOT/'experiments/thermal_sweep.py',ROOT/'experiments/mountaincar_adaptive.py']
    frozen=out/'source_frozen';frozen.mkdir()
    for p in science:shutil.copy2(p,frozen/p.name)
    manifest=dict(frozen_at=now(),post_hoc=True,independent_new_learner_seeds=False,base_HEAD=head,branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),prior_run=str(PRIOR),prior_manifest_sha256=file_sha(PRIOR/'amendment_frozen.json'),prior_selection_sha256=file_sha(PRIOR/'selection_frozen.json'),new_results_seen=False,config=cfg,source_sha256={str(p.relative_to(ROOT)):file_sha(p) for p in science},base_config=read(base.CONFIG),new_evaluation_initial_conditions_sha256=file_sha(out/'new_evaluation_initial_conditions.csv'),namespace_collisions=0,actual_initial_vector_collisions=0,order='seed ascending, long then short, R1P10 then R10P10; cached new-list evaluation first',primary='long R10P10−R10P1, new-list dense AUC/60000',statistics='paired same learner seeds3 raw/mean/sampleSD/n_seeds/positive; no p/CI; no new seed independence',no_selection='real/planning1/10, beta1 and all seeds fixed; new evaluation never tunes',planning='logged first action, subsequent current online greedy argmax; sequential predicted state, no factual futures; K1/beta1/64 origin targets; min(Hp,240-minute); TimeLimit bootstrap',prior_failures='Transition.to_batch numpy.bool path vs direct tensor replay; MC terminated-only vs DDQN bootstrap TimeLimit explicitly audited',protected_files=len(protected),created=now())
    write(out/'manifest_frozen.json',manifest);write(out/'manifest_sha256.json',dict(sha256=file_sha(out/'manifest_frozen.json')))
    base.log(f'PREPARED {out}');return out


def profile(out):
    configure();out=Path(out);cfg=read(out/'config.json');seed=cfg['profile_seed'];source=base.source_folder(out/'training',cfg['seeds'][0],'long');dest=base.source_folder(out/'profile',seed,'long');copy_source(dest,source)
    results=[train_cell(out/'profile',seed,'long',arm,read(base.CONFIG),7200,steps=4000,profile=True) for arm in NEW_ARMS]
    rates=[s['profile_update_region_seconds']/s['profile_update_region_steps'] for s in results]
    estimate=1.3*6*60000*sum(rates)+12*15+36*11*2400*.00018+120
    decision=dict(frozen_at=now(),estimated_worker_seconds=estimate,cap_seconds=7200,profile_seconds=sum(s['worker_wall_seconds'] for s in results),results=results,profile_seed=seed,Q0_WM0_source_seed=cfg['seeds'][0],control_evaluation_queries=0,selection='timing only; no budget/seed/horizon changes; cap yields explicit partial/not_run',expected_finish_KST=(datetime.now(ZoneInfo('Asia/Seoul'))+timedelta(seconds=estimate)).isoformat())
    write(out/'profile_timing.json',decision);base.log(f'PROFILE estimated {estimate:.1f}s; finish {decision["expected_finish_KST"]}');return decision


def cached_evaluate(out,s):
    dest=Path(s['evaluation_dest']);file=dest/'new_evaluation.csv'
    if file.exists():return
    q=make_learner(s['seed'],read(base.CONFIG));rows=[];receipts=[]
    for t in DENSE:
        cp=Path(s['folder'])/f'checkpoint_{t}.pt';weights=torch.load(cp,weights_only=True);q.online_model.load_state_dict(weights['online']);before=tensor_sha(q.online_model.state_dict())
        rr,_=evaluate(q.online_model,s['response'],list(range(980001,980011)),role='new_evaluation');assert before==tensor_sha(q.online_model.state_dict())
        for r in rr:r.update(seed=s['seed'],response=s['response'],arm=s['arm'],real_n=s['real_n'],planning_horizon=s['planning_horizon'],step=t,evaluation='new_evaluation')
        rows+=rr;receipts.append(dict(step=t,path=str(cp),sha256=file_sha(cp),evaluation_noninterference=True))
    pd.DataFrame(rows).to_csv(file,index=False);write(dest/'new_evaluation_provenance.json',receipts)


def worker(out):
    configure();out=Path(out);manifest=read(out/'manifest_frozen.json');cfg=manifest['config']
    assert file_sha(out/'manifest_frozen.json')==read(out/'manifest_sha256.json')['sha256']
    for p,h in manifest['source_sha256'].items():assert file_sha(ROOT/p)==h
    if (out/'worker_completion.json').exists():return read(out/'worker_completion.json')
    assert read(out/'smoke_validation.json')['status']=='pass'
    ledger=read(out/'worker_receipts.json') if (out/'worker_receipts.json').exists() else []
    if ledger and ledger[-1].get('status')=='active':raise RuntimeError('Account active phase wall receipt before whole-worker restart; do not discard interrupted cost')
    profile_seconds=read(out/'profile_timing.json')['profile_seconds'];statuses=read(out/'run_status.json')
    def remaining():return 7200-profile_seconds-sum(x['seconds'] for x in ledger if 'seconds' in x)
    def phase(name,func):
        start=time.perf_counter();q0=QUERY_COUNTS.copy();receipt=dict(name=name,status='active',started=now());ledger.append(receipt);write(out/'worker_receipts.json',ledger)
        try:result=func();receipt['status']='complete';return result
        except Exception:receipt['status']='failed';raise
        finally:
            receipt.update(seconds=time.perf_counter()-start,environment_queries=dict(QUERY_COUNTS-q0),finished=now());write(out/'worker_receipts.json',ledger)
    phase('cached_new_list_evaluation',lambda:[cached_evaluate(out,s) for s in statuses if s['origin']=='cached'])
    stopped=False
    for seed in cfg['seeds']:
        for response in ['long','short']:
            for arm in NEW_ARMS:
                index=next(i for i,s in enumerate(statuses) if (s['seed'],s['response'],s['arm'])==(seed,response,arm));s=statuses[index]
                if s['status'] in ['complete','failed']:continue
                if remaining()<20:stopped=True;break
                result=phase(f'{seed}_{response}_{arm}',lambda:train_cell(out/'training',seed,response,arm,read(base.CONFIG),remaining()))
                statuses[index]=result;write(out/'run_status.json',statuses)
                if result['status']=='partial':stopped=True;break
            if stopped:break
        if stopped:break
    queries=Counter()
    for r in ledger:queries.update(r.get('environment_queries',{}))
    summary=dict(status='partial' if stopped else 'complete',completed_at=now(),summed_worker_seconds=profile_seconds+sum(x['seconds'] for x in ledger),profile_included=True,cap_seconds=7200,environment_queries=dict(queries),cached_cells=sum(s['origin']=='cached' for s in statuses),new_complete=sum(s['origin']=='new' and s['status']=='complete' for s in statuses),failed=sum(s['status']=='failed' for s in statuses),partial=sum(s['status']=='partial' for s in statuses),not_run=sum(s['status']=='not_run' for s in statuses),new_source_queries=0,new_pretrain_gradients=0)
    write(out/'worker_completion.json',summary);base.log(f'WORKER {summary}')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','profile','worker']);parser.add_argument('--run',type=Path);a=parser.parse_args()
    if a.mode=='prepare':prepare()
    elif a.mode=='profile':profile(a.run)
    else:worker(a.run)
if __name__=='__main__':
    from experiments import thermal_planning as api
    api.main()
