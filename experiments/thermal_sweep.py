"""Post-hoc n sensitivity, validation selection, then fresh-seed confirmation.

The original thermal experiment is immutable. This adapter reuses its physics,
replay, targets, combined single-Adam update and source-only WM selection.
"""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta
import hashlib
from pathlib import Path
import shutil
import subprocess
import time
from zoneinfo import ZoneInfo
import joblib
import numpy as np
import pandas as pd
import torch
from .thermal_response import *
from . import thermal_response_run as base

OLD = ROOT/'runs/thermal_response/20261017_064239'
CONFIG = Path(__file__).with_name('thermal_sweep_config.json')
COARSE = [0,6000,15000,30000,45000,60000]
DENSE = [0,500,1000,2000,4000,6000,10000,15000,30000,45000,60000]
NS = [1,3,5,10,20,30,60,100]
SOURCE_FILES = ['source.npz','source_split.npz','source_status.json','source_episodes.csv','target_probe.npz','transform.json','WM_initial.pt','WM_pretrained.pt','Q_initial.pt','pretrain_curve.csv','pretrain_WM_metrics.csv','pretrain_status.json']

def file_sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()

def eligible_count(replay,n):
    low=max(0,replay.total-replay.capacity)
    high=replay.total-1 if n==1 else max(replay.total-n,replay.last_boundary)
    return max(0,high-low+1)

def cell_name(algorithm,n):return f'{algorithm}_n{n}'
def folder_for(out,phase,seed,response,arm):return Path(out)/phase/f'seed_{seed}'/response/arm

def old_arm(algorithm,n):
    return ('A_DDQN_1' if n==1 else 'B_DDQN_10') if algorithm=='DDQN' else ('C_Dyna_1' if n==1 else 'D_Dyna_10')

def source_copy(out,seed,response,origin):
    dest=base.source_folder(out,seed,response);dest.mkdir(parents=True,exist_ok=True)
    hashes={}
    for name in SOURCE_FILES:
        src=base.source_folder(origin,seed,response)/name;target=dest/name
        if not target.exists():shutil.copy2(src,target)
        assert file_sha(src)==file_sha(target)
        hashes[name]=file_sha(src)
    write(dest/'reuse_provenance.json',dict(original=str(base.source_folder(origin,seed,response)),sha256=hashes,new_source_queries=0,new_pretrain_gradients=0))

def make_context(root,seed,response,kind,cfg,role):
    c=base.context(root,seed,response,'C' if kind in {'Dyna','C','D','E','F'} else 'A',cfg,role)
    if kind=='F':
        tf=read(base.source_folder(root,seed,response)/'transform.json')
        # Separate fixed RNG; make_world adds90, fork_rng restores the Q RNG.
        c['wm']=make_world(seed+800000,tf['delta_scale'])
        c['wm_opt']=torch.optim.Adam(c['wm'].parameters(),lr=cfg['WM_lr'],foreach=False)
    c.update(horizon_hist=Counter(),diagnostics=[],WM_diagnostics=[],skipped_Q=0,sampled_reward_terms=0,diagnostic_backward=0)
    return c

def stats(x,prefix):
    a=np.asarray(x,dtype=float).reshape(-1)
    return {prefix+'_mean':float(a.mean()),prefix+'_var':float(a.var()),**{prefix+f'_q{q}':float(np.quantile(a,q/100)) for q in [0,25,50,75,100]}}

def batch_diagnostics(trace,batch,ids,replay,n,gamma,step):
    """No model calls, gradients, RNG consumption or optimizer mutation."""
    d=trace['real'];h=d['horizon'];rewards=d['reward']
    if rewards.ndim==1:rewards=rewards[:,None]
    discounted=(rewards*gamma**np.arange(rewards.shape[1])[None,:]).sum(1)
    boot=gamma**h*d['next_value']
    terminated=d['terminated'] if d['terminated'].ndim==1 else d['terminated'][np.arange(len(h)),h-1]
    boot=np.where(terminated,0,boot)
    gr=trace['real_gradient'];total=trace['total_gradient'];gp=total-gr
    nr=float(np.linalg.norm(gr));np_=float(np.linalg.norm(gp));nt=float(np.linalg.norm(total))
    row=dict(step=step,n=n,batch_rows=len(ids),eligible_TD1=eligible_count(replay,1),eligible_real_n=eligible_count(replay,n),full_fraction=float((h==n).mean()),boundary_short_fraction=float((h<n).mean()),nominal_gamma_n=gamma**n,real_gradient_norm=nr,extra_gradient_norm=np_,combined_gradient_norm=nt,gradient_cosine=None if nr==0 or np_==0 else float(np.dot(gr,gp)/(nr*np_)),clipping_ratio=min(1.,10/(nt+1e-6)),actual_reward_terms=int(h.sum()),coverage='actual prespecified update')
    for x,name in [(h,'m'),(gamma**h,'gamma_m'),(replay.total-1-ids,'origin_age'),(replay.minute[ids%replay.capacity],'episode_minute'),(discounted,'reward_term'),(boot,'bootstrap_term'),(d['target'],'real_target'),(d['target']-d['prediction'],'real_td_error'),(d['prediction'],'Q_selected')]:row.update(stats(x,name))
    if trace['plan'] is not None:
        p=trace['plan'];row.update(stats(p['target'],'extra_target'));row.update(stats(p['target']-p['prediction'],'extra_td_error'))
    return row

def wm_diagnostics(wm,opt,initial,step):
    return dict(step=step,parameter_L2=float(sum((p.detach()-initial[k]).double().square().sum() for k,p in wm.named_parameters()).sqrt()),weights_SHA=tensor_sha(wm.state_dict()),optimizer_SHA=tensor_sha(opt.state_dict()),optimizer_steps=0 if not opt.state else int(next(iter(opt.state.values()))['step']),factual_fit_rows=(0 if not opt.state else int(next(iter(opt.state.values()))['step'])*128))

def train_cell(root,seed,response,kind,n,cfg,arm,checkpoints,seeds,role,remaining,steps=60000,profile=False):
    folder=base.source_folder(root,seed,response)/arm;folder.mkdir(parents=True,exist_ok=True)
    status_path=folder/'status.json'
    if status_path.exists() and read(status_path)['status']=='complete':return read(status_path)
    tick=time.perf_counter();queries=QUERY_COUNTS.copy();resume=folder/'resume.joblib'
    c=joblib.load(resume) if resume.exists() else make_context(root,seed,response,kind,cfg,'profile' if profile else 'target_training')
    torch.set_rng_state(c['torch_rng']);initial_step=c['step'];q=c['learner'];wm=c['wm'];freeze=kind=='E'
    checkpoint0=folder/'checkpoint_0.pt'
    initial_wm=(torch.load(checkpoint0,weights_only=True)['wm'] if checkpoint0.exists() else deepcopy(wm.state_dict())) if wm is not None else None
    wm_start=None if wm is None else tensor_sha(initial_wm)
    wmopt_start=tensor_sha({}) if wm is None else tensor_sha(torch.optim.Adam(wm.parameters(),lr=cfg['WM_lr'],foreach=False).state_dict())
    src=base.source_folder(root,seed,response);source=dict(np.load(src/'source.npz'));val=np.load(src/'source_split.npz')['validation'];probe=dict(np.load(src/'target_probe.npz'))
    status='complete';reason=None;warm_tick=None
    # Trace the first actual update and the first update at/after each fixed checkpoint.
    diagnostics_at={512,*[max(512,4*((t+3)//4)) for t in checkpoints if t>0]}
    def assess():
        before=base.fingerprint(c);rows,curves=evaluate(q.online_model,response,seeds,role=role,curves=c['step']==steps)
        for row in rows:row.update(seed=seed,response=response,arm=arm,n=n,kind=kind,step=c['step'])
        for row in curves:row.update(seed=seed,response=response,arm=arm,n=n,kind=kind,step=c['step'])
        c['evaluations']+=rows;c['evaluation_curves']+=curves
        assert before==base.fingerprint(c)
        c['evaluation_QA'].append(dict(step=c['step'],unchanged=True,fingerprint=before))
    def wm_assess():
        if wm is None:return
        c['wm_metrics']+=world_metrics(wm,source,val,'source_validation',c['step'])+world_metrics(wm,probe,np.ones(len(probe['action']),bool),'target_probe',c['step'])
        c['WM_diagnostics'].append(wm_diagnostics(wm,c['wm_opt'],initial_wm,c['step']))
    if initial_step==0:
        base.checkpoint(folder,c,0)
        write(folder/'initialization.json',dict(Q_sha=tensor_sha(q.online_model.state_dict()),target_sha=tensor_sha(q.target_model.state_dict()),Q_optimizer_empty=not q.optimizer.state,replay_empty=len(c['replay'])==0,WM_sha=wm_start,WM_optimizer_empty=wm is None or not c['wm_opt'].state,initial_obs=c['obs'].tolist(),rng={k:v.bit_generator.state for k,v in c['rng'].items()},kind=kind,n=n,random_WM_rng_seed=seed+800090 if kind=='F' else None))
        if not profile:assess();wm_assess()
    for t in range(initial_step+1,steps+1):
        if time.perf_counter()-tick>remaining-15:status='partial';reason='worker_wall_cap';break
        obs=c['obs'];eps=1-(1-cfg['epsilon_final'])*min(1.,(t-1)/(60000*.2))
        with torch.no_grad():values=q.online_model(obs).values.q[0].numpy()
        random=bool(c['rng']['behavior'].random()<eps);a=int(c['rng']['behavior'].integers(2)) if random else int(values.argmax())
        with torch.no_grad():pred=wm.predict(obs[None,:],np.array([a])).next_observation[0,:2].numpy() if wm is not None else np.full(2,np.nan)
        nxt,r,term,trunc,_=c['env'].step(a)
        c['replay'].add(obs,a,r,nxt,term,trunc,0,c['episode'],c['minute'])
        c['interactions'].append(dict(step=t,episode=c['episode'],minute=c['minute'],Ti=float(obs[0]),Tb=float(obs[1]),sin=float(obs[2]),cos=float(obs[3]),action=a,reward=r,next_Ti=float(nxt[0]),next_Tb=float(nxt[1]),next_sin=float(nxt[2]),next_cos=float(nxt[3]),terminated=term,truncated=trunc,epsilon=eps,random_branch=random,greedy_action=int(values.argmax()),prequential_Ti_error=float(abs(pred[0]-nxt[0])),prequential_Tb_error=float(abs(pred[1]-nxt[1]))))
        if wm is not None and not freeze and len(c['replay'])>=128 and t%4==0:
            batch,wids=c['replay'].sample(c['rng']['wm'],128);loss=wm.learn_delta(batch,c['wm_opt']);c['counts']['WM_gradients']+=1
            c['wm_updates'].append(dict(step=t,loss=loss,optimizer_step=int(next(iter(c['wm_opt'].state.values()))['step']),factual_min_id=int(wids.min()),factual_max_id=int(wids.max())))
        if t>=cfg['learning_starts'] and t%4==0:
            if eligible_count(c['replay'],n)<64:c['skipped_Q']+=1
            else:
                batch,ids=c['replay'].sample(c['rng']['real'],64,n);plan=None;pqa=None;keep=t in diagnostics_at
                if wm is not None or kind=='G':
                    factual,pids=c['replay'].sample(c['rng']['plan'],64)
                    if kind=='G':plan=factual
                    else:
                        plan,flags,raw=planning(wm,factual,pids,c['replay'],c['source_range'])
                        for key,value in flags.items():c['counts'][key]+=value
                        c['counts']['imagined_transitions']+=64
                        if keep:pqa=dict(origin_ids=pids,origins=factual.observation.numpy(),actions=factual.action.numpy(),raw_next=raw,WM_weights=deepcopy(wm.state_dict()),WM_SHA_before=tensor_sha(wm.state_dict()))
                if keep:
                    before=deepcopy(q.online_model.state_dict());target=deepcopy(q.target_model.state_dict());opt_before=deepcopy(q.optimizer.state_dict())
                update,trace=combined_update(q,batch,plan,keep);c['counts']['Q_Adam']+=1;c['counts']['real_backward']+=1;c['counts']['planning_backward']+=int(plan is not None)
                h=batch.horizon.numpy() if isinstance(batch,SequenceBatch) else np.ones(64,int)
                c['horizon_hist'].update(h.tolist());c['sampled_reward_terms']+=int(h.sum())
                c['updates'].append(dict(step=t,n=n,eligible_TD1=eligible_count(c['replay'],1),eligible_real_n=eligible_count(c['replay'],n),m_sum=int(h.sum()),full_rows=int((h==n).sum()),short_boundary_rows=int((h<n).sum()),**update))
                if keep:
                    if pqa is not None:pqa['WM_SHA_after']=tensor_sha(wm.state_dict());assert pqa['WM_SHA_before']==pqa['WM_SHA_after']
                    trace.update(step=t,Q_before=before,Q_after=deepcopy(q.online_model.state_dict()),target_weights=target,optimizer_before=opt_before,optimizer_after=deepcopy(q.optimizer.state_dict()),real_ids=ids,real_batch=batch,planning_batch=plan,planning=pqa,extra_factual_ids=pids if kind=='G' else None)
                    c['qa'].append(trace);c['diagnostics'].append(batch_diagnostics(trace,batch,ids,c['replay'],n,cfg['gamma'],t))
        if t%500==0:q.sync_target();c['sync_steps'].append(t)
        c['step']=t;c['obs']=nxt;c['minute']+=1
        if term or trunc:
            assert not term and c['minute']==240
            c['episode']+=1;c['minute']=0;c['obs'],_=c['env'].reset(seed=seed+20000+c['episode'])
        if t==1000:warm_tick=time.perf_counter()
        if not profile and t in checkpoints:
            base.checkpoint(folder,c,t);assess();wm_assess()
        if not profile and (t%15000==0 or t in checkpoints):
            c['torch_rng']=torch.get_rng_state().clone();joblib.dump(c,resume,compress=3)
            base.log(f'{seed} {response} {arm} {t}/{steps}, wall {time.perf_counter()-tick:.1f}s')
    base.checkpoint(folder,c,'final');c['torch_rng']=torch.get_rng_state().clone();joblib.dump(c,resume,compress=3)
    for key,name in [('interactions','interactions.csv.gz'),('updates','Q_updates.csv.gz'),('wm_updates','WM_updates.csv.gz'),('evaluations','evaluation.csv'),('evaluation_curves','final_evaluation_curves.csv'),('wm_metrics','WM_metrics.csv'),('diagnostics','batch_diagnostics.csv'),('WM_diagnostics','WM_diagnostics.csv')]:pd.DataFrame(c[key]).to_csv(folder/name,index=False)
    joblib.dump(c['qa'],folder/'actual_batch_QA.joblib',compress=3)
    result=dict(status=status,reason=reason,seed=seed,response=response,arm=arm,kind=kind,n=n,step=c['step'],planned_steps=steps,new_interactions=c['step']-initial_step,counts=c['counts'],WM_start_sha=wm_start,WM_final_sha=None if wm is None else tensor_sha(wm.state_dict()),WM_optimizer_start_sha=wmopt_start,WM_optimizer_final_sha=None if wm is None else tensor_sha(c['wm_opt'].state_dict()),WM_frozen=freeze,target_sync_steps=c['sync_steps'],evaluation_QA=c['evaluation_QA'],horizon_histogram=dict(c['horizon_hist']),sampled_reward_terms=c['sampled_reward_terms'],Q_skips=c['skipped_Q'],planning_environment_queries=0,imagined_chains=0,extra_diagnostic_backwards=0,diagnostic_rule=sorted(diagnostics_at),worker_wall_seconds=time.perf_counter()-tick,profile_update_region_seconds=None if warm_tick is None else time.perf_counter()-warm_tick,profile_update_region_steps=c['step']-1000 if warm_tick else None,environment_queries=dict(QUERY_COUNTS-queries),source_root=str(src),folder=str(folder),origin='new')
    write(status_path,result);return result

def eval_checkpoints(folder,dest,seed,response,kind,n,seeds,role):
    path=dest/f'{role}.csv'
    if path.exists():return pd.read_csv(path)
    cfg=read(base.CONFIG);q=make_learner(seed,cfg);rows=[];receipts=[]
    for step in COARSE:
        cp=folder/f'checkpoint_{step}.pt';weights=torch.load(cp,weights_only=True);q.online_model.load_state_dict(weights['online']);before=tensor_sha(q.online_model.state_dict())
        rr,_=evaluate(q.online_model,response,seeds,role=role)
        assert before==tensor_sha(q.online_model.state_dict())
        for r in rr:r.update(seed=seed,response=response,kind=kind,n=n,step=step)
        rows+=rr;receipts.append(dict(step=step,path=str(cp),sha256=file_sha(cp)))
    dest.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(path,index=False);write(dest/f'{role}_provenance.json',receipts)
    return pd.DataFrame(rows)

def auc_rows(df,label):
    rows=[]
    for (seed,response,kind,n),g in df.groupby(['seed','response','kind','n']):
        means=g.groupby('step').reward_per_minute.mean().sort_index()
        assert means.index.tolist()==COARSE
        rows.append(dict(seed=int(seed),response=response,kind=kind,n=int(n),AUC=float(np.trapezoid(means,means.index)/60000),evaluation=label))
    return pd.DataFrame(rows)

def select_n(validation_auc):
    assert set(validation_auc.evaluation)=={'validation'}
    means=validation_auc.groupby(['response','kind','n']).AUC.mean().reset_index();rows=[]
    for (response,kind),g in means.groupby(['response','kind']):
        assert sorted(g.n.tolist())==NS
        best=g.sort_values(['AUC','n'],ascending=[False,True]).iloc[0]
        plus=g[g.n>1].sort_values(['AUC','n'],ascending=[False,True]).iloc[0]
        rows.append(dict(response=response,kind=kind,n_best=int(best.n),n_plus=int(plus.n),best_validation_AUC=float(best.AUC),plus_validation_AUC=float(plus.AUC)))
    return rows

def prepare():
    configure();cfg=read(CONFIG);out=ROOT/'runs/thermal_sweep'/datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True)
    old=read(OLD/'manifest_frozen.json');assert old['config']['actual_steps']==60000
    for p,h in old['source_sha256'].items():assert file_sha(ROOT/p)==h,(p,'original code changed')
    source_paths=[Path(__file__),CONFIG,Path(base.__file__),Path(__file__).with_name('thermal_response.py'),ROOT/'experiments/mountaincar_adaptive.py']
    write(out/'original_frozen_manifest.json',old);write(out/'config.json',cfg)
    protected={str(p):file_sha(p) for p in (ROOT/'modular_rl').rglob('*.py')}
    for root in [OLD,ROOT/'runs/mountaincar_adaptive',ROOT/'notebooks']:
        for p in root.rglob('*'):
            if p.is_file():protected[str(p)]=file_sha(p)
    for p in [ROOT/'AGENTS.md',Path(base.__file__),base.CONFIG,Path(__file__).with_name('thermal_response.py')]:protected[str(p)]=file_sha(p)
    write(out/'protected_sha256.json',protected)
    # Inspect existing actual target statuses, including all run namespaces.
    used=set();examined=[]
    for p in (ROOT/'runs').rglob('status.json'):
        try:s=read(p)
        except (ValueError,OSError):continue
        if s.get('step',0)>0 and 'seed' in s:used.add(int(s['seed']));examined.append(str(p))
    start=20261028
    while any(s in used for s in range(start,start+3)):start+=1
    cfg['confirmation_seeds']=list(range(start,start+3));write(out/'config.json',cfg)
    oldseeds=old['config']['seeds'];alltraining=oldseeds+cfg['confirmation_seeds'];namespace=[];training_resets=set()
    for seed in alltraining:
        for name,offset,length in [('source',10000,84),('target',20000,251),('probe',70000,5)]:
            for ep in range(length):training_resets.add(seed+offset+ep);namespace.append(dict(training_seed=seed,role=name,episode=ep,reset_seed=seed+offset+ep))
    for s in old['config']['evaluation_seeds']:training_resets.add(s);namespace.append(dict(training_seed=None,role='reference',episode=None,reset_seed=s))
    evaluation_seeds=cfg['validation_seeds']+cfg['holdout_seeds'];assert len(set(evaluation_seeds))==20 and not set(evaluation_seeds)&training_resets
    env=environment('short',role='namespace_check');initial=[]
    existing_initial={}
    for seed in sorted(training_resets):
        x,_=env.reset(seed=seed);existing_initial[tuple(x)]=seed
    for name,seeds in [('validation',cfg['validation_seeds']),('holdout',cfg['holdout_seeds'])]:
        for s in seeds:
            x,_=env.reset(seed=s);assert tuple(x) not in existing_initial;existing_initial[tuple(x)]=s
            initial.append(dict(role=name,reset_seed=s,Ti=float(x[0]),Tb=float(x[1]),sin=float(x[2]),cos=float(x[3])))
    env.close();pd.DataFrame(initial).to_csv(out/'evaluation_initial_conditions.csv',index=False);pd.DataFrame(namespace).to_csv(out/'RNG_namespaces.csv',index=False)
    audit=[]
    for seed in oldseeds:
        for response in RESPONSES:
            source_copy(out/'grid',seed,response,OLD)
            Q0=read(base.source_folder(OLD,seed,response)/'pretrain_status.json')['Q_initial_sha'];WM0=read(base.source_folder(OLD,seed,response)/'pretrain_status.json')['selected_weights_sha']
            for kind in ['DDQN','Dyna']:
                for n in [1,10]:
                    folder=base.source_folder(OLD,seed,response)/old_arm(kind,n);s=read(folder/'status.json');init=read(folder/'initialization.json')
                    assert s['status']=='complete' and s['step']==60000 and init['Q_sha']==Q0 and init['Q_optimizer_empty'] and init['replay_empty']
                    if kind=='Dyna':assert init['WM_sha']==WM0 and init['WM_optimizer_empty']
                    cp={str(t):file_sha(folder/f'checkpoint_{t}.pt') for t in COARSE}
                    audit.append(dict(seed=seed,response=response,kind=kind,n=n,original=str(folder),status_SHA=file_sha(folder/'status.json'),checkpoint_SHA=cp,equivalent=True,source_transform_WM_Q_reused=True))
    write(out/'cache_equivalence.json',audit)
    known=pd.read_csv(OLD/'results_summary.csv').to_dict('records')
    amendment=dict(frozen_at=now(),git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),post_hoc_followup=True,previous_results_seen=known,previous_manifest_sha=file_sha(OLD/'manifest_frozen.json'),new_results_seen=False,config=cfg,source_sha256={str(p.relative_to(ROOT)):file_sha(p) for p in source_paths},selection='validation mean coarse AUC across balanced exploration training seeds; exact ties smaller n; common n*=long Dyna n_plus; no test inputs',reference='old72001..72010, report only',confirmation='fresh learner seeds, dense holdout AUC primary; no n reselection',statistics='paired learning-seed raw/mean/sampleSD/n; no p values or intervals',diagnostics='first update512 and first multiple4 at/after each frozen checkpoint; gradient difference from existing actual backwards; no additional backward',rollout='first confirmation seed target_probe.npz; episode minute0/10/20/... with complete30 factual steps, same origins allH; WM0 vsDfinal; no new env queries',order='grid seed ascending, short/long, DDQN/Dyna, n ascending; confirmation seed then short/long A/B/C/D; ablation seed then long E/F/G',budget='profile n100 DDQN/Dyna separate seed/RNG, estimate105cells conservatively including eval/source; choose3exploration seeds if<=21600 else first2 before new Q outcomes',old_training_seeds_used=sorted(used),prior_status_files_examined=examined,RNG_collision_check='actual reset seed namespaces and float32 initial vectors disjoint validation/holdout vs source/train/probe/reference; within training consecutive episode reset streams overlap by original convention, not independent episodes',no_policy_control_inference='fully observed stationary thermal lag, not puredeadtime; uncorrected offpolicy; known phase/reward hybrid; 1stepplanning no long-policy comparator; no energy penalty')
    write(out/'amendment_frozen.json',amendment);write(out/'amendment_sha256.json',dict(sha256=file_sha(out/'amendment_frozen.json')))
    freeze=out/'source_frozen';freeze.mkdir()
    for p in source_paths:shutil.copy2(p,freeze/p.name)
    write(out/'preflight.json',dict(created=now(),protected_files=len(protected),previous_run=str(OLD),confirmation_seeds=cfg['confirmation_seeds'],evaluation_reset_collisions=0,actual_initial_state_collisions=0,environment_queries=dict(QUERY_COUNTS)))
    base.log(f'prepared {out}');return out

def profile(out):
    configure();out=Path(out);cfg=read(out/'config.json');oldcfg=read(base.CONFIG);seed=20390001
    f=base.source_folder(out/'profile',seed,'long');f.mkdir(parents=True,exist_ok=True)
    origin=base.source_folder(OLD,20261025,'long')
    for name in SOURCE_FILES:shutil.copy2(origin/name,f/name)
    q=make_learner(seed,oldcfg);torch.save(dict(online=q.online_model.state_dict(),target=q.target_model.state_dict(),optimizer=q.optimizer.state_dict()),f/'Q_initial.pt')
    results=[]
    for kind in ['DDQN','Dyna']:results.append(train_cell(out/'profile',seed,'long',kind,100,oldcfg,cell_name(kind,100),[],[],'profile_evaluation',1000,steps=4000,profile=True))
    # 30% overhead margin on steady update timing; explicit serialization/eval reserve.
    rates={r['kind']:r['profile_update_region_seconds']/r['profile_update_region_steps'] for r in results}
    estimate=1.3*60000*(36*rates['DDQN']+69*rates['Dyna'])+105*12+24*6*2400*.00012+6*15+600
    seeds=[20261025,20261026,20261027] if estimate<=21600 else [20261025,20261026]
    decision=dict(frozen_at=now(),exploration_seeds=seeds,confirmation_seeds=cfg['confirmation_seeds'],estimated_105_seconds=estimate,estimate_formula='1.3*60k*(36DDQN+69Dyna) steady n100 rates +105*12 serialization +cached24*6*2400*.00012 validation +6*15 source +600 reserve; Dyna rate conservatively used for all confirmation/ablations',rates=rates,results=results,fallback=len(seeds)==2,cap_seconds=21600,chosen_new_training_cells=24*len(seeds)+33,expected_worker_finish_KST=(datetime.now(ZoneInfo('Asia/Seoul'))+timedelta(seconds=estimate if len(seeds)==3 else estimate*81/105)).isoformat(),selection='timing only; no profile policy evaluation',amendment_sha=file_sha(out/'amendment_frozen.json'))
    write(out/'timing_decision_frozen.json',decision);write(out/'timing_decision_sha256.json',dict(sha256=file_sha(out/'timing_decision_frozen.json')));base.log(str(decision));return decision

def worker(out):
    configure();out=Path(out);cfg=read(out/'config.json');oldcfg=read(base.CONFIG);decision=read(out/'timing_decision_frozen.json');tick=time.perf_counter();query0=QUERY_COUNTS.copy()
    receipts=read(out/'worker_receipts.json') if (out/'worker_receipts.json').exists() else [];statuses=read(out/'run_status.json') if (out/'run_status.json').exists() else []
    spent=sum(r['seconds'] for r in receipts)+sum(r['worker_wall_seconds'] for r in decision['results'])
    def remaining():return 21600-spent-(time.perf_counter()-tick)
    def save(s,phase):
        s=deepcopy(s);s['phase']=phase
        statuses[:]=[x for x in statuses if (x['phase'],x['seed'],x['response'],x['arm'])!=(phase,s['seed'],s['response'],s['arm'])];statuses.append(s);write(out/'run_status.json',statuses)
    def receipt(name,begin,queries):
        receipts.append(dict(phase=name,seconds=time.perf_counter()-begin,environment_queries=dict(QUERY_COUNTS-queries)));write(out/'worker_receipts.json',receipts)
    # Full balanced grid; no outcome-dependent cell ordering.
    allval=[];allref=[];begin=time.perf_counter();qstart=QUERY_COUNTS.copy()
    for seed in decision['exploration_seeds']:
        for response in RESPONSES:
            for kind in ['DDQN','Dyna']:
                for n in NS:
                    arm=cell_name(kind,n);dest=folder_for(out,'grid',seed,response,arm)
                    if n in [1,10]:
                        original=base.source_folder(OLD,seed,response)/old_arm(kind,n);s=read(original/'status.json');s.update(arm=arm,kind=kind,n=n,origin='cached',folder=str(original),status_SHA=file_sha(original/'status.json'),new_interactions=0,worker_wall_seconds=0)
                        ref=pd.read_csv(original/'evaluation.csv');ref['kind']=kind;ref['n']=n
                        save(s,'grid')
                    else:
                        if remaining()<20:raise TimeoutError('worker cap before grid cell')
                        s=train_cell(out/'grid',seed,response,kind,n,oldcfg,arm,COARSE,cfg['reference_seeds'],'reference_evaluation',remaining());save(s,'grid')
                        if s['status']!='complete':raise TimeoutError('partial grid cell')
                        original=dest;ref=pd.read_csv(dest/'evaluation.csv')
                    allref.append(ref)
                    allval.append(eval_checkpoints(original,dest,seed,response,kind,n,cfg['validation_seeds'],'validation'))
    reference=pd.concat(allref,ignore_index=True);validation=pd.concat(allval,ignore_index=True)
    reference.to_csv(out/'grid_reference_evaluation.csv',index=False);validation.to_csv(out/'grid_validation_evaluation.csv',index=False)
    auc_rows(reference,'reference').to_csv(out/'grid_reference_AUC.csv',index=False)
    val_auc=auc_rows(validation,'validation');val_auc.to_csv(out/'selection_input_validation.csv',index=False)
    selection=select_n(val_auc);nstar=next(r['n_plus'] for r in selection if r['response']=='long' and r['kind']=='Dyna')
    frozen=dict(frozen_at=now(),n_star=nstar,rows=selection,input_path=str(out/'selection_input_validation.csv'),input_sha256=file_sha(out/'selection_input_validation.csv'),initial_conditions_sha256=file_sha(out/'evaluation_initial_conditions.csv'),selector_code_sha256=file_sha(Path(__file__)),exploration_seeds=decision['exploration_seeds'],confirmation_seeds=cfg['confirmation_seeds'],allowed_input_role='validation only',holdout_inspected=False)
    if (out/'selection_frozen.json').exists():assert read(out/'selection_frozen.json')==frozen or read(out/'selection_frozen.json')['input_sha256']==frozen['input_sha256']
    else:write(out/'selection_frozen.json',frozen)
    write(out/'selection_sha256.json',dict(sha256=file_sha(out/'selection_frozen.json')));receipt('grid_and_validation',begin,qstart)
    base.log(f'FROZEN common n*={nstar}; independent confirmation begins')
    for seed in cfg['confirmation_seeds']:
        for response in RESPONSES:
            begin=time.perf_counter();qstart=QUERY_COUNTS.copy()
            base.seed_data(out/'confirmation',seed,response,oldcfg);base.pretrain(out/'confirmation',seed,response,oldcfg);receipt(f'source_{seed}_{response}',begin,qstart)
            for kind in ['A','B','C','D']:
                begin=time.perf_counter();qstart=QUERY_COUNTS.copy();n=1 if kind in 'AC' else nstar
                s=train_cell(out/'confirmation',seed,response,kind,n,oldcfg,kind,DENSE,cfg['holdout_seeds'],'holdout',remaining());save(s,'confirmation');receipt(f'confirmation_{seed}_{response}_{kind}',begin,qstart)
                if s['status']!='complete':raise TimeoutError('partial confirmation cell')
    for seed in cfg['confirmation_seeds']:
        for kind in ['E','F','G']:
            begin=time.perf_counter();qstart=QUERY_COUNTS.copy()
            s=train_cell(out/'confirmation',seed,'long',kind,nstar,oldcfg,kind,DENSE,cfg['holdout_seeds'],'holdout',remaining());save(s,'ablation');receipt(f'ablation_{seed}_{kind}',begin,qstart)
            if s['status']!='complete':raise TimeoutError('partial ablation cell')
    write(out/'worker_completion.json',dict(status='complete',completed_at=now(),new_elapsed_seconds=time.perf_counter()-tick,summed_worker_seconds=spent+time.perf_counter()-tick,cap_seconds=21600,environment_queries=dict(QUERY_COUNTS-query0),new_training_cells=sum(s['origin']=='new' for s in statuses),cached_cells=sum(s['origin']=='cached' for s in statuses),selection_sha256=file_sha(out/'selection_frozen.json')))
    base.log('all requested training cells complete')

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','profile','worker']);p.add_argument('--run',type=Path);a=p.parse_args()
    if a.mode=='prepare':prepare()
    elif a.mode=='profile':profile(a.run)
    else:worker(a.run)

if __name__=='__main__':
    # Joblib must retain the canonical package module, never __main__.
    from experiments import thermal_sweep as api
    api.main()
