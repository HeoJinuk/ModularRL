"""Freeze, profile and run the prespecified physical-response DDQN experiment."""
import argparse
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import inspect
import json
import shutil
import subprocess
import time
from zoneinfo import ZoneInfo
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.linalg import expm
import scipy
import torch
from torch import nn
from . import thermal_response as core
from .thermal_response import (ROOT,read,write,sha,now,configure,tensor_sha,ARMS,EXTRA,RESPONSES,QUERY_COUNTS,matrices,environment,collect,make_world,make_learner,ThermalReplay,world_metrics,evaluate,planning,combined_update)

CONFIG=Path(__file__).with_name('thermal_response_config.json')
SCIENCE=[Path(core.__file__),Path(__file__),CONFIG,ROOT/'experiments/mountaincar_adaptive.py']

def log(s):print(f'[{now()}] {s}',flush=True)
def source_folder(out,seed,response):return Path(out)/f'seed_{seed}'/response


def physics(out):
    rows=[];summary=[]
    for response,cb in RESPONSES.items():
        for h in [1.,1.2]:
            a,b,ad,bd=matrices(cb,h);eigen=np.linalg.eigvals(a)
            assert np.all(eigen.real<0) and np.max(np.abs(np.linalg.eigvals(ad)))<1
            eq=-np.linalg.solve(a,b@np.array([1,15]));np.testing.assert_allclose(eq,[15+12/h,21+12/h],atol=1e-12)
            np.testing.assert_allclose(ad@eq+bd@[1,15],eq,atol=1e-12)
            off=np.array([15.,15.]);one=ad@off+bd@[1,15]
            def step(t):return eq+expm(a*t)@(off-eq)
            def pulse(t):return step(t) if t<=1 else off+expm(a*(t-1))@(one-off)
            peak=minimize_scalar(lambda t:-pulse(t)[0],bounds=(1,300),method='bounded')
            times={f't{q}':float(brentq(lambda t:(step(t)[0]-15)/(12/h)-q/100,0,600)) for q in [10,50,90]}
            peakrise=float(pulse(peak.x)[0]-15)
            summary.append(dict(response=response,Cb=cb,h=h,continuous_eigenvalues=eigen.tolist(),discrete_spectral_radius=float(np.max(np.abs(np.linalg.eigvals(ad)))),equilibrium_Ti=float(eq[0]),equilibrium_Tb=float(eq[1]),steady_gain=12/h,pulse_peak_minutes=float(peak.x),pulse_peak_rise_C=peakrise,pulse_first_minute_rise_C=float(one[0]-15),target_min_Tout_full_ON_Ti=13+12/h,**times))
            small=expm(a*.1);state_step=off.copy();state_pulse=off.copy();forcing=(np.eye(2)-small)@eq;offforcing=(np.eye(2)-small)@off
            for j in range(6001):
                t=j/10
                rows.append(dict(response=response,Cb=cb,h=h,minute=t,step_Ti=float(state_step[0]),step_Tb=float(state_step[1]),pulse_Ti=float(state_pulse[0]),pulse_Tb=float(state_pulse[1]),OFF_Ti=15.,step_normalized=float((state_step[0]-15)/(12/h)),pulse_normalized=float((state_pulse[0]-15)/peakrise)))
                state_step=small@state_step+forcing
                state_pulse=small@state_pulse+(forcing if j<10 else offforcing)
    pd.DataFrame(rows).to_csv(out/'response_physics.csv',index=False);write(out/'response_physics_summary.json',summary)
    write(out/'physics_validation.json',dict(status='pass',four_cached_combinations=matrices.cache_info().currsize,stable=True,equilibrium_same_gain_across_Cb=True,target_cold_full_ON_Ti=23.,integration='augmented scipy.linalg.expm exact1min ZOH; .1min exact diagnostic curve',curves='not RL control outcomes; thermal lag, no pure dead time',diagnostic_discrete_updates=4*6001*2,environment_queries=0))


def seed_data(out,seed,response,cfg):
    folder=source_folder(out,seed,response);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'source_status.json').exists():return
    tick=time.perf_counter();data=collect(response,cfg['source_steps'],seed+10000,1.,'source');np.savez_compressed(folder/'source.npz',**data)
    train=data['episode']%5!=4;val=~train
    assert not set(data['episode'][train])&set(data['episode'][val])
    assert set(data['policy'][train])==set(data['policy'][val])=={'random','threshold'}
    np.savez_compressed(folder/'source_split.npz',train=train,validation=val)
    delta=data['next_observation'][train,:2]-data['observation'][train,:2]
    scale=np.maximum(delta.std(0),1e-8).astype(np.float32)
    temperatures=np.concatenate([data['observation'][train,:2],data['next_observation'][train,:2]])
    transform=dict(input='fixed temperatures(T-22)/10; sin/cos unchanged',delta_scale=scale.tolist(),source_temperature_range=[temperatures.min(0).tolist(),temperatures.max(0).tolist()],fit='delta scale and support from source train only')
    write(folder/'transform.json',transform)
    probe=collect(response,cfg['probe_steps'],seed+70000,1.2,'probe');np.savez_compressed(folder/'target_probe.npz',**probe)
    ep=[]
    for e in np.unique(data['episode']):
        z=data['episode']==e;ep.append(dict(episode=int(e),policy=str(data['policy'][z][0]),partition='validation' if e%5==4 else 'train',transitions=int(z.sum()),partial=not bool(data['truncated'][z][-1])))
    pd.DataFrame(ep).to_csv(folder/'source_episodes.csv',index=False)
    write(folder/'source_status.json',dict(status='complete',response=response,Cb=RESPONSES[response],source_h=1.,target_probe_h=1.2,collection_seed=seed+10000,probe_seed=seed+70000,source_queries=len(train),train_rows=int(train.sum()),validation_rows=int(val.sum()),target_probe_queries=len(probe['action']),source_sha256=sha(folder/'source.npz'),split_sha256=sha(folder/'source_split.npz'),probe_sha256=sha(folder/'target_probe.npz'),transform_sha256=sha(folder/'transform.json'),action_counts=np.bincount(data['action'],minlength=2).tolist(),state_min=data['observation'].min(0).tolist(),state_max=data['observation'].max(0).tolist(),Q_optimizer_steps=0,Q_replay_insertions=0,wall_seconds=time.perf_counter()-tick))


def pretrain(out,seed,response,cfg):
    folder=source_folder(out,seed,response)
    if (folder/'pretrain_status.json').exists():return
    tick=time.perf_counter();data=dict(np.load(folder/'source.npz'));split=np.load(folder/'source_split.npz');tf=read(folder/'transform.json');wm=make_world(seed,tf['delta_scale']);opt=torch.optim.Adam(wm.parameters(),lr=cfg['WM_lr'],foreach=False)
    torch.save(wm.state_dict(),folder/'WM_initial.pt');probe=dict(np.load(folder/'target_probe.npz'));val=split['validation'];metrics=world_metrics(wm,data,val,'source_validation','initial')+world_metrics(wm,probe,np.ones(len(probe['action']),bool),'target_probe','initial')
    indices=np.flatnonzero(split['train']);rng=np.random.default_rng(seed+91);best=float('inf');curve=[]
    obs=torch.from_numpy(data['observation']);actions=torch.from_numpy(data['action']);next_obs=torch.from_numpy(data['next_observation'])
    from modular_rl.data import TransitionBatch
    for t in range(1,cfg['WM_pretrain_updates']+1):
        ids=rng.choice(indices,128,replace=False)
        b=TransitionBatch(obs[ids],actions[ids],torch.from_numpy(data['reward'][ids]),next_obs[ids],torch.from_numpy(data['terminated'][ids]),torch.from_numpy(data['truncated'][ids]))
        loss=wm.learn_delta(b,opt)
        if t%250==0:
            with torch.no_grad():score=float(nn.functional.mse_loss(wm.standardized_delta(obs[val],actions[val]),(next_obs[val,:2]-obs[val,:2])/wm.delta_scale))
            curve.append(dict(step=t,source_validation_scaled_MSE=score))
            if score<best:
                best=score;torch.save(dict(weights=deepcopy(wm.state_dict()),optimizer=deepcopy(opt.state_dict()),step=t,score=score),folder/'WM_pretrained.pt')
    selected=torch.load(folder/'WM_pretrained.pt',weights_only=True);wm.load_state_dict(selected['weights']);metrics+=world_metrics(wm,data,val,'source_validation','selected')+world_metrics(wm,probe,np.ones(len(probe['action']),bool),'target_probe','selected')
    pd.DataFrame(curve).to_csv(folder/'pretrain_curve.csv',index=False);pd.DataFrame(metrics).to_csv(folder/'pretrain_WM_metrics.csv',index=False)
    q=make_learner(seed,cfg);torch.save(dict(online=q.online_model.state_dict(),target=q.target_model.state_dict(),optimizer=q.optimizer.state_dict()),folder/'Q_initial.pt')
    write(folder/'pretrain_status.json',dict(status='complete',actual_gradients=3000,selected_step=selected['step'],source_validation_score=selected['score'],selection='source episode validation standardized temperature delta MSE only',Q_optimizer_steps=0,Q_replay_insertions=0,selected_weights_sha=tensor_sha(selected['weights']),initial_weights_sha=tensor_sha(torch.load(folder/'WM_initial.pt',weights_only=True)),Q_initial_sha=tensor_sha(q.online_model.state_dict()),wall_seconds=time.perf_counter()-tick))


def fingerprint(ctx):
    l=ctx['learner'];e=ctx['env']
    return tensor_sha(dict(Q=l.online_model.state_dict(),target=l.target_model.state_dict(),Qopt=l.optimizer.state_dict(),WM=None if ctx['wm'] is None else ctx['wm'].state_dict(),WMopt=None if ctx['wm_opt'] is None else ctx['wm_opt'].state_dict(),replay=vars(ctx['replay']),rng={k:v.bit_generator.state for k,v in ctx['rng'].items()},torch=torch.get_rng_state(),environment=dict(state=e.unwrapped.state,elapsed=e._elapsed_steps,rng=e.unwrapped.np_random.bit_generator.state),step=ctx['step'],obs=ctx['obs'],episode=ctx['episode'],minute=ctx['minute'],counts=ctx['counts']))


def context(out,seed,response,arm,cfg,role='target'):
    f=source_folder(out,seed,response);q=make_learner(seed,cfg);q0=torch.load(f/'Q_initial.pt',weights_only=True)
    q.online_model.load_state_dict(q0['online']);q.target_model.load_state_dict(q0['target']);q.optimizer.load_state_dict(q0['optimizer']);assert not q.optimizer.state
    wm=None;opt=None;tf=read(f/'transform.json')
    if arm[0] in 'CDE':
        wm=make_world(seed,tf['delta_scale']);wm.load_state_dict(torch.load(f/'WM_pretrained.pt',weights_only=True)['weights']);opt=torch.optim.Adam(wm.parameters(),lr=cfg['WM_lr'],foreach=False)
    env=environment(response,1.2,role);obs,_=env.reset(seed=seed+20000)
    return dict(learner=q,wm=wm,wm_opt=opt,env=env,obs=obs,replay=ThermalReplay(cfg['capacity']),rng={k:np.random.default_rng(seed+n) for k,n in [('behavior',101),('real',202),('wm',303),('plan',404)]},step=0,episode=0,minute=0,source_range=np.asarray(tf['source_temperature_range']),interactions=[],updates=[],wm_updates=[],evaluations=[],evaluation_curves=[],wm_metrics=[],qa=[],evaluation_QA=[],sync_steps=[],counts=dict(Q_Adam=0,real_backward=0,planning_backward=0,imagined_transitions=0,WM_gradients=0,raw_outside_source_range=0,nonfinite=0),torch_rng=torch.get_rng_state().clone())


def checkpoint(folder,c,label):
    q=c['learner'];torch.save(dict(online=q.online_model.state_dict(),target=q.target_model.state_dict(),optimizer=q.optimizer.state_dict(),wm=None if c['wm'] is None else c['wm'].state_dict(),wm_optimizer=None if c['wm'] is None else c['wm_opt'].state_dict(),step=c['step'],counts=deepcopy(c['counts'])),folder/f'checkpoint_{label}.pt')


def train(out,seed,response,arm,cfg,steps,remaining,profile=False):
    folder=source_folder(out,seed,response)/arm;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'status.json').exists() and read(folder/'status.json')['status']=='complete':return read(folder/'status.json')
    tick=time.perf_counter();query_start=QUERY_COUNTS.copy();resume=folder/'resume.joblib'
    c=joblib.load(resume) if resume.exists() else context(out,seed,response,arm,cfg,'profile' if profile else 'target')
    torch.set_rng_state(c['torch_rng']);initial_step=c['step'];q=c['learner'];wm=c['wm'];freeze=arm[0]=='E';n=1 if arm[0] in 'AC' else 10
    wm_start=None if wm is None else tensor_sha(wm.state_dict());wm_opt_start=None if wm is None else tensor_sha(c['wm_opt'].state_dict())
    src=source_folder(out,seed,response);source=dict(np.load(src/'source.npz'));val=np.load(src/'source_split.npz')['validation'];probe=dict(np.load(src/'target_probe.npz'))
    eval_at={int(round(steps*f)) for f in cfg['evaluation_fractions']};warm_tick=None;status='complete';reason=None
    def assess(label):
        before=fingerprint(c);rows,curves=evaluate(q.online_model,response,cfg['evaluation_seeds'],role='profile_evaluation' if profile else 'evaluation',curves=c['step']==steps)
        for row in rows:row.update(seed=seed,response=response,arm=arm,step=c['step'],label=label)
        for row in curves:row.update(seed=seed,response=response,arm=arm,step=c['step'])
        c['evaluations']+=rows;c['evaluation_curves']+=curves
        assert before==fingerprint(c)
        c['evaluation_QA'].append(dict(step=c['step'],unchanged=True,fingerprint=before))
    def wm_assess(stage):
        if wm is not None:c['wm_metrics']+=world_metrics(wm,source,val,'source_validation',stage)+world_metrics(wm,probe,np.ones(len(probe['action']),bool),'target_probe',stage)
    if initial_step==0:
        checkpoint(folder,c,0)
        write(folder/'initialization.json',dict(Q_sha=tensor_sha(q.online_model.state_dict()),target_sha=tensor_sha(q.target_model.state_dict()),Q_optimizer_empty=not q.optimizer.state,replay_empty=len(c['replay'])==0,WM_sha=wm_start,WM_optimizer_empty=wm is None or not c['wm_opt'].state,initial_obs=c['obs'].tolist(),rng={k:v.bit_generator.state for k,v in c['rng'].items()}))
        if not profile:assess('target0');wm_assess('target0')
    for t in range(initial_step+1,steps+1):
        if time.perf_counter()-tick>remaining-15:status='partial';reason='summed_worker_wall_limit';break
        obs=c['obs'];eps=1-(1-cfg['epsilon_final'])*min(1.,(t-1)/((cfg['proposed_steps'] if profile else steps)*.2))
        with torch.no_grad():values=q.online_model(obs).values.q[0].numpy()
        random=bool(c['rng']['behavior'].random()<eps);a=int(c['rng']['behavior'].integers(2)) if random else int(values.argmax())
        with torch.no_grad():pred=wm.predict(obs[None,:],np.array([a])).next_observation[0,:2].numpy() if wm is not None else np.full(2,np.nan)
        nxt,r,term,trunc,_=c['env'].step(a)
        c['replay'].add(obs,a,r,nxt,term,trunc,0,c['episode'],c['minute'])
        c['interactions'].append(dict(step=t,episode=c['episode'],minute=c['minute'],Ti=float(obs[0]),Tb=float(obs[1]),sin=float(obs[2]),cos=float(obs[3]),action=a,reward=r,next_Ti=float(nxt[0]),next_Tb=float(nxt[1]),next_sin=float(nxt[2]),next_cos=float(nxt[3]),terminated=term,truncated=trunc,epsilon=eps,random_branch=random,greedy_action=int(values.argmax()),prequential_Ti_error=float(abs(pred[0]-nxt[0])),prequential_Tb_error=float(abs(pred[1]-nxt[1]))))
        if wm is not None and not freeze and len(c['replay'])>=128 and t%4==0:
            batch,_=c['replay'].sample(c['rng']['wm'],128);loss=wm.learn_delta(batch,c['wm_opt']);c['counts']['WM_gradients']+=1
            c['wm_updates'].append(dict(step=t,loss=loss,optimizer_step=int(next(iter(c['wm_opt'].state.values()))['step'])))
        if t>=cfg['learning_starts'] and t%4==0:
            batch,ids=c['replay'].sample(c['rng']['real'],64,n);plan=None;pqa=None;keep=t in {512,steps//2,steps}
            if wm is not None:
                factual,pids=c['replay'].sample(c['rng']['plan'],64)
                plan,flags,raw=planning(wm,factual,pids,c['replay'],c['source_range'])
                for key,value in flags.items():c['counts'][key]+=value
                c['counts']['imagined_transitions']+=64
                if keep:pqa=dict(origin_ids=pids,origins=factual.observation.numpy(),actions=factual.action.numpy(),raw_next=raw,WM_weights=deepcopy(wm.state_dict()),WM_SHA_before=tensor_sha(wm.state_dict()))
            if keep:before=deepcopy(q.online_model.state_dict());target=deepcopy(q.target_model.state_dict());opt_before=deepcopy(q.optimizer.state_dict())
            update,trace=combined_update(q,batch,plan,keep);c['counts']['Q_Adam']+=1;c['counts']['real_backward']+=1;c['counts']['planning_backward']+=int(plan is not None)
            c['updates'].append(dict(step=t,n=n,**update))
            if keep:
                if pqa is not None:pqa['WM_SHA_after']=tensor_sha(wm.state_dict());assert pqa['WM_SHA_before']==pqa['WM_SHA_after']
                trace.update(step=t,Q_before=before,Q_after=deepcopy(q.online_model.state_dict()),target_weights=target,optimizer_before=opt_before,optimizer_after=deepcopy(q.optimizer.state_dict()),real_ids=ids,real_batch=batch,planning_batch=plan,planning=pqa);c['qa'].append(trace)
        if t%500==0:q.sync_target();c['sync_steps'].append(t)
        c['step']=t;c['obs']=nxt;c['minute']+=1
        if term or trunc:
            assert not term and c['minute']==240
            c['episode']+=1;c['minute']=0;c['obs'],_=c['env'].reset(seed=seed+20000+c['episode'])
        if t==1000:warm_tick=time.perf_counter()
        if not profile and t in eval_at:
            checkpoint(folder,c,t);assess('final' if t==steps else 'curve')
            if t in {steps//2,steps}:wm_assess('midpoint' if t==steps//2 else 'final')
        if not profile and (t%10000==0 or t in eval_at):
            c['torch_rng']=torch.get_rng_state().clone();joblib.dump(c,resume,compress=3)
            log(f'{seed} {response} {arm[0]} {t}/{steps} Q{c["counts"]["Q_Adam"]} WM{c["counts"]["WM_gradients"]} wall{time.perf_counter()-tick:.1f}s')
    checkpoint(folder,c,'final');c['torch_rng']=torch.get_rng_state().clone();joblib.dump(c,resume,compress=3)
    for key,name in [('interactions','interactions.csv.gz'),('updates','Q_updates.csv.gz'),('wm_updates','WM_updates.csv.gz'),('evaluations','evaluation.csv'),('evaluation_curves','final_evaluation_curves.csv'),('wm_metrics','WM_metrics.csv')]:pd.DataFrame(c[key]).to_csv(folder/name,index=False)
    joblib.dump(c['qa'],folder/'actual_batch_QA.joblib',compress=3)
    result=dict(status=status,reason=reason,seed=seed,response=response,arm=arm,step=c['step'],planned_steps=steps,new_interactions=c['step']-initial_step,counts=c['counts'],WM_start_sha=wm_start,WM_final_sha=None if wm is None else tensor_sha(wm.state_dict()),WM_optimizer_start_sha=wm_opt_start,WM_optimizer_final_sha=None if wm is None else tensor_sha(c['wm_opt'].state_dict()),WM_frozen=freeze,target_sync_steps=c['sync_steps'],evaluation_QA=c['evaluation_QA'],worker_wall_seconds=time.perf_counter()-tick,profile_update_region_seconds=None if warm_tick is None else time.perf_counter()-warm_tick,profile_update_region_steps=c['step']-1000 if warm_tick else None,environment_queries=dict(QUERY_COUNTS-query_start))
    write(folder/'status.json',result);return result


def prepare():
    configure();out=ROOT/'runs/thermal_response'/datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True)
    cfg=read(CONFIG);write(out/'config_proposed.json',cfg)
    protected={str(p):sha(p) for p in (ROOT/'modular_rl').rglob('*.py')}
    for p in [ROOT/'AGENTS.md',*list((ROOT/'experiments').glob('*mountaincar*')),*list((ROOT/'notebooks').rglob('*.ipynb'))]:
        if p.is_file():protected[str(p)]=sha(p)
    write(out/'protected_sha256.json',protected)
    write(out/'preflight.json',dict(created=now(),git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),torch=torch.__version__,gymnasium=core.gym.__version__,scipy=scipy.__version__,cpu_threads=2,device='cpu',prior_commit='4610061',paju='no writes; runtime interpreter read only',framework_WM='MLPWorldModel subclass: Tanh/delta2/fixed clock reward; base input validation/predict/checkpoint contracts reused'))
    design=dict(frozen_at=now(),config=cfg,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in SCIENCE},budget_rule='60000 unless timing-only27-condition estimate exceeds7200, then30000 globally; no performance selection',primary='fixed evaluation reward per physical minute AUC; paired response interaction; last checkpoint secondary',evaluation='same10 reset seeds,240minutes,epsilon0; no train RNG or gradient',source_target='h1 source, h1.2 stationary target; Cb2/20; no queues',interpretation='synthetic thermal lag, not pure delay or field performance')
    write(out/'design_manifest.json',design);write(out/'design_manifest_sha256.json',dict(sha256=sha(out/'design_manifest.json')))
    physics(out)
    seed=cfg['seeds'][0];seed_data(out,seed,'short',cfg);pretrain(out,seed,'short',cfg)
    log(f'PREPARED {out}');return out


def profile_and_freeze(out):
    configure();out=Path(out);cfg=read(out/'config_proposed.json');seed=cfg['seeds'][0];pdir=out/'profile';dst=source_folder(pdir,seed,'short');dst.mkdir(parents=True,exist_ok=True)
    for p in source_folder(out,seed,'short').iterdir():
        if p.is_file():shutil.copyfile(p,dst/p.name)
    profiles=[train(pdir,seed,'short',arm,cfg,cfg['profile_steps'],3600,profile=True) for arm in [ARMS[1],ARMS[3]]]
    rates=[s['profile_update_region_seconds']/s['profile_update_region_steps'] for s in profiles]
    assert all(s['counts']['Q_Adam']>=100 and s['step']>=3000 for s in profiles)
    assert profiles[1]['counts']['WM_gradients']>0 and profiles[1]['counts']['imagined_transitions']>0
    # 12 model-free +12 adaptive +3 frozen conservatively at adaptive rate.
    # Fixed600s allowance includes six source/pretrains and main eval/checkpoints.
    def estimate(n):return 1.2*n*(12*rates[0]+15*rates[1])+600
    steps=60000 if estimate(60000)<=7200 else 30000
    decision=dict(frozen_at=now(),chosen_steps=steps,estimate60000=estimate(60000),estimate30000=estimate(30000),rates_after1000=rates,selection='timing and update counts only; no control evaluation during profile',profile_statuses=profiles,fit_estimate=estimate(steps)<=7200)
    write(out/'profile_timing_budget_decision.json',decision);cfg['actual_steps']=steps;write(out/'config.json',cfg)
    frozen=out/'source_frozen';frozen.mkdir()
    sources={str(p.relative_to(ROOT)):sha(p) for p in SCIENCE}
    for p in SCIENCE:(frozen/p.name).write_bytes(p.read_bytes())
    manifest=dict(frozen_at=now(),design_manifest_sha256=sha(out/'design_manifest.json'),config=cfg,config_sha256=sha(out/'config.json'),source_sha256=sources,physics_sha256=sha(out/'response_physics.csv'),physics_summary_sha256=sha(out/'response_physics_summary.json'),profile_sha256=sha(out/'profile_timing_budget_decision.json'),seed_order=cfg['seeds'],main_order='per seed:short A/B/C/D, long A/B/C/D; all24 before long E three seeds',main_planned=24,auxiliary_planned=3,primary='normalized trapezoidal AUC of eval reward per physical minute',evaluation='same10 initial seeds; 240 physical minutes; epsilon0; no training gradient; final fixed',source_validation='episode%5=4, no episode split; both alternating policies in both partitions',target_stationary=True,planning_horizon=1,planning_env_query=0,imagined_chain=0,scientific_claim='synthetic thermal lag; transient shape and pulse peak also change; not pure dead time or field performance')
    write(out/'manifest_frozen.json',manifest);write(out/'manifest_sha256.json',dict(sha256=sha(out/'manifest_frozen.json')))
    log(f'FROZEN budget{steps}, estimate60000={estimate(60000):.1f}s, estimatechosen={estimate(steps):.1f}s')


def worker(out):
    configure();out=Path(out);m=read(out/'manifest_frozen.json');cfg=m['config']
    assert sha(out/'manifest_frozen.json')==read(out/'manifest_sha256.json')['sha256']
    for rel,h in m['source_sha256'].items():assert sha(ROOT/rel)==h
    assert read(out/'smoke_validation.json')['status']=='pass'
    path=out/'worker_receipts.json';ledger=read(path) if path.exists() else dict(limit=7200,phases=[],active=None)
    if ledger['active'] is not None:raise RuntimeError('Preserve and account unreceipted failed worker before resuming')
    def remaining():return 7200-sum(x['wall_seconds'] for x in ledger['phases'])
    def phase(name,func):
        ledger['active']=dict(name=name,start=now());write(path,ledger);tick=time.perf_counter();status='complete'
        try:return func()
        except Exception:
            status='failed';raise
        finally:
            ledger['phases'].append(dict(name=name,status=status,wall_seconds=time.perf_counter()-tick));ledger['active']=None;write(path,ledger)
    for kind in ['source','pretrain']:
        name=f'{cfg["seeds"][0]}_short_{kind}'
        if not any(p['name']==name for p in ledger['phases']):ledger['phases'].append(dict(name=name,status='complete',wall_seconds=read(source_folder(out,cfg['seeds'][0],'short')/f'{kind}_status.json')['wall_seconds'],prepared_before_profile=True))
    statuses=[];stopped=False;launch=time.perf_counter()
    tasks=[(s,r,a) for s in cfg['seeds'] for r in RESPONSES for a in ARMS]+[(s,'long',EXTRA) for s in cfg['seeds']]
    for seed,response,arm in tasks:
        sf=source_folder(out,seed,response)
        for kind,func in [('source',seed_data),('pretrain',pretrain)]:
            if not (sf/f'{kind}_status.json').exists() and not stopped:phase(f'{seed}_{response}_{kind}',lambda func=func:func(out,seed,response,cfg))
        p=sf/arm/'status.json'
        if p.exists() and read(p)['status']=='complete':status=read(p)
        elif stopped or remaining()<30:
            stopped=True;status=dict(seed=seed,response=response,arm=arm,status='not_run',reason='summed_worker_budget_or_prior_partial',step=0,new_interactions=0)
        else:
            try:status=phase(f'{seed}_{response}_{arm}',lambda:train(out,seed,response,arm,cfg,cfg['actual_steps'],remaining()))
            except Exception as e:
                status=dict(seed=seed,response=response,arm=arm,status='failed',reason=type(e).__name__,new_interactions=0);stopped=True
                write(out/'failure.json',dict(type=type(e).__name__,message=str(e),at=now()));write(out/'run_status.json',statuses+[status]);raise
            if status['status']!='complete':stopped=True
        statuses.append(status);write(out/'run_status.json',statuses)
    baseline=[]
    for response in RESPONSES:
        for policy in ['OFF','ON','threshold']:
            rows,curves=evaluate(None,response,cfg['evaluation_seeds'],role='context_baseline',policy=policy,curves=True)
            for row in rows:row.update(response=response,policy=policy)
            baseline+=rows
            pd.DataFrame(curves).to_csv(out/f'baseline_{response}_{policy}_curves.csv',index=False)
    pd.DataFrame(baseline).to_csv(out/'context_baselines.csv',index=False)
    write(out/'worker_query_counts.json',dict(QUERY_COUNTS))
    write(out/'runtime.json',dict(complete=sum(s['status']=='complete' for s in statuses),main_planned=24,auxiliary_planned=3,main_complete=sum(s['status']=='complete' and s['arm'][0]!='E' for s in statuses),worker_wall_charged=sum(x['wall_seconds'] for x in ledger['phases']),worker_limit=7200,worker_launch_elapsed=time.perf_counter()-launch,profile_wall=sum(x['worker_wall_seconds'] for x in read(out/'profile_timing_budget_decision.json')['profile_statuses']),API_requests=0,device_commands=0))
    log(f'FINISHED {sum(s["status"]=="complete" for s in statuses)}/27, worker{sum(x["wall_seconds"] for x in ledger["phases"]):.1f}s')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--profile-only',action='store_true');parser.add_argument('--worker-only',action='store_true');parser.add_argument('--run',type=Path);args=parser.parse_args()
    if args.prepare_only:prepare()
    elif args.profile_only:profile_and_freeze(args.run)
    elif args.worker_only:worker(args.run)
    else:
        out=prepare();profile_and_freeze(out)
        from .validate_thermal_response import smoke
        smoke(out);worker(out)

if __name__=='__main__':
    from experiments import thermal_response_run as api
    api.main()
