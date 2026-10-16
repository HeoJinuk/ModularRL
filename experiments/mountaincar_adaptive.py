"""Pretrained adaptive WM + real n-step DDQN / independent TD1 planning.

Experiment adapter only. Source/online/WM/Q/evaluation RNG streams are owned,
no task parameter or hidden environment enters the two-dimensional Q/WM input.
Core Model, DoubleDQNLearner, target generators, update rule and batch types are
reused. The packed replay is a vectorized experiment adapter for their ordered
sequence contract; it owns only actual contiguous transitions, not predictions.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import time
from zoneinfo import ZoneInfo

import gymnasium as gym
from gymnasium.envs.classic_control.mountain_car import MountainCarEnv
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

from modular_rl.model import Model
from modular_rl.component.representation import MLPRepresentation
from modular_rl.component.estimator import DiscreteQEstimator
from modular_rl.component.action_selector import EpsilonGreedyActionSelector
from modular_rl.component.target_generator import TD0TargetGenerator,NStepTargetGenerator
from modular_rl.component.update_rule import TDLossUpdateRule
from modular_rl.learner import DoubleDQNLearner
from modular_rl.data import TransitionBatch,SequenceBatch

ROOT=Path(__file__).resolve().parents[1]
CONFIG=Path(__file__).with_name('mountaincar_adaptive_config.json')
ARMS=['A_DDQN_1','B_DDQN_n','C_Dyna_1_pretrained_adaptive','D_Dyna_n_pretrained_adaptive','E_Dyna_n_freeze_at_shift','F_Dyna_n_random_adaptive','G_DDQN_n_extra_TD1_replay']


def read(p):return json.loads(Path(p).read_text())
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x)))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.now(ZoneInfo('Asia/Seoul')).isoformat()
def tensor_sha(state):
    h=hashlib.sha256()
    def visit(x):
        if isinstance(x,torch.Tensor):h.update(str((x.shape,x.dtype)).encode());h.update(x.detach().cpu().numpy().tobytes())
        elif isinstance(x,np.ndarray):h.update(str((x.shape,x.dtype)).encode());h.update(x.tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=str):h.update(str(k).encode());visit(x[k])
        elif isinstance(x,(list,tuple)):
            for v in x:visit(v)
        else:h.update(repr(x).encode())
    visit(state);return h.hexdigest()
def configure():
    torch.set_num_threads(2)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
def log(s):print(f'[{now()}] {s}',flush=True)


def environment(gravity):
    env=gym.make('MountainCar-v0');env.unwrapped.force=.001;env.unwrapped.gravity=gravity
    assert env.spec.max_episode_steps==200
    return env


def change_dynamics(env,gravity):
    before=np.array(env.unwrapped.state,copy=True);elapsed=env._elapsed_steps
    env.unwrapped.gravity=gravity
    np.testing.assert_array_equal(before,env.unwrapped.state)
    assert env._elapsed_steps==elapsed


def collect(count,seed,gravity):
    env=environment(gravity);rng=np.random.default_rng(seed+11);obs,_=env.reset(seed=seed);episode=0;timestep=0;rows=[]
    for t in range(count):
        policy='random' if episode%2==0 else 'momentum'
        action=int(rng.integers(3)) if policy=='random' else (2 if obs[1]>0 else 0)
        nxt,r,term,trunc,_=env.step(action)
        rows.append((obs.copy(),action,r,nxt.copy(),term,trunc,episode,timestep,policy))
        obs=nxt;timestep+=1
        if term or trunc:
            episode+=1;timestep=0;obs,_=env.reset(seed=seed+episode)
    env.close()
    return dict(observation=np.stack([r[0] for r in rows]),action=np.array([r[1] for r in rows],np.int64),reward=np.array([r[2] for r in rows],np.float32),next_observation=np.stack([r[3] for r in rows]),terminated=np.array([r[4] for r in rows]),truncated=np.array([r[5] for r in rows]),episode=np.array([r[6] for r in rows]),timestep=np.array([r[7] for r in rows]),policy=np.array([r[8] for r in rows]))


@dataclass
class Transform:
    mean:np.ndarray;scale:np.ndarray;delta_mean:np.ndarray;delta_scale:np.ndarray
    @classmethod
    def fit(cls,data,train):
        x=data['observation'][train];delta=data['next_observation'][train]-x
        return cls(x.mean(0),np.maximum(x.std(0),1e-8),delta.mean(0),np.maximum(delta.std(0),1e-8))
    def inputs(self,obs,action):
        return np.concatenate([((np.asarray(obs).reshape(-1,2)-self.mean)/self.scale),np.eye(3,dtype=np.float32)[np.asarray(action).reshape(-1)]],axis=1).astype(np.float32)
    def targets(self,obs,nxt):return ((np.asarray(nxt)-obs-self.delta_mean)/self.delta_scale).astype(np.float32)
    def native(self,pred):return pred*self.delta_scale+self.delta_mean
    def dictionary(self):return {k:v.tolist() for k,v in vars(self).items()}
    @classmethod
    def load(cls,d):return cls(**{k:np.array(v,np.float32) for k,v in d.items()})


class DeltaWorldModel(nn.Module):
    def __init__(self):
        super().__init__();self.layers=nn.Sequential(nn.Linear(5,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,2))
    def forward(self,x):return self.layers(x)


def make_world(seed):
    with torch.random.fork_rng():
        torch.manual_seed(seed);return DeltaWorldModel()


def make_learner(seed,cfg):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model=Model(MLPRepresentation(2,(256,256),activation=nn.ReLU),DiscreteQEstimator(256,3),EpsilonGreedyActionSelector(1.)).float()
    target=deepcopy(model);optimizer=torch.optim.Adam(model.parameters(),lr=cfg['Q_lr'],eps=cfg['Q_adam_eps'],foreach=False)
    learner=DoubleDQNLearner(model,target,optimizer,TD0TargetGenerator(cfg['gamma']),TDLossUpdateRule(nn.SmoothL1Loss(reduction='none')),n_step_target_generator=NStepTargetGenerator(cfg['gamma']))
    learner.sync_target();return learner


class Replay:
    """Actual-transition ring, vectorized horizons; independent stream per role.

    Global IDs detect evicted/pending suffixes. Episode/time-limit boundaries
    close windows; phase changes do NOT close them. m<n is eligible only if a
    real boundary was observed. No imagined transition is accepted anywhere.
    """
    def __init__(self,capacity=10000):
        self.capacity=capacity;self.total=0
        self.obs=np.empty((capacity,2),np.float32);self.nxt=np.empty_like(self.obs)
        self.action=np.empty(capacity,np.int64);self.reward=np.empty(capacity,np.float32)
        self.term=np.zeros(capacity,bool);self.trunc=np.zeros(capacity,bool)
        self.phase=np.empty(capacity,np.int8);self.episode=np.empty(capacity,np.int64);self.minute=np.empty(capacity,np.int16)
    def add(self,obs,a,r,nxt,term,trunc,phase,episode,minute):
        if self.total:
            j=(self.total-1)%self.capacity
            if not (self.term[j] or self.trunc[j]):assert np.array_equal(obs,self.nxt[j]),'non-contiguous real trajectory'
        j=self.total%self.capacity;self.obs[j]=obs;self.action[j]=a;self.reward[j]=r;self.nxt[j]=nxt;self.term[j]=term;self.trunc[j]=trunc;self.phase[j]=phase;self.episode[j]=episode;self.minute[j]=minute;self.total+=1
    def __len__(self):return min(self.capacity,self.total)
    def eligible(self,n):
        starts=np.arange(max(0,self.total-self.capacity),self.total,dtype=np.int64)
        slots=(starts[:,None]+np.arange(n))%self.capacity
        available=starts[:,None]+np.arange(n)<self.total
        boundary=(self.term[slots]|self.trunc[slots])&available
        hit=boundary.any(1);first=boundary.argmax(1)+1
        horizon=np.where(hit,first,n)
        valid=hit|(starts+n<=self.total)
        return starts[valid],horizon[valid]
    def sample(self,rng,batch,n=1):
        if n==1:
            ids=rng.choice(len(self),size=batch,replace=False)+max(0,self.total-self.capacity);h=np.ones(batch,np.int64)
        else:
            starts,h=self.eligible(n);selected=rng.choice(len(starts),size=batch,replace=False);ids=starts[selected];h=h[selected]
        slots=(ids[:,None]+np.arange(n))%self.capacity;valid=np.arange(n)<h[:,None]
        def arr(x):
            a=x[slots].copy();a[~valid]=0;return torch.from_numpy(a)
        if n==1:
            j=ids%self.capacity
            return TransitionBatch(*(torch.from_numpy(x[j].copy()) for x in [self.obs,self.action,self.reward,self.nxt,self.term,self.trunc])),ids
        return SequenceBatch(observation=arr(self.obs),action=arr(self.action),reward=arr(self.reward),next_observation=arr(self.nxt),terminated=arr(self.term),truncated=arr(self.trunc),valid=torch.from_numpy(valid),horizon=torch.from_numpy(h.astype(np.int64))),ids


def loss_details(learner,batch):
    seq=isinstance(batch,SequenceBatch);model=learner.online_model
    obs=batch.observation[:,0] if seq else batch.observation;action=batch.action[:,0] if seq else batch.action
    pred=model(obs).values.q[0].gather(1,action[:,None]).squeeze(1)
    with torch.no_grad():
        nxt=batch.next_observation[torch.arange(len(obs)),batch.horizon-1] if seq else batch.next_observation
        v=learner._bootstrap(nxt,len(obs),next(model.parameters()),n_actions=3)
        target=learner.n_step_target_generator.generate(batch.reward,v,batch.terminated,batch.valid) if seq else learner.target_generator.generate(batch.reward,v,batch.terminated)
    result=learner.update_rule.compute(pred,target)
    return result.loss,dict(observation=obs.numpy(),action=action.numpy(),next_observation=nxt.numpy(),reward=batch.reward.numpy(),terminated=batch.terminated.numpy(),truncated=batch.truncated.numpy(),horizon=batch.horizon.numpy() if seq else np.ones(len(obs),int),next_value=v.numpy(),target=target.numpy(),prediction=pred.detach().numpy())


def combined_update(learner,real,plan=None,*,keep=False):
    """One shared Q/target snapshot, real + beta1 plan, clip once, Adam ONCE."""
    opt=learner.optimizer;opt.zero_grad(set_to_none=True)
    lr,dr=loss_details(learner,real);lr.backward()
    gr=torch.cat([p.grad.flatten().clone() for p in learner.online_model.parameters()]) if keep else None
    lp=None;dp=None
    if plan is not None:
        lp,dp=loss_details(learner,plan);lp.backward()
    total=torch.cat([p.grad.flatten().clone() for p in learner.online_model.parameters()]) if keep else None
    norm=torch.nn.utils.clip_grad_norm_(learner.online_model.parameters(),10.)
    if not torch.isfinite(norm):raise FloatingPointError('nonfinite Q gradient')
    opt.step()
    row=dict(real_loss=float(lr.detach()),plan_loss=float(lp.detach()) if lp is not None else None,grad_norm_before=float(norm),optimizer_step=int(next(iter(opt.state.values()))['step']))
    qa=dict(real=dr,plan=dp,real_gradient=None if gr is None else gr.numpy(),total_gradient=None if total is None else total.numpy()) if keep else None
    return row,qa


@torch.no_grad()
def predict_world(net,transform,obs,action):
    pred=net(torch.from_numpy(transform.inputs(obs,action))).numpy()
    return transform.native(pred)


def planning(net,transform,batch,origin_ids,replay):
    """No env handle: one forward per observed origin, detached task-known flags."""
    obs=batch.observation.numpy();raw=obs+predict_world(net,transform,obs,batch.action.numpy())
    if not np.isfinite(raw).all():raise FloatingPointError('nonfinite raw WM prediction; no fallback')
    outside=((raw<[-1.2,-.07])|(raw>[.6,.07])).any(1)
    nxt=np.clip(raw,[-1.2,-.07],[.6,.07]).astype(np.float32)
    wall=(nxt[:,0]<=-1.2)&(nxt[:,1]<0);nxt[wall,1]=0
    terminated=(nxt[:,0]>=.5)&(nxt[:,1]>=0)
    truncated=replay.minute[origin_ids%replay.capacity]==199
    b=TransitionBatch(batch.observation,batch.action,-torch.ones(len(obs)),torch.from_numpy(nxt),torch.from_numpy(terminated),torch.from_numpy(truncated))
    return b,dict(raw_out_of_bounds=int(outside.sum()),wall_zeroed=int(wall.sum()),nonfinite=0),raw


def world_metrics(net,transform,data,mask,label,stage):
    obs=data['observation'][mask];action=data['action'][mask];truth=data['next_observation'][mask]-obs
    pred=predict_world(net,transform,obs,action);rows=[]
    for a in [-1,0,1,2]:
        z=np.ones(len(obs),bool) if a==-1 else action==a
        for j,name in enumerate(['position','velocity']):rows.append(dict(stage=stage,probe=label,action=a,rows=int(z.sum()),target=name,MAE=float(np.abs(pred[z,j]-truth[z,j]).mean()) if z.any() else None))
    return rows


def seed_data(out,seed,cfg):
    folder=out/f'seed_{seed}';folder.mkdir(exist_ok=True);p=folder/'source.npz'
    if (folder/'source_status.json').exists():return
    tick=time.perf_counter();data=collect(cfg['source_steps'],seed+10000,cfg['gravity_A']);np.savez_compressed(p,**data)
    train=data['episode']%5!=4;val=~train
    assert set(data['policy'][train])==set(data['policy'][val])=={'random','momentum'}
    assert not set(data['episode'][train])&set(data['episode'][val])
    np.savez_compressed(folder/'source_split.npz',train=train,validation=val)
    transform=Transform.fit(data,train);write(folder/'WM_transform_train_only.json',transform.dictionary())
    probe=collect(cfg['B_probe_steps'],seed+70000,cfg['gravity_B']);np.savez_compressed(folder/'B_probe.npz',**probe)
    meta=[]
    for ep in np.unique(data['episode']):
        mask=data['episode']==ep;meta.append(dict(episode=int(ep),policy=str(data['policy'][mask][0]),partition='validation' if ep%5==4 else 'train',transitions=int(mask.sum()),goal=int(data['terminated'][mask].sum()),truncated=int(data['truncated'][mask].sum()),last_partial=not bool((data['terminated'][mask]|data['truncated'][mask])[-1])))
    pd.DataFrame(meta).to_csv(folder/'source_episodes.csv',index=False)
    write(folder/'source_status.json',dict(status='complete',collection_seed=seed+10000,source_A_queries=len(train),source_train_rows=int(train.sum()),source_validation_rows=int(val.sum()),source_goal_episodes=int(data['terminated'].sum()),B_probe_queries=cfg['B_probe_steps'],B_probe_seed=seed+70000,source_sha256=sha(p),probe_sha256=sha(folder/'B_probe.npz'),state_min=data['observation'].min(0).tolist(),state_max=data['observation'].max(0).tolist(),action_counts=np.bincount(data['action'],minlength=3).tolist(),WM_transform_fit='source train only; fixed for all arms',Q_updates=0,wall_seconds=time.perf_counter()-tick))


def pretrain(out,seed,cfg):
    folder=out/f'seed_{seed}'
    if (folder/'pretrain_status.json').exists():return
    tick=time.perf_counter();data=dict(np.load(folder/'source.npz'));split=np.load(folder/'source_split.npz');transform=Transform.load(read(folder/'WM_transform_train_only.json'));net=make_world(seed+90);optimizer=torch.optim.Adam(net.parameters(),lr=cfg['WM_lr'],foreach=False)
    torch.save(net.state_dict(),folder/'WM_initial.pt');x=torch.from_numpy(transform.inputs(data['observation'],data['action']));y=torch.from_numpy(transform.targets(data['observation'],data['next_observation']));indices=np.flatnonzero(split['train']);v=np.flatnonzero(split['validation']);rng=np.random.default_rng(seed+91);best=float('inf');curve=[]
    metrics=world_metrics(net,transform,data,split['validation'],'source_validation','initial');probe=dict(np.load(folder/'B_probe.npz'));metrics+=world_metrics(net,transform,probe,np.ones(len(probe['action']),bool),'B_probe','initial')
    for t in range(1,cfg['WM_pretrain_updates']+1):
        i=rng.choice(indices,128,replace=False);optimizer.zero_grad(set_to_none=True);loss=nn.functional.mse_loss(net(x[i]),y[i]);loss.backward();optimizer.step()
        if t%cfg['WM_validation_every']==0:
            with torch.no_grad():score=float(nn.functional.mse_loss(net(x[v]),y[v]))
            curve.append(dict(step=t,source_validation_scaled_MSE=score))
            if score<best:
                best=score;torch.save(dict(weights=deepcopy(net.state_dict()),optimizer=optimizer.state_dict(),step=t,transform=transform.dictionary(),score=score),folder/'WM_pretrained.pt')
    ck=torch.load(folder/'WM_pretrained.pt',weights_only=True);net.load_state_dict(ck['weights']);metrics+=world_metrics(net,transform,data,split['validation'],'source_validation','selected');metrics+=world_metrics(net,transform,probe,np.ones(len(probe['action']),bool),'B_probe','selected')
    pd.DataFrame(curve).to_csv(folder/'pretrain_curve.csv',index=False);pd.DataFrame(metrics).to_csv(folder/'pretrain_WM_metrics.csv',index=False)
    q=make_learner(seed,cfg);torch.save(dict(online=q.online_model.state_dict(),target=q.target_model.state_dict(),optimizer=q.optimizer.state_dict()),folder/'Q_initial.pt')
    write(folder/'pretrain_status.json',dict(status='complete',actual_gradients=cfg['WM_pretrain_updates'],selected_step=ck['step'],selected_score=ck['score'],selection='min source episode-heldout standardized delta MSE only; B probe never used for selection',Q_optimizer_steps=0,selected_weights_sha=tensor_sha(ck['weights']),initial_weights_sha=tensor_sha(torch.load(folder/'WM_initial.pt',weights_only=True)),Q_initial_sha=tensor_sha(q.online_model.state_dict()),wall_seconds=time.perf_counter()-tick))


def fingerprint(ctx):
    e=ctx['env'];rep=ctx['replay']
    return tensor_sha(dict(Q=ctx['learner'].online_model.state_dict(),target=ctx['learner'].target_model.state_dict(),Qopt=ctx['learner'].optimizer.state_dict(),WM=None if ctx['wm'] is None else ctx['wm'].state_dict(),WMopt=None if ctx['wm_opt'] is None else ctx['wm_opt'].state_dict(),replay=vars(rep),rng={k:v.bit_generator.state for k,v in ctx['rng'].items()},torch=torch.get_rng_state(),env=dict(state=e.unwrapped.state,gravity=e.unwrapped.gravity,force=e.unwrapped.force,elapsed=e._elapsed_steps,rng=e.unwrapped.np_random.bit_generator.state),step=ctx['step'],obs=ctx['obs'],episode=ctx['episode'],minute=ctx['minute'],counts=ctx['counts']))


def evaluate(model,gravity,seeds):
    env=environment(gravity);rows=[]
    for seed in seeds:
        obs,_=env.reset(seed=seed);ret=0.;actions=[]
        for t in range(200):
            with torch.no_grad():a=int(model(obs).values.q[0].argmax())
            obs,r,term,trunc,_=env.step(a);ret+=r;actions.append(a)
            if term or trunc:break
        rows.append(dict(eval_seed=seed,return_sum=ret,goal_success=bool(term),length=t+1,success_length=t+1 if term else np.nan,terminated=bool(term),truncated=bool(trunc),actions_sha256=hashlib.sha256(np.array(actions,np.int8).tobytes()).hexdigest()))
    env.close();return rows


def create_context(out,seed,arm,cfg):
    folder=out/f'seed_{seed}';learner=make_learner(seed,cfg);q0=torch.load(folder/'Q_initial.pt',weights_only=True);learner.online_model.load_state_dict(q0['online']);learner.target_model.load_state_dict(q0['target']);learner.optimizer.load_state_dict(q0['optimizer']);assert not learner.optimizer.state
    wm=None;wopt=None;transform=Transform.load(read(folder/'WM_transform_train_only.json'))
    if arm[0] in 'CDEF':
        wm=make_world(seed+(190 if arm[0]=='F' else 90))
        if arm[0]!='F':wm.load_state_dict(torch.load(folder/'WM_pretrained.pt',weights_only=True)['weights'])
        wopt=torch.optim.Adam(wm.parameters(),lr=cfg['WM_lr'],foreach=False)
    env=environment(cfg['gravity_A']);obs,_=env.reset(seed=seed+20000)
    return dict(learner=learner,wm=wm,wm_opt=wopt,transform=transform,env=env,obs=obs,step=0,episode=0,minute=0,
        replay=Replay(cfg['capacity']),rng={k:np.random.default_rng(seed+n) for k,n in [('behavior',101),('real',202),('wm',303),('plan',404)]},
        interactions=[],updates=[],wm_updates=[],evaluations=[],wm_metrics=[],qa=[],evaluation_QA=[],shift_QA=[],sync_steps=[],
        counts=dict(Q_Adam=0,real_backward=0,planning_backward=0,imagined_transitions=0,extra_real_TD1=0,WM_gradients=0,raw_prediction_out_of_bounds=0,wall_zeroed=0,nonfinite=0),
        torch_rng=torch.get_rng_state().clone(),initial_Q_sha=tensor_sha(learner.online_model.state_dict()),initial_WM_sha=None if wm is None else tensor_sha(wm.state_dict()))


def save_checkpoint(folder,ctx,label):
    l=ctx['learner'];wm=ctx['wm']
    torch.save(dict(online=l.online_model.state_dict(),target=l.target_model.state_dict(),optimizer=l.optimizer.state_dict(),wm=None if wm is None else wm.state_dict(),wm_optimizer=None if wm is None else ctx['wm_opt'].state_dict(),step=ctx['step'],counts=deepcopy(ctx['counts'])),folder/f'checkpoint_{label}.pt')


def train(out,seed,arm,cfg,*,steps,shift,remaining,profile=False):
    folder=out/f'seed_{seed}'/arm;folder.mkdir(parents=True,exist_ok=True);tick=time.perf_counter();letter=arm[0];n=1 if letter in 'AC' else 3;freeze=letter=='E'
    if (folder/'status.json').exists() and read(folder/'status.json')['status']=='complete':return read(folder/'status.json')
    if freeze:
        branch=out/f'seed_{seed}'/'D_Dyna_n_pretrained_adaptive'/'branch_at_shift.joblib';ctx=joblib.load(branch);torch.set_rng_state(ctx['torch_rng']);prefix_fingerprint=fingerprint(ctx)
        expected=read(branch.with_suffix('.json'));assert prefix_fingerprint==expected['fingerprint']
        ctx['evaluations']=[dict(r,reused_prefix=True) for r in ctx['evaluations']];ctx['interactions']=[];ctx['updates']=[];ctx['wm_updates']=[];ctx['qa']=[]
        write(folder/'branch_restoration.json',dict(status='pass',source=str(branch),source_sha256=sha(branch),exact_fingerprint=prefix_fingerprint,WM_frozen_sha=tensor_sha(ctx['wm'].state_dict()),global_step=ctx['step'],counts=ctx['counts']))
    elif (folder/'resume.joblib').exists():
        ctx=joblib.load(folder/'resume.joblib');torch.set_rng_state(ctx['torch_rng'])
    else:ctx=create_context(out,seed,arm,cfg)
    start_step=ctx['step'];base_counts=deepcopy(ctx['counts']);wm_start_sha=None if ctx['wm'] is None else tensor_sha(ctx['wm'].state_dict());start_fingerprint=fingerprint(ctx)
    learner=ctx['learner'];warm_tick=None;event_count=0;status='complete';reason=None
    src=out/f'seed_{seed}';data=dict(np.load(src/'source.npz'));val=np.load(src/'source_split.npz')['validation'];probe=dict(np.load(src/'B_probe.npz'))
    def assess(phase,label):
        before=fingerprint(ctx);gravity=cfg['gravity_A'] if phase=='A' else cfg['gravity_B']
        rows=evaluate(learner.online_model,gravity,cfg['evaluation_seeds'])
        for r in rows:r.update(seed=seed,arm=arm,step=ctx['step'],phase=phase,B_steps=ctx['step']-shift if phase=='B' else None,reused_prefix=False)
        ctx['evaluations'].extend(rows);assert before==fingerprint(ctx)
        ctx['evaluation_QA'].append(dict(step=ctx['step'],phase=phase,unchanged=True,fingerprint=before,label=label))
    def wm_assess(stage):
        if ctx['wm'] is not None:
            for label,d,mask in [('source_validation',data,val),('B_probe',probe,np.ones(len(probe['action']),bool))]:ctx['wm_metrics']+=world_metrics(ctx['wm'],ctx['transform'],d,mask,label,stage)
    if start_step==0:
        save_checkpoint(folder,ctx,'0')
        write(folder/'initialization.json',dict(Q_sha=ctx['initial_Q_sha'],Q_target_sha=tensor_sha(learner.target_model.state_dict()),Q_optimizer_empty=not bool(learner.optimizer.state),Q_replay_empty=len(ctx['replay'])==0,WM_sha=ctx['initial_WM_sha'],WM_optimizer_empty=ctx['wm_opt'] is None or not bool(ctx['wm_opt'].state),rng={k:v.bit_generator.state for k,v in ctx['rng'].items()}))
        if not profile:assess('A','initial');wm_assess('pretrain_or_random_initial')
    eval_B={shift+int(round((steps-shift)*f)) for f in cfg['B_evaluation_fractions'] if f>0}
    for t in range(start_step+1,steps+1):
        if time.perf_counter()-tick>remaining-15:status='partial';reason='summed_worker_wall_limit';break
        if t==shift+1:
            before_state=np.array(ctx['env'].unwrapped.state);before_elapsed=ctx['env']._elapsed_steps;change_dynamics(ctx['env'],cfg['gravity_B'])
            ctx['shift_QA'].append(dict(step=t,observation=ctx['obs'].tolist(),internal_state=before_state.tolist(),elapsed=before_elapsed,no_reset=True,gravity_after=ctx['env'].unwrapped.gravity))
        obs=ctx['obs'];eps=1-(1-cfg['epsilon_final'])*min(1.,(t-1)/((cfg['proposed_steps'] if profile else steps)*cfg['epsilon_decay_fraction']))
        with torch.no_grad():q=learner.online_model(obs).values.q[0].numpy()
        random=bool(ctx['rng']['behavior'].random()<eps);a=int(ctx['rng']['behavior'].integers(3)) if random else int(q.argmax())
        pred=predict_world(ctx['wm'],ctx['transform'],obs,[a])[0] if ctx['wm'] is not None else np.full(2,np.nan)
        nxt,r,term,trunc,_=ctx['env'].step(a);phase=int(t>shift)
        ctx['replay'].add(obs,a,r,nxt,term,trunc,phase,ctx['episode'],ctx['minute'])
        ctx['interactions'].append(dict(step=t,phase='B' if phase else 'A',episode=ctx['episode'],timestep=ctx['minute'],position=float(obs[0]),velocity=float(obs[1]),action=a,reward=r,next_position=float(nxt[0]),next_velocity=float(nxt[1]),terminated=term,truncated=trunc,epsilon=eps,random_branch=random,greedy_action=int(q.argmax()),gravity=ctx['env'].unwrapped.gravity,prequential_position_error=float(abs(pred[0]-(nxt[0]-obs[0]))),prequential_velocity_error=float(abs(pred[1]-(nxt[1]-obs[1])))))
        if ctx['wm'] is not None and not freeze and len(ctx['replay'])>=128 and t%4==0:
            b,_=ctx['replay'].sample(ctx['rng']['wm'],128);x=torch.from_numpy(ctx['transform'].inputs(b.observation.numpy(),b.action.numpy()));y=torch.from_numpy(ctx['transform'].targets(b.observation.numpy(),b.next_observation.numpy()))
            opt=ctx['wm_opt'];opt.zero_grad(set_to_none=True);loss=nn.functional.mse_loss(ctx['wm'](x),y);loss.backward()
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite WM loss')
            opt.step();ctx['counts']['WM_gradients']+=1;ctx['wm_updates'].append(dict(step=t,loss=float(loss.detach()),optimizer_step=int(next(iter(opt.state.values()))['step'])))
        if t>=cfg['learning_starts'] and t%cfg['update_every']==0:
            event_count+=1
            for sub in range(cfg['gradient_steps']):
                real,real_ids=ctx['replay'].sample(ctx['rng']['real'],128,n);plan=None;pqa=None
                keep=sub==0 and (t==1008 or t in [shift,steps] or t==((shift//16)+1)*16)
                if letter in 'CDEFG':
                    b,pids=ctx['replay'].sample(ctx['rng']['plan'],128)
                    if letter=='G':plan=b;ctx['counts']['extra_real_TD1']+=128
                    else:
                        plan,flags,raw=planning(ctx['wm'],ctx['transform'],b,pids,ctx['replay'])
                        for k in flags:ctx['counts']['raw_prediction_out_of_bounds' if k=='raw_out_of_bounds' else k]+=flags[k]
                        ctx['counts']['imagined_transitions']+=128
                        if keep:pqa=dict(origins=b.observation.numpy(),actions=b.action.numpy(),origin_ids=pids,raw_next=raw,WM_weights=deepcopy(ctx['wm'].state_dict()),predicted_next=plan.next_observation.numpy(),WM_SHA_before=tensor_sha(ctx['wm'].state_dict()))
                if keep:
                    before=deepcopy(learner.online_model.state_dict());target=deepcopy(learner.target_model.state_dict());optimizer_before=deepcopy(learner.optimizer.state_dict())
                u,qa=combined_update(learner,real,plan,keep=keep);ctx['counts']['Q_Adam']+=1;ctx['counts']['real_backward']+=1;ctx['counts']['planning_backward']+=int(plan is not None)
                ctx['updates'].append(dict(step=t,sub_update=sub,n=n,**u))
                if keep:
                    if pqa is not None:pqa['WM_SHA_after']=tensor_sha(ctx['wm'].state_dict());assert pqa['WM_SHA_after']==pqa['WM_SHA_before']
                    qa.update(step=t,sub_update=sub,Q_before=before,Q_after=deepcopy(learner.online_model.state_dict()),target_weights=target,optimizer_before=optimizer_before,optimizer_after=deepcopy(learner.optimizer.state_dict()),real_ids=real_ids,planning=pqa,real_batch=real,planning_batch=plan);ctx['qa'].append(qa)
        if t%cfg['target_sync']==0:
            learner.sync_target();ctx['sync_steps'].append(t)
        ctx['step']=t;ctx['obs']=nxt;ctx['minute']+=1
        if term or trunc:
            ctx['episode']+=1;ctx['minute']=0;ctx['obs'],_=ctx['env'].reset(seed=seed+20000+ctx['episode'])
            assert ctx['env'].unwrapped.gravity==(cfg['gravity_B'] if phase else cfg['gravity_A'])
        if t==1000:warm_tick=time.perf_counter()
        if not profile and t in {steps//4,shift}:
            save_checkpoint(folder,ctx,str(t));assess('A','pre_shift' if t==shift else 'quarter')
        if t==shift:
            if not profile:
                wm_assess('pre_shift');assess('B','B_zero_step')
                # Same frozen tensor/probe, reused metrics rather than a second fit.
                ctx['wm_metrics'] += [dict(r,stage='post_shift_zero_B',reused_same_tensor=True) for r in list(ctx['wm_metrics']) if r['stage']=='pre_shift']
            if letter=='D' and not profile:
                p=folder/'branch_at_shift.joblib';ctx['torch_rng']=torch.get_rng_state().clone();joblib.dump(ctx,p,compress=3);write(p.with_suffix('.json'),dict(step=t,fingerprint=fingerprint(ctx),counts=ctx['counts']))
        if not profile and t in eval_B:
            save_checkpoint(folder,ctx,str(t));assess('B','final' if t==steps else 'B_curve')
        if not profile and (t%10000==0 or t in [steps//4,shift,steps]):
            ctx['torch_rng']=torch.get_rng_state().clone();joblib.dump(ctx,folder/'resume.joblib',compress=3)
            log(f'{seed} {letter} {t}/{steps} Q{ctx["counts"]["Q_Adam"]} WM{ctx["counts"]["WM_gradients"]} wall{time.perf_counter()-tick:.1f}s')
    if not profile:wm_assess('final')
    save_checkpoint(folder,ctx,'final');ctx['torch_rng']=torch.get_rng_state().clone();joblib.dump(ctx,folder/'resume.joblib',compress=3)
    for key,name in [('interactions','interactions.csv.gz'),('updates','Q_updates.csv.gz'),('wm_updates','WM_updates.csv.gz'),('evaluations','evaluation.csv'),('wm_metrics','WM_metrics.csv')]:pd.DataFrame(ctx[key]).to_csv(folder/name,index=False)
    joblib.dump(ctx['qa'],folder/'actual_batch_QA.joblib',compress=3)
    local={k:ctx['counts'][k]-base_counts[k] for k in ctx['counts']}
    result=dict(status=status,reason=reason,seed=seed,arm=arm,step=ctx['step'],planned_steps=steps,new_interactions=ctx['step']-start_step,referenced_A_prefix=shift if freeze else 0,counts=ctx['counts'],local_counts=local,worker_wall_seconds=time.perf_counter()-tick,profile_update_region_seconds=None if warm_tick is None else time.perf_counter()-warm_tick,profile_update_region_steps=ctx['step']-1000 if warm_tick else None,Q_update_events=event_count,evaluation_queries=sum(r['length'] for r in ctx['evaluations'] if not r.get('reused_prefix',False)),WM_start_sha=wm_start_sha,WM_final_sha=None if ctx['wm'] is None else tensor_sha(ctx['wm'].state_dict()),WM_frozen=freeze,evaluation_QA=ctx['evaluation_QA'],shift_QA=ctx['shift_QA'],start_fingerprint=start_fingerprint,target_sync_steps=ctx['sync_steps'])
    write(folder/'status.json',result);return result


def prepare():
    configure();out=ROOT/'runs/mountaincar_adaptive'/datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True)
    cfg=read(CONFIG);write(out/'config_proposed.json',cfg)
    protected={str(p):sha(p) for p in (ROOT/'modular_rl').rglob('*.py')}
    for p in [ROOT/'AGENTS.md',*list((ROOT/'notebooks').rglob('*.ipynb'))]:
        if p.is_file():protected[str(p)]=sha(p)
    # No rehash of irrigation raw/prior runs. This task never writes to paju.
    write(out/'protected_inputs_sha256.json',protected)
    env_source=inspect.getsource(MountainCarEnv);(out/'installed_MountainCarEnv.py.txt').write_text(env_source)
    write(out/'preflight.json',dict(created=now(),git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),git_branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),gymnasium=gym.__version__,torch=torch.__version__,environment_source_sha=hashlib.sha256(env_source.encode()).hexdigest(),start_position='Gymnasium installed reset uniform(-0.6,-0.4), velocity0',task='reward -1; goal position>=0.5 and velocity>=0; TimeLimit200; source is simulated, not field',reference_files_missing_at_design_commit_0b97e45=['research/1_n_step_ddqn_mountaincar_comparison.py','research/3_dyna_ddqn_nstep_0step_mountaincar.py','examples/cartpole_dyna.py','MLPWorldModel','DynaLearner'],implementation='ReLU from installed MLPRepresentation default; experiment-only delta WM/packed replay/shared-Adam adapter; no core changes',device='cpu',threads=2))
    log(f'Prepared {out}')
    seed=cfg['seeds'][0];seed_data(out,seed,cfg);pretrain(out,seed,cfg)
    return out


def profile_and_freeze(out):
    configure();out=Path(out);cfg=read(out/'config_proposed.json');seed=cfg['seeds'][0];profiles=[];pdir=out/'profile';pdir.mkdir(exist_ok=True)
    # Source/pretrain are reused, never collected a second time for profiling.
    src=out/f'seed_{seed}';dst=pdir/f'seed_{seed}';dst.mkdir(exist_ok=True)
    for name in ['source.npz','source_split.npz','WM_transform_train_only.json','B_probe.npz','Q_initial.pt','WM_pretrained.pt']:
        import shutil
        shutil.copyfile(src/name,dst/name)
    for arm in [ARMS[1],ARMS[3]]:
        s=train(pdir,seed,arm,cfg,steps=cfg['profile_steps'],shift=cfg['profile_steps']//2,remaining=3600,profile=True)
        assert s['Q_update_events']>=100 and s['step']>=3000
        if arm[0]=='D':assert s['counts']['planning_backward']>0 and s['counts']['WM_gradients']>0
        profiles.append(s)
    rate_base=profiles[0]['profile_update_region_seconds']/profiles[0]['profile_update_region_steps'];rate_dyna=profiles[1]['profile_update_region_seconds']/profiles[1]['profile_update_region_steps']
    # Per seed: A/B/G = three baseline rates (G conservatively charged dyna),
    # C/D/F = three dyna rates, E half dyna. Conservative extra evaluation/save.
    def estimate(steps):return cfg['profile_estimate_safety_factor']*len(cfg['seeds'])*steps*(2*rate_base+4.5*rate_dyna)+600
    steps=cfg['proposed_steps'] if estimate(cfg['proposed_steps'])<=cfg['worker_wall_limit_seconds'] else cfg['reduced_steps']
    plan=dict(frozen_at=now(),baseline_seconds_per_step_after_warmup=rate_base,Dyna_seconds_per_step_after_warmup=rate_dyna,estimate_proposed_seconds=estimate(cfg['proposed_steps']),estimate_reduced_seconds=estimate(cfg['reduced_steps']),chosen_steps=steps,shift=steps//2,selection_uses='profile timings/counters only; no control evaluation was computed in profile',fits_limit_estimate=estimate(steps)<=cfg['worker_wall_limit_seconds'],profile_statuses=profiles)
    write(out/'profile_timing_budget_decision.json',plan);cfg.update(actual_steps=steps,shift=steps//2)
    write(out/'config.json',cfg)
    sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),CONFIG]}
    frozen=out/'source_frozen';frozen.mkdir(exist_ok=True)
    for rel in sources:
        p=ROOT/rel;(frozen/p.name).write_bytes(p.read_bytes())
    write(out/'manifest_frozen.json',dict(frozen_at=now(),config=cfg,source_sha256=sources,config_sha256=sha(out/'config.json'),profile_sha256=sha(out/'profile_timing_budget_decision.json'),preflight_sha256=sha(out/'preflight.json'),arms=ARMS,seed_order=cfg['seeds'],primary='B return trapezoid AUC normalized by60000 or40000 and final checkpoint; no test-based selection',source_validation='episode%5=4; both collection policies',evaluation_protocol='same10 reset seeds, independent env/RNG; goal termination success; B0 reuses D prefix for E',planning_horizon=1,imagined_to_imagined_chains=0,planning_environment_queries=0,known_task_hybrid=True))
    write(out/'manifest_sha256.json',dict(sha256=sha(out/'manifest_frozen.json')));log(f'Frozen main steps={steps}; estimate={estimate(steps):.1f}s')


def worker(out):
    configure();out=Path(out);m=read(out/'manifest_frozen.json');cfg=m['config'];assert sha(out/'manifest_frozen.json')==read(out/'manifest_sha256.json')['sha256']
    for rel,h in m['source_sha256'].items():assert sha(ROOT/rel)==h
    assert (out/'smoke_validation.json').exists() and read(out/'smoke_validation.json')['status']=='pass'
    receipt=out/'worker_receipts.json';ledger=read(receipt) if receipt.exists() else dict(limit_seconds=14400,phases=[],active=None)
    if ledger['active'] is not None:raise RuntimeError('Unreceipted previous worker; preserve and account failed wall before resuming')
    launch=time.perf_counter()
    def remaining():return cfg['worker_wall_limit_seconds']-sum(r['wall_seconds'] for r in ledger['phases'])
    def phase(name,fn):
        ledger['active']=dict(name=name,start=now());write(receipt,ledger);t=time.perf_counter();status='complete'
        try:return fn()
        except Exception:
            status='failed';raise
        finally:
            ledger['phases'].append(dict(name=name,status=status,wall_seconds=time.perf_counter()-t));ledger['active']=None;write(receipt,ledger)
    # First-seed source/pretrain were measured before profile; charge once.
    for kind in ['source','pretrain']:
        name=f'{cfg["seeds"][0]}_{kind}'
        if not any(p['name']==name for p in ledger['phases']):ledger['phases'].append(dict(name=name,status='complete',wall_seconds=read(out/f'seed_{cfg["seeds"][0]}'/f'{kind}_status.json')['wall_seconds'],pre_profile_reused=True))
    write(receipt,ledger);statuses=[];stopped=False
    for seed in cfg['seeds']:
        for kind,fn in [('source',seed_data),('pretrain',pretrain)]:
            if not (out/f'seed_{seed}'/f'{kind}_status.json').exists():phase(f'{seed}_{kind}',lambda fn=fn:fn(out,seed,cfg))
        for arm in ARMS:
            p=out/f'seed_{seed}'/arm/'status.json'
            if p.exists() and read(p)['status']=='complete':s=read(p)
            elif remaining()<30 or stopped:
                s=dict(seed=seed,arm=arm,status='not_run',reason='summed_worker_wall_limit_or_prior_partial',new_interactions=0,worker_wall_seconds=0);stopped=True
            else:
                s=phase(f'{seed}_{arm}',lambda:train(out,seed,arm,cfg,steps=cfg['actual_steps'],shift=cfg['shift'],remaining=remaining()))
                if s['status']!='complete':stopped=True
            statuses.append(s);write(out/'run_status.json',statuses)
        if stopped:break
    for seed in cfg['seeds']:
        for arm in ARMS:
            if not any(s['seed']==seed and s['arm']==arm for s in statuses):statuses.append(dict(seed=seed,arm=arm,status='not_run',reason='matrix_order_budget',new_interactions=0))
    write(out/'run_status.json',statuses);write(out/'runtime.json',dict(worker_wall_charged=sum(r['wall_seconds'] for r in ledger['phases']),worker_wall_limit=14400,worker_launch_elapsed=time.perf_counter()-launch,profile_wall_seconds=sum(s['worker_wall_seconds'] for s in read(out/'profile_timing_budget_decision.json')['profile_statuses']),complete=sum(s['status']=='complete' for s in statuses),planned=len(ARMS)*len(cfg['seeds']),API_requests=0,device_commands=0))
    log(f'WORKER FINISHED complete={sum(s["status"]=="complete" for s in statuses)}/{len(statuses)} wall={sum(r["wall_seconds"] for r in ledger["phases"]):.1f}s')


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare-only',action='store_true');p.add_argument('--profile-only',action='store_true');p.add_argument('--worker-only',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args()
    if a.prepare_only:prepare()
    elif a.profile_only:profile_and_freeze(a.run)
    elif a.worker_only:worker(a.run)
    else:
        out=prepare();profile_and_freeze(out)
        from .validate_mountaincar_adaptive import smoke
        smoke(out);worker(out)


if __name__=='__main__':
    # Portable torch/joblib class names, including exact branch and resume state.
    from experiments import mountaincar_adaptive as api
    api.main()
