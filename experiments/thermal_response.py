"""Synthetic, fully observed two-node thermal dynamics and DDQN/WM adapters.

Reuses the frozen MountainCar factual replay contract and ModularRL DDQN/WM
components. No simulator is accessible to planning; known clock/reward are hybrid.
"""
from collections import Counter
from copy import deepcopy
from functools import lru_cache
import hashlib
import math
import gymnasium as gym
import numpy as np
import torch
from torch import nn
from scipy.linalg import expm
from modular_rl.model import Model, InputAdapter
from modular_rl.component.representation import MLPRepresentation
from modular_rl.component.estimator import DiscreteQEstimator
from modular_rl.component.action_selector import EpsilonGreedyActionSelector
from modular_rl.component.target_generator import TD0TargetGenerator, NStepTargetGenerator
from modular_rl.component.update_rule import TDLossUpdateRule
from modular_rl.component.world_model import MLPWorldModel
from modular_rl.data import TransitionBatch, SequenceBatch
from modular_rl.data.world_model import WorldModelPrediction
from modular_rl.learner import DoubleDQNLearner
from .mountaincar_adaptive import Replay as FactualReplay, tensor_sha, configure, read, write, sha, now, ROOT

QUERY_COUNTS = Counter()
OMEGA = 2 * np.pi / 1440
ARMS = ['A_DDQN_1', 'B_DDQN_10', 'C_Dyna_1', 'D_Dyna_10']
EXTRA = 'E_Dyna_10_frozen'
RESPONSES = {'short': 2., 'long': 20.}


@lru_cache(maxsize=4)
def matrices(cb, h):
    """Exact one-minute ZOH, input order [u,Tout]; never used by the WM."""
    a = np.array([[-(2+h)/10, 2/10], [2/cb, -2/cb]], float)
    b = np.array([[0, h/10], [12/cb, 0]], float)
    augmented = np.zeros((4, 4)); augmented[:2, :2] = a; augmented[:2, 2:] = b
    discrete = expm(augmented)
    return a, b, discrete[:2, :2], discrete[:2, 2:]


class ThermalEnv(gym.Env):
    """No queues, clipping or hidden actuator history. Native state is Ti,Tb,phi."""
    metadata = {}
    def __init__(self, cb, h, role='target'):
        self.cb, self.h, self.role = cb, h, role
        _, _, self.ad, self.bd = matrices(cb, h)
        self.action_space = gym.spaces.Discrete(2)
        self.observation_space = gym.spaces.Box(np.array([-np.inf,-np.inf,-1,-1],np.float32), np.array([np.inf,np.inf,1,1],np.float32))
        self.state = None
    def observation(self):
        ti, tb, phi = self.state
        return np.array([ti,tb,np.sin(phi),np.cos(phi)],np.float32)
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        ti = self.np_random.uniform(18,24)
        self.state = np.array([ti,ti+self.np_random.uniform(0,3),self.np_random.uniform(0,2*np.pi)])
        return self.observation(), {}
    def step(self, action):
        if action not in (0,1): raise ValueError('thermal action must be0/1')
        ti, tb, phi = self.state
        next_t = self.ad @ [ti,tb] + self.bd @ [action,15+2*np.sin(phi)]
        self.state = np.array([*next_t,(phi+OMEGA)%(2*np.pi)])
        QUERY_COUNTS[self.role] += 1
        obs = self.observation()
        # Reward uses native integrated Ti, without observation rounding/shaping.
        reward = -max(0.,21.5-next_t[0],next_t[0]-22.5)
        return obs, float(reward), False, False, {}


def environment(response, h=1.2, role='target'):
    return gym.wrappers.TimeLimit(ThermalEnv(RESPONSES[response],h,role),max_episode_steps=240)


def normalize(x):
    """Fixed, shared temperature transform; phase is unchanged."""
    if isinstance(x,torch.Tensor):
        return torch.cat(((x[...,:2]-22)/10,x[...,2:]),-1)
    result = np.asarray(x).copy(); result[...,:2] = (result[...,:2]-22)/10
    return result


class ThermalInput(InputAdapter):
    def __call__(self, observation, *, device, float_dtype):
        return normalize(super().__call__(observation,device=device,float_dtype=float_dtype))


def make_learner(seed, cfg):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = Model(MLPRepresentation(4,(64,64),activation=nn.Tanh),DiscreteQEstimator(64,2),EpsilonGreedyActionSelector(1.),ThermalInput()).float()
    opt = torch.optim.Adam(model.parameters(),lr=cfg['Q_lr'],foreach=False)
    learner = DoubleDQNLearner(model,deepcopy(model),opt,TD0TargetGenerator(cfg['gamma']),TDLossUpdateRule(nn.SmoothL1Loss(reduction='none')),n_step_target_generator=NStepTargetGenerator(cfg['gamma']))
    learner.sync_target()
    return learner


class ThermalReplay(FactualReplay):
    """Four-dimensional adapter. Sequence sampling avoids scanning capacity×n.

    Every factual boundary is retained. Only a suffix with insufficient observed
    data and no observed boundary is ineligible. Readiness does not affect WM TD1.
    """
    def __init__(self, capacity=20000):
        super().__init__(capacity)
        self.obs = np.zeros((capacity,4),np.float32); self.nxt = np.zeros_like(self.obs)
        for key in ['action','reward','phase','episode','minute']:getattr(self,key).fill(0)
        self.last_boundary = -1
    def add(self, *args):
        super().add(*args)
        if args[4] or args[5]:self.last_boundary=self.total-1
    def sample(self, rng, batch, n=1):
        if n==1:return super().sample(rng,batch,n)
        low = max(0,self.total-self.capacity)
        high = max(self.total-n,self.last_boundary)
        ids = rng.choice(high-low+1,batch,replace=False)+low
        slots = (ids[:,None]+np.arange(n))%self.capacity
        available=ids[:,None]+np.arange(n)<self.total
        boundary=(self.term[slots]|self.trunc[slots])&available
        horizon=np.where(boundary.any(1),boundary.argmax(1)+1,n)
        valid=np.arange(n)<horizon[:,None]
        assert np.all((ids[:,None]+np.arange(n))[valid]<self.total)
        def array(x):
            result=x[slots].copy();result[~valid]=0
            return torch.from_numpy(result)
        return SequenceBatch(observation=array(self.obs),action=array(self.action),reward=array(self.reward),next_observation=array(self.nxt),terminated=array(self.term),truncated=array(self.trunc),valid=torch.from_numpy(valid),horizon=torch.from_numpy(horizon)),ids


class ThermalWorldModel(MLPWorldModel):
    """Framework WM input/checkpoint contract with Tanh two-temperature head.

    Fixed native-to-network transform, source-train delta scale only. Reward and
    phase are known task functions; termination is always false (unused logit).
    Parent generic learned reward/termination heads are removed in this adapter.
    No matrices, cb, h, phase label or environment is stored by this model.
    """
    def __init__(self, scale):
        super().__init__(4,2,hidden_dims=(64,64),delta_weight=1.,reward_weight=0.,termination_weight=0.)
        for i, layer in enumerate(self.network):
            if isinstance(layer,nn.ReLU):self.network[i]=nn.Tanh()
        self.delta_head=nn.Linear(64,2)
        del self.reward_head;del self.termination_head
        self.register_buffer('delta_scale',torch.as_tensor(scale,dtype=torch.float32))
    def _configuration(self):return (*super()._configuration(),'thermal-delta2-clock-reward-v1')
    def standardized_delta(self, observation, action):
        inputs=torch.cat((normalize(observation),nn.functional.one_hot(action.long(),2).to(observation)),-1)
        return self.delta_head(self.network(inputs))
    def _predict(self, observation, action):
        dt=self.standardized_delta(observation,action)*self.delta_scale
        sin, cos=observation[:,2],observation[:,3]
        rotation=torch.stack((sin*math.cos(OMEGA)+cos*math.sin(OMEGA),cos*math.cos(OMEGA)-sin*math.sin(OMEGA)),1)
        nxt=torch.cat((observation[:,:2]+dt,rotation),1)
        reward=-torch.maximum(torch.maximum(21.5-nxt[:,0],nxt[:,0]-22.5),torch.zeros_like(nxt[:,0]))
        zeros=torch.zeros_like(reward)
        return WorldModelPrediction(nxt-observation,reward,zeros,nxt,zeros)
    def learn_delta(self,batch,optimizer):
        self._validate_batch(batch);self._validate_optimizer(optimizer)
        optimizer.zero_grad(set_to_none=True)
        loss=nn.functional.mse_loss(self.standardized_delta(batch.observation.detach(),batch.action),(batch.next_observation[:,:2]-batch.observation[:,:2]).detach()/self.delta_scale)
        if not torch.isfinite(loss):raise FloatingPointError('nonfinite WM loss')
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.parameters()):raise FloatingPointError('nonfinite WM gradient')
        optimizer.step();self._training_steps+=1
        return float(loss.detach())


def make_world(seed, scale):
    with torch.random.fork_rng():
        torch.manual_seed(seed+90)
        return ThermalWorldModel(scale)


def loss_details(learner,batch):
    seq=isinstance(batch,SequenceBatch)
    obs=batch.observation[:,0] if seq else batch.observation
    action=batch.action[:,0] if seq else batch.action
    pred=learner.online_model(obs).values.q[0].gather(1,action[:,None]).squeeze(1)
    with torch.no_grad():
        nxt=batch.next_observation[torch.arange(len(obs)),batch.horizon-1] if seq else batch.next_observation
        value=learner._bootstrap(nxt,len(obs),next(learner.online_model.parameters()),n_actions=2)
        target=learner.n_step_target_generator.generate(batch.reward,value,batch.terminated,batch.valid) if seq else learner.target_generator.generate(batch.reward,value,batch.terminated)
    result=learner.update_rule.compute(pred,target)
    return result.loss,dict(observation=obs.numpy(),action=action.numpy(),next_observation=nxt.numpy(),reward=batch.reward.numpy(),terminated=batch.terminated.numpy(),truncated=batch.truncated.numpy(),horizon=batch.horizon.numpy() if seq else np.ones(len(obs),int),next_value=value.numpy(),target=target.numpy(),prediction=pred.detach().numpy())


def combined_update(learner,real,plan=None,keep=False):
    opt=learner.optimizer;opt.zero_grad(set_to_none=True)
    loss,real_trace=loss_details(learner,real);loss.backward()
    real_gradient=torch.cat([p.grad.flatten().clone() for p in learner.online_model.parameters()]) if keep else None
    plan_trace=None;plan_loss=None
    if plan is not None:
        plan_loss,plan_trace=loss_details(learner,plan);plan_loss.backward()
    total_gradient=torch.cat([p.grad.flatten().clone() for p in learner.online_model.parameters()]) if keep else None
    norm=torch.nn.utils.clip_grad_norm_(learner.online_model.parameters(),10.)
    if not torch.isfinite(norm):raise FloatingPointError('nonfinite Q gradient')
    opt.step()
    row=dict(real_loss=float(loss.detach()),plan_loss=None if plan_loss is None else float(plan_loss.detach()),grad_norm_before=float(norm),optimizer_step=int(next(iter(opt.state.values()))['step']))
    trace=dict(real=real_trace,plan=plan_trace,real_gradient=None if real_gradient is None else real_gradient.numpy(),total_gradient=None if total_gradient is None else total_gradient.numpy()) if keep else None
    return row,trace


def planning(wm,batch,origin_ids,replay,source_range):
    """Only learned WM forward; no simulator handle or next-state correction."""
    with torch.no_grad():prediction=wm.predict(batch.observation,batch.action)
    raw=prediction.next_observation
    if not torch.isfinite(raw).all():raise FloatingPointError('nonfinite raw WM; no replacement or clipping')
    native=raw.numpy();outside=((native[:,:2]<source_range[0])|(native[:,:2]>source_range[1])).any(1)
    result=TransitionBatch(batch.observation,batch.action,prediction.reward,raw,torch.zeros(len(raw),dtype=torch.bool),torch.from_numpy(replay.minute[origin_ids%replay.capacity]==239))
    return result,dict(raw_outside_source_range=int(outside.sum()),nonfinite=0),native.copy()


def collect(response,count,seed,h,role):
    env=environment(response,h,role);rng=np.random.default_rng(seed+11)
    obs,_=env.reset(seed=seed);episode=0;minute=0;rows=[]
    for _ in range(count):
        policy='random' if episode%2==0 else 'threshold'
        a=int(rng.integers(2)) if policy=='random' else int(obs[0]<22)
        nxt,r,term,trunc,_=env.step(a)
        rows.append((obs.copy(),a,r,nxt.copy(),term,trunc,episode,minute,policy));obs=nxt;minute+=1
        if term or trunc:episode+=1;minute=0;obs,_=env.reset(seed=seed+episode)
    env.close()
    return dict(observation=np.stack([r[0] for r in rows]),action=np.array([r[1] for r in rows],np.int64),reward=np.array([r[2] for r in rows],np.float32),next_observation=np.stack([r[3] for r in rows]),terminated=np.array([r[4] for r in rows]),truncated=np.array([r[5] for r in rows]),episode=np.array([r[6] for r in rows]),timestep=np.array([r[7] for r in rows]),policy=np.array([r[8] for r in rows]))


def world_metrics(wm,data,mask,label,stage):
    obs=data['observation'][mask];action=data['action'][mask]
    with torch.no_grad():pred=wm.predict(obs,action).next_observation[:,:2].numpy()
    error=np.abs(pred-data['next_observation'][mask,:2]);rows=[]
    for a in [-1,0,1]:
        use=np.ones(len(obs),bool) if a==-1 else action==a
        for j,name in enumerate(['Ti','Tb']):rows.append(dict(stage=stage,probe=label,action=a,rows=int(use.sum()),target=name,MAE=float(error[use,j].mean()) if use.any() else None))
    return rows


def evaluate(model,response,seeds,role='evaluation',policy=None,curves=False):
    env=environment(response,1.2,role);rows=[];trajectory=[]
    for seed in seeds:
        obs,_=env.reset(seed=seed);initial=obs.copy();ret=0.;actions=[];temp=[];max_on=0;on=0
        for minute in range(240):
            if policy is not None:a={'OFF':0,'ON':1,'threshold':int(obs[0]<22)}[policy]
            else:
                with torch.no_grad():a=int(model(obs).values.q[0].argmax())
            before=obs.copy();obs,r,term,trunc,_=env.step(a);ret+=r;actions.append(a);temp.append(obs[0]);on=on+1 if a else 0;max_on=max(max_on,on)
            if curves:trajectory.append(dict(eval_seed=seed,minute=minute,action=a,Ti=float(before[0]),Tb=float(before[1]),next_Ti=float(obs[0]),next_Tb=float(obs[1]),reward=r))
            assert not term
            if trunc:break
        t=np.asarray(temp)
        rows.append(dict(eval_seed=seed,return_sum=ret,reward_per_minute=ret/240,band_fraction=float(((t>=21.5)&(t<=22.5)).mean()),Ti_MAE=float(np.abs(t-22).mean()),below_fraction=float((t<21.5).mean()),above_fraction=float((t>22.5).mean()),ON_minutes=int(sum(actions)),max_consecutive_ON=max_on,length=240,terminated=False,truncated=True,actions_sha256=hashlib.sha256(np.array(actions,np.int8).tobytes()).hexdigest(),initial_Ti=float(initial[0]),initial_Tb=float(initial[1]),initial_sin=float(initial[2]),initial_cos=float(initial[3])))
    env.close()
    return rows,trajectory
