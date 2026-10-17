"""Saved thermal update audit; no collection, fitting, or sequential clone training.

Every Adam branch reloads one historical pre-update Q and its optimizer. Oracle
queries are diagnostic only. The renderer is a separate, saved-results-only CLI.
"""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import time
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from . import thermal_response as core
from . import thermal_response_run as base
from .thermal_planning import rollout_plan

TIMES = (512, 1000, 2000, 4000, 6000, 10000)
ARMS = ('R1P1', 'R10P1', 'R1P10', 'R10P10')
DEFAULT_RUN = core.ROOT / 'runs/thermal_planning/20261017_143441'


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def band(ti):
    return 'cold' if ti < 21.5 else 'hot' if ti > 22.5 else 'band'


def batch_arrays(batch):
    seq = isinstance(batch, core.SequenceBatch)
    def a(key):
        x = getattr(batch, key).detach().cpu().numpy()
        return x if seq else x[:, None]
    return {k: a(k) for k in ('observation', 'action', 'reward', 'next_observation', 'terminated', 'truncated')} | {
        'horizon': batch.horizon.numpy() if seq else np.ones(len(batch.action), int)}


def independent_target(rewards, endpoint_value, horizon, terminal, gamma=.99):
    """Explicit scalar summation, independent of framework target generators."""
    return np.array([sum(gamma**j * float(rewards[i, j]) for j in range(int(m)))
                     + (0 if terminal[i, int(m)-1] else gamma**int(m)*float(endpoint_value[i]))
                     for i, m in enumerate(horizon)])


class Audit:
    def __init__(self, out, worker_cap=1200):
        self.out = Path(out)
        self.tick = time.perf_counter()
        self.cap = worker_cap
        self.cost = Counter()
        self.inventory = {}
        self.results = {}

    def check(self):
        if time.perf_counter()-self.tick >= self.cap:
            raise TimeoutError('analysis worker cap; completed tables retained')

    def record(self, path, role, grade='actual', reason=''):
        p = Path(path).resolve()
        if str(p) not in self.inventory:
            exists = p.is_file()
            self.inventory[str(p)] = dict(path=str(p), role=role, grade=grade if exists else 'unavailable',
                reason=reason if exists else 'file absent', sha256=file_sha(p) if exists else None,
                bytes=p.stat().st_size if exists else None, modified_ns=p.stat().st_mtime_ns if exists else None)
        return p

    def read(self, path, role):
        p = self.record(path, role)
        return json.loads(p.read_text())

    def csv(self, path, role):
        return pd.read_csv(self.record(path, role))

    def load(self, path, role):
        return torch.load(self.record(path, role), weights_only=True, map_location='cpu')

    def qv(self, model, states, grad=False):
        x = torch.as_tensor(np.asarray(states), dtype=torch.float32)
        self.cost['Q_forward_calls'] += 1
        self.cost['Q_forward_rows'] += len(x)
        with torch.set_grad_enabled(grad):
            return model(x).values.q[0]

    def wm_step(self, wm, states, actions):
        self.cost['WM_forward_calls'] += 1
        self.cost['WM_forward_rows'] += len(states)
        with torch.no_grad():
            p = wm.predict(np.asarray(states, np.float32), np.asarray(actions, np.int64))
        return p.next_observation.numpy(), p.reward.numpy()

    def bootstrap(self, q, states):
        online = self.qv(q.online_model, states).numpy()
        target = self.qv(q.target_model, states).numpy()
        return target[np.arange(len(online)), online.argmax(1)]

    def oracle(self, response, state, actions=None, q=None, first=None, horizon=None, minute=0):
        """Authoritative TimeLimit + physics; independent state, open or closed loop.

        The historical native float64 latent state was not saved. Reconstruction
        starts from the saved float32 observation; factual agreement is checked
        at explicit observation-rounding tolerance before interpreting targets.
        """
        env = core.environment(response, role='cause_audit_oracle')
        env.unwrapped.state = np.array([state[0], state[1], np.arctan2(state[2], state[3])], float)
        env._elapsed_steps = int(minute)
        n = len(actions) if actions is not None else int(horizon)
        states, rewards, used = [], [], []
        current = np.asarray(state, np.float32)
        for j in range(n):
            if self.cost['diagnostic_oracle_step_queries'] >= 200000:
                raise RuntimeError('oracle cap')
            a = int(actions[j]) if actions is not None else int(first if j == 0 else self.qv(q.online_model, current[None]).argmax(1)[0])
            nxt, reward, term, trunc, _ = env.step(a)
            self.cost['diagnostic_oracle_step_queries'] += 1
            states.append(nxt); rewards.append(reward); used.append(a); current = nxt
            if term or trunc:
                break
        env.close()
        return np.asarray(states), np.asarray(rewards), np.asarray(used)

    def model_roll(self, wm, q, state, first, horizon):
        states, rewards, actions = [], [], []
        x = np.asarray(state, np.float32)[None]
        for j in range(horizon):
            a = int(first if j == 0 else self.qv(q.online_model, x).argmax(1)[0])
            x, r = self.wm_step(wm, x, [a])
            states.append(x[0].copy()); rewards.append(r[0]); actions.append(a)
        return np.asarray(states), np.asarray(rewards), np.asarray(actions)

    def target_parts(self, q, states, rewards):
        n = len(rewards)
        reward = float(np.dot(.99**np.arange(n), rewards))
        boot = float(.99**n*self.bootstrap(q, states[-1:])[0])
        return reward, boot

    def add(self, table, row):
        self.results.setdefault(table, []).append(row)

    def flush(self):
        for name, rows in self.results.items():
            pd.DataFrame(rows).to_csv(self.out/(name+'.csv'), index=False)
        pd.DataFrame(self.inventory.values()).to_csv(self.out/'evidence_inventory.csv', index=False)


def make_probes(audit, run, statuses):
    """Freeze stratified IDs before inference; same 32 raw states across arms."""
    rule = 'source-train + existing target-probe + factual(first seed R1P1 <=10000); sorted band/Tb-Ti/phase strata, round-robin earliest IDs; max32 per response'
    save_json(audit.out/'probe_selection_rule.json', dict(rule=rule, result_dependent_selection=False))
    probes = {}
    for response in ('long', 'short'):
        s = next(x for x in statuses if x['response']==response and x['seed']==20261028 and x['arm']=='R1P1')
        root = Path(s['source_root'])
        pools = []
        for name in ('source', 'target_probe'):
            data = dict(np.load(audit.record(root/(name+'.npz'), name+' fixed probe support')))
            use = np.flatnonzero(data['episode']%5 != 4) if name=='source' else np.arange(len(data['action']))
            pools.extend((name, int(i), data['observation'][i]) for i in use)
        factual = audit.csv(Path(s['folder'])/'interactions.csv.gz', 'factual probe support').iloc[:10000]
        pools.extend(('factual', int(i), x) for i,x in enumerate(factual[['Ti','Tb','sin','cos']].to_numpy(np.float32)))
        groups = {}
        for origin, i, x in pools:
            key = (band(x[0]), int(np.digitize(x[1]-x[0], [-1,0,1,3])), int((np.arctan2(x[2],x[3])%(2*np.pi))//(np.pi/2)))
            groups.setdefault(key, []).append((origin, i, x))
        selected = []
        for rank in range(32):
            for key in sorted(groups):
                if rank < len(groups[key]) and len(selected)<32:
                    origin, i, x = groups[key][rank]
                    selected.append(x)
                    audit.add('common_probes', dict(response=response, probe=len(selected)-1, pool=origin, sample_id=i,
                        Ti=x[0], Tb=x[1], sin=x[2], cos=x[3], band=key[0], delta_bin=key[1], phase_bin=key[2]))
            if len(selected)==32:
                break
        probes[response] = np.asarray(selected, np.float32)
    audit.flush()
    return probes


def verify_snapshot(a, q, wm, trace, factual, identity, source_range):
    """H0: independently compare actual tensors, targets, origins, and boundaries."""
    step = trace['step']
    p = trace['planning']
    for branch, key, ids in [('real','real_batch', trace['real_ids']), ('plan','planning_batch', p['origin_ids'])]:
        d, batch = trace[branch], trace[key]
        arrays = batch_arrays(batch)
        ids = np.asarray(ids)
        np.testing.assert_array_equal(arrays['observation'][:,0], factual[['Ti','Tb','sin','cos']].to_numpy(np.float32)[ids])
        np.testing.assert_array_equal(arrays['action'][:,0], factual.action.to_numpy()[ids])
        end = d['next_observation']
        next_values = a.bootstrap(q, end)
        np.testing.assert_allclose(next_values, d['next_value'], atol=0, rtol=0)
        target = independent_target(arrays['reward'], next_values, arrays['horizon'], arrays['terminated'])
        np.testing.assert_allclose(target, d['target'], atol=5e-6, rtol=2e-6)
        values = a.qv(q.online_model, d['observation']).numpy()
        np.testing.assert_array_equal(values[np.arange(len(ids)),d['action']], d['prediction'])
        maximum_target_error = float(np.max(np.abs(target-d['target'])))
        for i, origin in enumerate(ids):
            m = int(arrays['horizon'][i]); minute = int(factual.minute.iloc[origin])
            assert m <= 240-minute and not arrays['terminated'][i,:m].any()
            np.testing.assert_array_equal(arrays['truncated'][i,:m], minute+np.arange(m)==239)
            if branch=='real':
                assert origin+m<=step
                idx = np.arange(origin,origin+m)
                assert factual.episode.iloc[idx].nunique()==1
                np.testing.assert_array_equal(arrays['action'][i,:m],factual.action.to_numpy()[idx])
                np.testing.assert_allclose(arrays['reward'][i,:m],factual.reward.to_numpy()[idx],atol=3e-7,rtol=1e-7)
                np.testing.assert_array_equal(arrays['next_observation'][i,:m],factual[['next_Ti','next_Tb','next_sin','next_cos']].to_numpy(np.float32)[idx])
                native_reward = -np.maximum.reduce([np.zeros(m),21.5-arrays['next_observation'][i,:m,0],arrays['next_observation'][i,:m,0]-22.5])
                np.testing.assert_allclose(native_reward,arrays['reward'][i,:m],atol=2e-6,rtol=0)
            else:
                for j in range(m):
                    x = arrays['observation'][i,j:j+1]
                    if j:
                        np.testing.assert_array_equal(x[0],arrays['next_observation'][i,j-1])
                        assert arrays['action'][i,j] == int(a.qv(q.online_model,x).argmax(1)[0])
                    nx, rr = a.wm_step(wm,x,[arrays['action'][i,j]])
                    np.testing.assert_allclose(nx[0],arrays['next_observation'][i,j],atol=4e-6,rtol=0)
                    np.testing.assert_allclose(rr[0],arrays['reward'][i,j],atol=4e-6,rtol=0)
        for i, origin in enumerate(ids):
            m = int(arrays['horizon'][i]); y = arrays['reward'][i,:m]
            reward = float(np.dot(.99**np.arange(m),y)); boot=float(d['target'][i]-reward)
            x = d['observation'][i]
            a.add('actual_sample_terms',identity|dict(branch=branch,row=i,origin_id=int(origin),action=int(d['action'][i]),horizon=m,
                Ti=x[0],Tb=x[1],sin=x[2],cos=x[3],band=band(x[0]),reward_sum=reward,bootstrap=boot,target=d['target'][i],
                Q_OFF=values[i,0],Q_ON=values[i,1],TD=d['target'][i]-d['prediction'][i],linear_SmoothL1=abs(d['target'][i]-d['prediction'][i])>1,
                collection_epsilon=factual.epsilon.iloc[origin],update_epsilon=float(factual.epsilon.iloc[step-1]),age=step-1-int(origin),minute=int(factual.minute.iloc[origin]),
                outside_source_range=bool(((x[:2]<source_range[0])|(x[:2]>source_range[1])).any())))
        a.add('H0_checks',identity|dict(branch=branch,rows=len(ids),target_max_abs_error=maximum_target_error,passed=True))
    assert all(not x.requires_grad for b in (trace['real_batch'],trace['planning_batch']) for x in (b.observation,b.next_observation,b.reward))
    assert p['WM_SHA_before']==p['WM_SHA_after']
    if 'WM_SHA_after_Q' in p:
        assert p['WM_SHA_before']==p['WM_SHA_after_Q']
        assert p['WM_gradient_SHA_before_Q']==p['WM_gradient_SHA_after_Q']
    real = batch_arrays(trace['real_batch'])
    for i, origin in enumerate(trace['real_ids']):
        m=int(real['horizon'][i]); idx=np.arange(origin+1,origin+m,dtype=int)
        nongreedy=0
        if len(idx):
            greedy=a.qv(q.online_model,factual[['Ti','Tb','sin','cos']].to_numpy(np.float32)[idx]).argmax(1).numpy()
            nongreedy=int((greedy!=factual.action.to_numpy()[idx]).sum())
        a.add('behavior_continuation',identity|dict(origin_id=int(origin),first_action=int(real['action'][i,0]),future_actions=len(idx),nongreedy=nongreedy,
            any_mismatch=nongreedy>0,logged_random_branches=int(factual.random_branch.to_numpy()[idx].sum()),
            logged_nongreedy_at_collection=int((factual.action.to_numpy()[idx]!=factual.greedy_action.to_numpy()[idx]).sum()),
            mean_future_epsilon=float(factual.epsilon.to_numpy()[idx].mean()) if len(idx) else None,age=step-1-int(origin)))


def decompose(a, q, wm, factual, trace, identity):
    """Same origins, same endpoint rule; algebra separates three mechanisms."""
    origins=np.sort(np.unique(trace['real_ids'])); step=trace['step']
    use=[]
    for action in (0,1):
        good=[int(i) for i in origins if factual.action.iloc[i]==action and i+min(10,240-int(factual.minute.iloc[i]))<=step]
        use+=good[:8]
        a.add('origin_support',identity|dict(action=action,eligible=len(good),selected=min(8,len(good)),missing=max(0,8-len(good)),reason='complete factual min(10,episode remaining) required'))
    for origin in use:
        a.check()
        x=factual[['Ti','Tb','sin','cos']].to_numpy(np.float32)[origin]
        action=int(factual.action.iloc[origin]); minute=int(factual.minute.iloc[origin]); m=min(10,240-minute)
        idx=np.arange(origin,origin+m); fa=factual.action.to_numpy()[idx]
        fn,fr,_=a.oracle(identity['response'],x,actions=fa,minute=minute)
        true_next=factual[['next_Ti','next_Tb','next_sin','next_cos']].to_numpy(np.float32)[idx]; true_reward=factual.reward.to_numpy()[idx]
        state_error=float(np.max(np.abs(fn-true_next))); reward_error=float(np.max(np.abs(fr-true_reward)))
        np.testing.assert_allclose(fn,true_next,atol=6e-6,rtol=0)
        np.testing.assert_allclose(fr,true_reward,atol=6e-6,rtol=0)
        a.add('oracle_factual_validation',identity|dict(origin_id=origin,horizon=m,state_max_abs_error=state_error,reward_max_abs_error=reward_error,passed=True,
            precision='reconstructed float32 observation; native float64 hidden state unavailable'))
        gn,gr,ga=a.oracle(identity['response'],x,q=q,first=action,horizon=m,minute=minute)
        mn,mr,ma=a.model_roll(wm,q,x,action,m)
        on,orr,_=a.oracle(identity['response'],x,actions=ma,minute=minute)
        parts=dict(F10=a.target_parts(q,true_next,true_reward),G10=a.target_parts(q,gn,gr),O10=a.target_parts(q,on,orr),M10=a.target_parts(q,mn,mr),
            O1=a.target_parts(q,on[:1],orr[:1]),M1=a.target_parts(q,mn[:1],mr[:1]))
        row=identity|dict(origin_id=origin,action=action,band=band(x[0]),Ti=x[0],Tb=x[1],minute=minute,horizon=m,
            behavior_actions=''.join(map(str,fa)),oracle_greedy_actions=''.join(map(str,ga)),WM_greedy_actions=''.join(map(str,ma)),
            feedback_action_mismatch=int((ga[1:]!=ma[1:]).sum()),behavior_greedy_path_mismatch=int((ga[1:]!=fa[1:]).sum()),
            grade='representative common-origin targets at actual pre-update snapshot; subset of actual real origins')
        for name,(reward,boot) in parts.items():
            row.update({name+'_reward':reward,name+'_bootstrap':boot,'Y_'+name:reward+boot})
        for suffix,k in [('',None),('_reward',0),('_bootstrap',1)]:
            val={n:sum(v) if k is None else v[k] for n,v in parts.items()}
            model=val['M10']-val['O10']; feedback=val['O10']-val['G10']; behavior=val['G10']-val['F10']
            one_model=val['M1']-val['O1']; horizon=val['O1']-val['G10']
            row.update({'model'+suffix:model,'feedback'+suffix:feedback,'behavior'+suffix:behavior,'one_model'+suffix:one_model,'horizon'+suffix:horizon,
                'residual10'+suffix:(val['M10']-val['F10'])-(model+feedback+behavior),
                'residual1'+suffix:(val['M1']-val['F10'])-(one_model+horizon+behavior)})
            assert abs(row['residual10'+suffix])<1e-10 and abs(row['residual1'+suffix])<1e-10
        a.add('same_origin_targets',row)


def clone_branches(a, q, trace, factual, probes, identity):
    real=trace['real']; plan=trace['plan']; rb=batch_arrays(trace['real_batch']); pb=batch_arrays(trace['planning_batch'])
    rt=np.asarray(real['target']); pt=np.asarray(plan['target']); step=trace['step']
    specs=[('A_combined',rt,pt,False),('B_real_only',rt,None,False),('C_planning_only',None,pt,False)]
    if identity['real_n']==10:
        one=rb['reward'][:,0]+.99*a.bootstrap(q,rb['next_observation'][:,0])
        specs.append(('D_real1',one,pt,False))
    if identity['planning_horizon']==10:
        one=pb['reward'][:,0]+.99*a.bootstrap(q,pb['next_observation'][:,0])
        specs.append(('E_planning1',rt,one,False))
    oracle_targets=[]
    for i,origin in enumerate(trace['planning']['origin_ids']):
        m=int(pb['horizon'][i]); minute=int(factual.minute.iloc[origin])
        ns,rr,_=a.oracle(identity['response'],pb['observation'][i,0],actions=pb['action'][i,:m],minute=minute)
        oracle_targets.append(sum(a.target_parts(q,ns,rr)))
    specs.append(('F_oracle_same_actions',rt,np.asarray(oracle_targets,np.float32),False))
    if step in (512,1000):
        specs.append(('A_fresh_Adam',rt,pt,True))
    q.online_model.load_state_dict(trace['Q_before']); before=a.qv(q.online_model,probes).numpy()
    trace_sha=core.tensor_sha(trace)
    for name,real_target,plan_target,fresh in specs:
        a.check()
        if a.cost['diagnostic_clone_Adam_steps']>=1000:
            raise RuntimeError('clone Adam cap')
        q.online_model.load_state_dict(deepcopy(trace['Q_before']))
        q.optimizer=torch.optim.Adam(q.online_model.parameters(),lr=.001,foreach=False)
        if not fresh:
            q.optimizer.load_state_dict(deepcopy(trace['optimizer_before']))
        opt_before=deepcopy(q.optimizer.state_dict())
        q.optimizer.zero_grad(set_to_none=True)
        gradients=[]; losses=[]
        for label,d,target in [('real',real,real_target),('plan',plan,plan_target)]:
            if target is None:
                continue
            values=a.qv(q.online_model,d['observation'],grad=True)
            pred=values.gather(1,torch.as_tensor(d['action'])[:,None]).squeeze(1)
            loss=F.smooth_l1_loss(pred,torch.as_tensor(target,dtype=torch.float32),reduction='none').mean()
            old=torch.cat([torch.zeros_like(p).flatten() if p.grad is None else p.grad.flatten().clone() for p in q.online_model.parameters()])
            loss.backward();a.cost['diagnostic_clone_backward_calls']+=1
            full=torch.cat([p.grad.flatten().clone() for p in q.online_model.parameters()])
            gradients.append(full-old);losses.append(float(loss.detach()))
        gradient=torch.cat([p.grad.flatten().clone() for p in q.online_model.parameters()])
        if name=='A_combined':
            np.testing.assert_allclose(gradient.numpy(),trace['total_gradient'],atol=2e-6,rtol=2e-6)
            np.testing.assert_allclose(gradients[0].numpy(),trace['real_gradient'],atol=2e-6,rtol=2e-6)
        layer_norms={n:float(p.grad.norm()) for n,p in q.online_model.named_parameters()}
        norm=float(torch.nn.utils.clip_grad_norm_(q.online_model.parameters(),10.))
        clipped=float(torch.cat([p.grad.flatten() for p in q.online_model.parameters()]).norm())
        q.optimizer.step();a.cost['diagnostic_clone_Adam_steps']+=1
        after=a.qv(q.online_model,probes).numpy()
        delta=torch.cat([(p.detach()-trace['Q_before'][n]).flatten() for n,p in q.online_model.named_parameters()])
        max_error=None; opt_error=None
        if name=='A_combined':
            max_error=max(float((v-trace['Q_after'][k]).abs().max()) for k,v in q.online_model.state_dict().items())
            assert max_error <= 2e-7
            opt_error=max((float((v-trace['optimizer_after']['state'][k][n]).abs().max()) for k,d in q.optimizer.state_dict()['state'].items() for n,v in d.items() if torch.is_tensor(v)), default=0.)
            assert opt_error<=2e-6
        cosine=float(F.cosine_similarity(gradients[0],gradients[1],dim=0)) if len(gradients)==2 and all(float(g.norm())>0 for g in gradients) else None
        os=q.optimizer.state_dict()['state']
        old_steps=[float(d['step']) for d in opt_before['state'].values()]
        a.add('clone_interventions',identity|dict(branch=name,grade='actual' if not fresh else 'representative fresh optimizer at actual snapshot',
            beta=1,loss_sum=sum(losses),real_loss=losses[0] if real_target is not None else None,
            plan_loss=losses[-1] if plan_target is not None else None,gradient_cosine=cosine,
            gradient_norm=norm,clipped_norm=clipped,clip_scale=min(1.,10./(norm+1e-6)),theta_delta_norm=float(delta.norm()),
            layer_gradient_norms=json.dumps(layer_norms),Adam_step_before=max(old_steps,default=0),Adam_step_after=max(float(d['step']) for d in os.values()),
            Adam_m_norm=float(torch.cat([d['exp_avg'].flatten() for d in os.values()]).norm()),Adam_v_norm=float(torch.cat([d['exp_avg_sq'].flatten() for d in os.values()]).norm()),
            actual_A_parameter_max_error=max_error,actual_A_optimizer_max_error=opt_error,
            probe_gap_delta_mean=float(np.mean((after[:,1]-after[:,0])-(before[:,1]-before[:,0]))),
            greedy_flips=int(((after[:,1]>after[:,0])!=(before[:,1]>before[:,0])).sum()),
            oracle_scope='entire actual planning batch, original actions fixed open loop' if name=='F_oracle_same_actions' else 'NA'))
        for i,x in enumerate(probes):
            a.add('probe_gap_changes',identity|dict(branch=name,probe=i,band=band(x[0]),Q_OFF_before=before[i,0],Q_ON_before=before[i,1],
                Q_OFF_after=after[i,0],Q_ON_after=after[i,1],gap_before=before[i,1]-before[i,0],gap_after=after[i,1]-after[i,0],
                gap_delta=(after[i,1]-after[i,0])-(before[i,1]-before[i,0]),
                OFF_delta=after[i,0]-before[i,0],ON_delta=after[i,1]-before[i,1]))
    assert trace_sha==core.tensor_sha(trace)
    a.add('clone_noninterference',identity|dict(original_trace_unchanged=True,clones_reset_from_identical_pre_state=True,source_optimizer_unchanged=True))


def physics(a, probes):
    for response, states in probes.items():
        for i,x in enumerate(states[:8]):
            off,ro,_=a.oracle(response,x,actions=np.zeros(100,int))
            actions=np.zeros(100,int);actions[0]=1
            on,rn,_=a.oracle(response,x,actions=actions)
            for h in (1,3,10,30,100):
                a.add('physical_pulse',dict(response=response,probe=i,band=band(x[0]),horizon=h,actual_horizon=h,
                    continuation='fixed OFF after first minute; diagnostic episode starts at minute0',delta_Ti=float(on[h-1,0]-off[h-1,0]),delta_Tb=float(on[h-1,1]-off[h-1,1]),
                    discounted_reward_delta=float(np.dot(.99**np.arange(h),rn[:h]-ro[:h])),
                    first_nonzero_reward_difference=int(np.flatnonzero(abs(rn-ro)>1e-9)[0]+1) if (abs(rn-ro)>1e-9).any() else None,
                    OFF_Ti=off[h-1,0],ON_Ti=on[h-1,0],OFF_reward=ro[h-1],ON_reward=rn[h-1]))


def run_audit(out, run=DEFAULT_RUN, cap=1200):
    core.configure(); torch.set_num_threads(2)
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    a=Audit(out,cap);run=Path(run).resolve();cfg=a.read(base.CONFIG,'authoritative thermal config')
    git=lambda *args:subprocess.check_output(['git','-C',str(core.ROOT),*args],text=True)
    save_json(out/'manifest.json',dict(started_KST=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),run=str(run),prior_run=str(core.ROOT/'runs/thermal_sweep/20261017_092316'),
        HEAD=git('rev-parse','HEAD').strip(),branch=git('branch','--show-current').strip(),status=git('status','--short'),expected_HEAD='7866dcb',
        steps=TIMES,worker_cap_seconds=cap,oracle_cap=200000,clone_Adam_cap=1000,threads=2,diagnosis_only=True))
    status=a.read(run/'run_status.json','actual cell folders and cache lineage')
    for n in ('report.md','manifest_frozen.json','config.json','actual_batch_diagnostics.csv','batch_action_diagnostics.csv','early_policy_observations.csv','early_recorded_batch_summary.csv','actual_horizon_histograms.csv','factual_WM_rollout_diagnostics.csv','new_evaluation_initial_conditions.csv','query_compute_ledger.json','artifact_manifest.json'):
        a.record(run/n,'existing planning evidence')
    prior=core.ROOT/'runs/thermal_sweep/20261017_092316'
    for n in ('report.md','manifest_frozen.json','config.json','batch_diagnostics_all.csv','selection_frozen.json'):
        a.record(prior/n,'connected previous run evidence')
    for p in (core.ROOT/'experiments').glob('*thermal*.py'):
        a.record(p,'actual imported implementation')
    for relative,h in a.read(run/'artifact_manifest.json','existing scientific lineage')['scientific_source_sha256'].items():
        p=a.record(core.ROOT/relative,'authoritative actual scientific source')
        assert file_sha(p)==h
    evaluations=a.csv(run/'all_evaluations.csv','saved evaluation policy, no new episode')
    ev=evaluations[(evaluations.evaluation=='new_evaluation') & evaluations.step.isin([0,500,*TIMES[1:]])].copy()
    ev['all_OFF']=ev.ON_minutes==0;ev['all_ON']=ev.ON_minutes==ev.length
    timeline=ev.groupby(['response','arm','seed','step']).agg(episodes=('ON_minutes','size'),all_OFF=('all_OFF','sum'),all_ON=('all_ON','sum'),mean_ON=('ON_minutes','mean'),reward=('reward_per_minute','mean')).reset_index()
    timeline.to_csv(out/'policy_timeline.csv',index=False)
    probes=make_probes(a,run,status)
    rng_before=core.tensor_sha(dict(numpy=np.random.get_state(),torch=torch.get_rng_state()))
    selected=[s for s in status if s['arm'] in ARMS]
    save_json(out/'analysis_order.json',dict(order=[(s['response'],s['arm'],s['seed']) for s in selected],times=TIMES,
        historical_update_RNG='unavailable; actual recorded sampled IDs/batches reused without resampling',representative_rng='none; deterministic sorted ID rules'))
    completed=0;worker_status='complete';failure=None
    try:
        for s in selected:
            a.check();folder=Path(s['folder']);source=Path(s['source_root'])
            factual=a.csv(folder/'interactions.csv.gz','actual factual trajectory and collection branch')
            updates=a.csv(folder/'Q_updates.csv.gz','actual update order and loss')
            wm_updates=a.csv(folder/'WM_updates.csv.gz','factual WM fit ordering')
            tf=a.read(source/'transform.json','this arm source native transform')
            src=dict(np.load(a.record(source/'source.npz','source-train fixed native delta units')))
            split=np.load(a.record(source/'source_split.npz','source episode train partition'))['train']
            std=np.maximum((src['next_observation'][split,:2]-src['observation'][split,:2]).std(0),1e-8)
            np.testing.assert_allclose(std,tf['delta_scale'],atol=0,rtol=1e-6)
            for name in ('WM_pretrained.pt','Q_initial.pt','pretrain_status.json','initialization.json'):
                a.record((source if name!='initialization.json' else folder)/name,'initial weights and optimizer lineage')
            for t in (0,500,*TIMES[1:]):
                cp=a.load(folder/f'checkpoint_{t}.pt','post-update/sync evaluation checkpoint; never treated as512 pre-state')
                q=core.make_learner(s['seed'],cfg);q.online_model.load_state_dict(cp['online'])
                vals=a.qv(q.online_model,probes[s['response']]).numpy()
                for i,(x,v) in enumerate(zip(probes[s['response']],vals)):
                    a.add('checkpoint_probe_gaps',dict(seed=s['seed'],response=s['response'],arm=s['arm'],step=t,probe=i,band=band(x[0]),Q_OFF=v[0],Q_ON=v[1],gap=v[1]-v[0],
                        outside_source_range=bool(((x[:2]<np.asarray(tf['source_temperature_range'])[0])|(x[:2]>np.asarray(tf['source_temperature_range'])[1])).any())))
            traces=joblib.load(a.record(folder/'actual_batch_QA.joblib','historical actual pre/post Q/target/WM/Adam/batches'))
            for requested in TIMES:
                candidates=[tr for tr in traces if tr['step']>=requested]
                if not candidates:
                    a.add('snapshot_lineage',dict(seed=s['seed'],response=s['response'],arm=s['arm'],requested=requested,grade='unavailable',reason='no later saved actual trace'))
                    continue
                trace=min(candidates,key=lambda x:x['step']);t=trace['step']
                identity=dict(seed=s['seed'],response=s['response'],arm=s['arm'],step=t,real_n=s['real_n'],planning_horizon=s['planning_horizon'])
                a.add('snapshot_lineage',identity|dict(requested=requested,grade='actual',factual_index=t-1,Q_update_count=int(updates.loc[updates.step==t,'optimizer_step'].iloc[0]),
                    target_last_sync_before=t-500 if t%500==0 else t//500*500,target_sync_at_same_step_after=t%500==0,
                    WM_fit_at_same_step_before=bool((wm_updates.step==t).any()),saved='preQ/preAdam/WMafterfactualfit; Qafter/Adamafter; target before same-step sync',
                    replay_RNG_at_snapshot='unavailable; fixed sampled IDs and full factual prefix sufficient for update replay'))
                q=core.make_learner(s['seed'],cfg);q.online_model.load_state_dict(trace['Q_before']);q.target_model.load_state_dict(trace['target_weights'])
                wm=core.make_world(s['seed'],tf['delta_scale']);wm.load_state_dict(trace['planning']['WM_weights'])
                np.testing.assert_allclose(wm.delta_scale.numpy(),tf['delta_scale'],atol=0,rtol=0)
                wm_sha=core.tensor_sha(wm.state_dict())
                low=max(0,t-20000);last_boundary=(t//240)*240-1;high=max(t-s['real_n'],last_boundary)
                pids=np.asarray(trace['planning']['origin_ids'])
                a.add('replay_support',identity|dict(TD1_origins=t-low,real_n_origins=high-low+1,pending_suffix_dropped=t-high-1,
                    actual_planning_rows=64,actual_planning_outside_real_pool=int((pids>high).sum()),source_range=json.dumps(tf['source_temperature_range'])))
                verify_snapshot(a,q,wm,trace,factual,identity,np.asarray(tf['source_temperature_range']))
                # Factual oracle checks occur before any interpretation/clone oracle replacement.
                decompose(a,q,wm,factual,trace,identity)
                clone_branches(a,q,trace,factual,probes[s['response']],identity)
                assert core.tensor_sha(wm.state_dict())==wm_sha
                completed+=1
            a.flush()
            print(f"AUDIT {s['response']} {s['arm']} seed={s['seed']} snapshots={completed} oracle={a.cost['diagnostic_oracle_step_queries']} clones={a.cost['diagnostic_clone_Adam_steps']}",flush=True)
        physics(a,probes)
    except TimeoutError as exc:
        worker_status='partial';failure=str(exc)
    except Exception as exc:
        worker_status='failed';failure=repr(exc)
        raise
    finally:
        a.flush()
        changed=[]
        for p,r in a.inventory.items():
            if r['sha256'] is not None and file_sha(p)!=r['sha256']:
                changed.append(p)
        rng_after=core.tensor_sha(dict(numpy=np.random.get_state(),torch=torch.get_rng_state()))
        ledger=dict(a.cost)|dict(status=worker_status,failure=failure,completed_actual_snapshots=completed,planned_actual_snapshots=144,
            worker_seconds=time.perf_counter()-a.tick,worker_cap_seconds=cap,production_policy_gradients=0,production_WM_gradients=0,
            source_collection=0,WM_pretraining=0,new_policy_training_trajectories=0,new_seed_training=0,source_queries=0,training_planning_queries=0,
            changed_input_paths=changed,original_global_RNG_unchanged=rng_before==rng_after,
            historical_RNG_and_replay='never loaded or advanced; logged fixed batches and IDs read only',package_installations=0,push=0,
            finished_KST=datetime.now(ZoneInfo('Asia/Seoul')).isoformat())
        save_json(out/'query_compute_ledger.json',ledger)
        assert not changed and rng_before==rng_after
        assert a.cost['diagnostic_clone_Adam_steps']<=1000 and a.cost['diagnostic_oracle_step_queries']<=200000
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path);p.add_argument('--run',type=Path,default=DEFAULT_RUN);p.add_argument('--worker-cap',type=int,default=1200)
    args=p.parse_args();run_audit(args.out,args.run,args.worker_cap)
