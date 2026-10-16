"""Actual thermal-run validator, distinct from deterministic pytest fixtures."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys
import time
import types
import joblib
import numpy as np
import pandas as pd
import torch
from .thermal_response import *
from .thermal_response_run import source_folder,context,fingerprint

def qa_check(sample,cfg):
    learner=make_learner(0,cfg);learner.online_model.load_state_dict(sample['Q_before']);learner.target_model.load_state_dict(sample['target_weights']);learner.optimizer.load_state_dict(sample['optimizer_before'])
    grads=[];forwards=0
    for label,b in [('real',sample['real_batch']),('plan',sample['planning_batch'])]:
        if b is None:continue
        model=learner.online_model;model.zero_grad(set_to_none=True);loss,actual=loss_details(learner,b);loss.backward();forwards+=len(b.action)
        d=sample[label]
        for k in ['target','next_value','prediction']:np.testing.assert_allclose(actual[k],d[k],atol=1e-5,rtol=1e-6)
        for i,h in enumerate(d['horizon']):
            rewards=np.atleast_1d(d['reward'][i])[:h];term=bool(np.atleast_1d(d['terminated'][i])[h-1]);expected=np.dot(cfg['gamma']**np.arange(h),rewards)+(0 if term else cfg['gamma']**h*d['next_value'][i])
            np.testing.assert_allclose(expected,d['target'][i],atol=2e-5,rtol=2e-6)
        grads.append(torch.cat([p.grad.flatten().clone() for p in model.parameters()]))
    np.testing.assert_allclose(grads[0],sample['real_gradient'],atol=2e-6,rtol=2e-4)
    total=sum(grads);np.testing.assert_allclose(total,sample['total_gradient'],atol=2e-6,rtol=2e-4)
    # Independent Adam equations at the same pre-update parameters: no optimizer step.
    norm=total.norm();clipped=total*min(1.,10./(float(norm)+1e-6));offset=0;before=sample['optimizer_before'];after=sample['optimizer_after'];group=before['param_groups'][0]
    beta1,beta2=group['betas'];parameters=list(learner.online_model.named_parameters())
    for idx,(name,p) in zip(group['params'],parameters):
        g=clipped[offset:offset+p.numel()].reshape(p.shape);offset+=p.numel();old=before['state'].get(idx,{})
        step=int(old.get('step',0))+1;m=old.get('exp_avg',torch.zeros_like(p))*beta1+g*(1-beta1);v=old.get('exp_avg_sq',torch.zeros_like(p))*beta2+g.square()*(1-beta2)
        actual=after['state'][idx];assert int(actual['step'])==step
        torch.testing.assert_close(actual['exp_avg'],m,atol=2e-6,rtol=2e-5);torch.testing.assert_close(actual['exp_avg_sq'],v,atol=1e-7,rtol=2e-5)
        expected=p.detach()-group['lr']/(1-beta1**step)*m/(v.sqrt()/np.sqrt(1-beta2**step)+group['eps'])
        torch.testing.assert_close(sample['Q_after'][name],expected,atol=3e-6,rtol=2e-5)
    assert offset==len(clipped)
    return dict(autograd_evaluations=len(grads),Q_input_rows=forwards,optimizer_steps=0)


def check_condition(out,status,cfg,profile=False):
    seed,response,arm=status['seed'],status['response'],status['arm'];steps=status['step'];f=source_folder(out,seed,response)/arm
    c=joblib.load(f/'resume.joblib');rows=pd.read_csv(f/'interactions.csv.gz');updates=pd.read_csv(f/'Q_updates.csv.gz')
    assert status['status']=='complete' and len(rows)==steps and c['step']==steps
    expected=(steps-512)//4+1
    assert status['counts']['Q_Adam']==expected and len(updates)==expected
    assert updates.step.tolist()==list(range(512,steps+1,4)) and updates.optimizer_step.tolist()==list(range(1,expected+1))
    assert int(next(iter(c['learner'].optimizer.state.values()))['step'])==expected
    assert status['target_sync_steps']==list(range(500,steps+1,500))
    assert not rows.terminated.any() and rows.truncated.eq(rows.minute.eq(239)).all()
    assert rows.minute.between(0,239).all() and rows.step.tolist()==list(range(1,steps+1))
    epsilon=1-(1-cfg['epsilon_final'])*np.minimum(1.,(rows.step.to_numpy()-1)/((cfg['proposed_steps'] if profile else steps)*.2))
    np.testing.assert_allclose(rows.epsilon,epsilon,atol=1e-14,rtol=0)
    assert rows.loc[~rows.random_branch,'action'].eq(rows.loc[~rows.random_branch,'greedy_action']).all()
    assert c['env'].unwrapped.h==1.2 and c['env'].unwrapped.cb==RESPONSES[response]
    obs=rows[['Ti','Tb','sin','cos']].to_numpy(np.float32);nxt=rows[['next_Ti','next_Tb','next_sin','next_cos']].to_numpy(np.float32)
    continuing=~rows.truncated.to_numpy()[:-1]
    np.testing.assert_array_equal(obs[1:][continuing],nxt[:-1][continuing])
    assert rows.episode.eq((rows.step-1)//240).all()
    np.testing.assert_allclose(nxt[:,2],obs[:,2]*np.cos(OMEGA)+obs[:,3]*np.sin(OMEGA),atol=1e-7)
    np.testing.assert_allclose(nxt[:,3],obs[:,3]*np.cos(OMEGA)-obs[:,2]*np.sin(OMEGA),atol=1e-7)
    a,b,ad,bd=matrices(RESPONSES[response],1.2)
    # Observation roundoff is <1e-5 C; reward is from the native float64 state.
    expected_next=obs[:,:2]@ad.T+np.stack([rows.action,15+2*obs[:,2]],1)@bd.T
    np.testing.assert_allclose(nxt[:,:2],expected_next,atol=4e-6,rtol=1e-7)
    expected_reward=-np.maximum(np.maximum(21.5-nxt[:,0],nxt[:,0]-22.5),0)
    np.testing.assert_allclose(rows.reward,expected_reward,atol=2e-6,rtol=1e-6)
    adaptive=arm[0] in 'CD';has_wm=arm[0] in 'CDE'
    wm_count=(steps-128)//4+1 if adaptive else 0
    assert status['counts']['WM_gradients']==wm_count
    if adaptive:
        wm_updates=pd.read_csv(f/'WM_updates.csv.gz')
        assert wm_updates.step.tolist()==list(range(128,steps+1,4)) and wm_updates.optimizer_step.tolist()==list(range(1,wm_count+1))
        assert int(next(iter(c['wm_opt'].state.values()))['step'])==wm_count
        assert status['WM_start_sha']!=status['WM_final_sha']
    if arm[0]=='E':
        assert status['WM_start_sha']==status['WM_final_sha']
        assert status['WM_optimizer_start_sha']==status['WM_optimizer_final_sha'] and not c['wm_opt'].state
    wm_tensor_delta=None
    if has_wm:
        selected=torch.load(source_folder(out,seed,response)/'WM_pretrained.pt',weights_only=True)['weights']
        wm_tensor_delta=float(sum((parameter.detach()-selected[name]).double().square().sum() for name,parameter in c['wm'].named_parameters()).sqrt())
        assert c['wm']._training_steps==selected['_extra_state']['training_steps']+wm_count
        assert wm_tensor_delta>0 if adaptive else wm_tensor_delta==0
        torch.testing.assert_close(c['wm'].delta_scale,selected['delta_scale'],atol=0,rtol=0)
    assert status['counts']['planning_backward']==(expected if has_wm else 0)
    assert status['counts']['imagined_transitions']==(expected*64 if has_wm else 0)
    assert status['counts']['nonfinite']==0
    autograd=0;model_rows=0
    for trace in joblib.load(f/'actual_batch_QA.joblib'):
        for batch,ids in [(trace['real_batch'],trace['real_ids'])]:
            seq=isinstance(batch,SequenceBatch)
            np.testing.assert_array_equal(batch.observation[:,0] if seq else batch.observation,obs[ids])
            np.testing.assert_array_equal(batch.action[:,0] if seq else batch.action,rows.action.to_numpy()[ids])
            if seq:
                for i,(idx,horizon) in enumerate(zip(ids,batch.horizon.numpy())):
                    truth=rows.iloc[idx:idx+horizon]
                    assert truth.episode.nunique()==1
                    np.testing.assert_allclose(batch.reward[i,:horizon],truth.reward,atol=1e-6)
                    np.testing.assert_array_equal(batch.next_observation[i,:horizon],nxt[idx:idx+horizon])
        autograd+=qa_check(trace,cfg)['autograd_evaluations']
        if trace['planning'] is not None:
            p=trace['planning'];wm=make_world(seed,read(source_folder(out,seed,response)/'transform.json')['delta_scale']);wm.load_state_dict(p['WM_weights'])
            np.testing.assert_array_equal(p['origins'],obs[p['origin_ids']]);np.testing.assert_array_equal(p['actions'],rows.action.to_numpy()[p['origin_ids']])
            with torch.no_grad():raw=wm.predict(p['origins'],p['actions']).next_observation.numpy()
            np.testing.assert_array_equal(raw,p['raw_next']);np.testing.assert_array_equal(raw,trace['planning_batch'].next_observation)
            assert p['WM_SHA_before']==p['WM_SHA_after'] and not trace['planning_batch'].terminated.any()
            model_rows+=len(raw)
    reload_ok=False
    if not profile:
        evaluation=pd.read_csv(f/'evaluation.csv');assert len(evaluation)==60 and evaluation.groupby('step').size().eq(10).all()
        assert set(evaluation.step)=={round(steps*x) for x in cfg['evaluation_fractions']}
        assert all(r['unchanged'] for r in status['evaluation_QA'])
        loaded=torch.load(f/'checkpoint_final.pt',weights_only=True);q=make_learner(seed,cfg);q.online_model.load_state_dict(loaded['online'])
        assert tensor_sha(loaded['online'])==tensor_sha(c['learner'].online_model.state_dict())
        before=fingerprint(c);repeated,_=evaluate(q.online_model,response,cfg['evaluation_seeds'],role='validator');assert before==fingerprint(c)
        final=evaluation[evaluation.step.eq(steps)].sort_values('eval_seed')
        re=pd.DataFrame(repeated).sort_values('eval_seed')
        assert final.actions_sha256.tolist()==re.actions_sha256.tolist()
        for key in ['return_sum','reward_per_minute','band_fraction','Ti_MAE','ON_minutes','max_consecutive_ON']:
            np.testing.assert_allclose(final[key],re[key],atol=1e-10,rtol=1e-12)
        reload_ok=True
    return dict(seed=seed,response=response,arm=arm,status='pass',manual_gradient_checks=autograd,WM_forward_rows=model_rows,actual_Q_Adam=expected,actual_WM_gradients=wm_count,WM_parameter_delta_L2=wm_tensor_delta,checkpoint_reload=reload_ok)


def smoke(out):
    configure();out=Path(out);tick=time.perf_counter();cfg=read(out/'config.json');decision=read(out/'profile_timing_budget_decision.json')
    results=[check_condition(out/'profile',s,cfg,profile=True) for s in decision['profile_statuses']]
    result=dict(status='pass',actual_profile_runs=results,environment_queries=dict(QUERY_COUNTS),optimizer_steps=0,wall_seconds=time.perf_counter()-tick)
    write(out/'smoke_validation.json',result);print(result,flush=True);return result


def validate(out):
    configure();out=Path(out);tick=time.perf_counter();m=read(out/'manifest_frozen.json');cfg=m['config']
    assert sha(out/'manifest_frozen.json')==read(out/'manifest_sha256.json')['sha256']
    for rel,h in m['source_sha256'].items():assert sha(ROOT/rel)==h
    assert sha(out/'response_physics.csv')==m['physics_sha256']
    checked=[];Q0={};WM0={};source_counts=[]
    for seed in cfg['seeds']:
        for response in RESPONSES:
            sf=source_folder(out,seed,response);meta=read(sf/'source_status.json');data=dict(np.load(sf/'source.npz'));split=np.load(sf/'source_split.npz');probe=dict(np.load(sf/'target_probe.npz'));tf=read(sf/'transform.json')
            for filename,key in [('source.npz','source_sha256'),('source_split.npz','split_sha256'),('target_probe.npz','probe_sha256'),('transform.json','transform_sha256')]:assert sha(sf/filename)==meta[key]
            assert len(data['action'])==20000 and len(probe['action'])==1000
            train=split['train'];val=split['validation'];assert np.array_equal(val,data['episode']%5==4) and np.array_equal(~val,train)
            assert not set(data['episode'][train])&set(data['episode'][val])
            assert set(data['policy'][train])==set(data['policy'][val])=={'random','threshold'}
            delta=data['next_observation'][train,:2]-data['observation'][train,:2]
            np.testing.assert_array_equal(np.maximum(delta.std(0),1e-8),np.array(tf['delta_scale'],np.float32))
            pt=read(sf/'pretrain_status.json');curve=pd.read_csv(sf/'pretrain_curve.csv');best=curve.loc[curve.source_validation_scaled_MSE.idxmin()]
            assert pt['actual_gradients']==3000 and pt['selected_step']==int(best.step) and pt['Q_optimizer_steps']==pt['Q_replay_insertions']==0
            assert curve.step.tolist()==list(range(250,3001,250))
            chosen=torch.load(sf/'WM_pretrained.pt',weights_only=True);initial_weights=torch.load(sf/'WM_initial.pt',weights_only=True)
            assert all(int(v['step'])==pt['selected_step'] for v in chosen['optimizer']['state'].values())
            assert chosen['weights']['_extra_state']['training_steps']==pt['selected_step']
            weight_delta=float(sum((value-initial_weights[name]).double().square().sum() for name,value in chosen['weights'].items() if isinstance(value,torch.Tensor) and name!='delta_scale').sqrt())
            assert weight_delta>0
            q0=torch.load(sf/'Q_initial.pt',weights_only=True);assert not q0['optimizer']['state']
            assert tensor_sha(q0['online'])==tensor_sha(make_learner(seed,cfg).online_model.state_dict())
            support=np.concatenate([data['observation'][train,:2],data['next_observation'][train,:2]])
            np.testing.assert_array_equal(np.array(tf['source_temperature_range'],np.float32),[support.min(0),support.max(0)])
            source_counts.append(dict(seed=seed,response=response,source_queries=len(data['action']),probe_queries=len(probe['action']),source_SHA_preserved=True,WM_selected_parameter_delta_L2=weight_delta))
            Q0[seed,response]=pt['Q_initial_sha'];WM0[seed,response]=pt['selected_weights_sha']
        assert Q0[seed,'short']==Q0[seed,'long']
    assert sha(out/'design_manifest.json')==m['design_manifest_sha256']==read(out/'design_manifest_sha256.json')['sha256']
    assert read(out/'design_manifest.json')['source_sha256']==m['source_sha256']
    statuses=read(out/'run_status.json')
    assert len(statuses)==27
    for status in statuses:
        if status['status']!='complete':continue
        seed,response,arm=status['seed'],status['response'],status['arm'];f=source_folder(out,seed,response)/arm;initial=read(f/'initialization.json')
        assert initial['Q_sha']==initial['target_sha']==Q0[seed,response] and initial['Q_optimizer_empty'] and initial['replay_empty']
        if arm[0] in 'CDE':assert initial['WM_sha']==WM0[seed,response] and initial['WM_optimizer_empty']
        checked.append(check_condition(out,status,cfg))
    for seed in cfg['seeds']:
        sf=source_folder(out,seed,'long');d=read(sf/ARMS[3]/'initialization.json');e=read(sf/EXTRA/'initialization.json')
        assert d==e,'E must start at same Q0/WM0/RNG/empty optimizer/replay as D'
        di=pd.read_csv(sf/ARMS[3]/'interactions.csv.gz',nrows=512);ei=pd.read_csv(sf/EXTRA/'interactions.csv.gz',nrows=512)
        for key in ['Ti','Tb','sin','cos','action','reward','next_Ti','next_Tb']:np.testing.assert_array_equal(di[key],ei[key])
    queries=read(out/'worker_query_counts.json')
    assert queries['target']==sum(s['new_interactions'] for s in statuses if s['status']=='complete')
    assert queries['evaluation']==sum(s['environment_queries'].get('evaluation',0) for s in statuses if s['status']=='complete')
    assert queries['source']==5*cfg['source_steps'] and queries['probe']==5*cfg['probe_steps']
    assert queries['context_baseline']==2*3*10*240
    preserved=read(out/'protected_sha256.json');changed=[p for p,h in preserved.items() if sha(p)!=h];assert not changed,changed
    result=dict(status='pass',conditions=checked,sources=source_counts,protected_files=len(preserved),changed_protected_files=changed,environment_queries=dict(QUERY_COUNTS),optimizer_steps=0,manual_Adam=True,planning_env_queries=0,imagined_chains=0,wall_seconds=time.perf_counter()-tick)
    write(out/'validation.json',result);print({k:v for k,v in result.items() if k not in ['conditions','sources']},flush=True)


def tests(out):
    import pytest
    from unittest.mock import patch
    from gymnasium.envs.classic_control.mountain_car import MountainCarEnv
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    # The reused runtime has an unrelated installed `tests` package.
    local=types.ModuleType('tests');local.__path__=[str(ROOT/'tests')];sys.modules['tests']=local
    count=0;original=MountainCarEnv.step
    def counted(self,action):
        nonlocal count
        count+=1;return original(self,action)
    files=['test_thermal_response.py','test_mountaincar_adaptive.py','test_double_dqn.py','test_n_step_replay_learning.py','test_sequence_replay.py','test_mlp_world_model.py']
    tick=time.perf_counter()
    with patch.object(MountainCarEnv,'step',counted):
        code=pytest.main(['-q',*[str(ROOT/'tests'/f) for f in files],'--junitxml='+str(out/'pytest.xml')])
    result=dict(status='pass' if code==0 else 'fail',pytest_exitcode=code,environment_queries=dict(QUERY_COUNTS),MountainCar_fixture_queries=count,prior_manual_API_smoke_thermal_queries=2,wall_seconds=time.perf_counter()-tick)
    write(out/'fixture_validation.json',result)
    if code:raise SystemExit(code)


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--smoke-only',action='store_true');p.add_argument('--tests-only',action='store_true');a=p.parse_args()
    if a.tests_only:tests(a.run)
    elif a.smoke_only:smoke(a.run)
    else:validate(a.run)

if __name__=='__main__':main()
