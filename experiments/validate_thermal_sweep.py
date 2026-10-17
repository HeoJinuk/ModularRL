"""Validate saved actual batches/checkpoints, not performance thresholds."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys
import time
import tempfile
import types
import joblib
import numpy as np
import pandas as pd
import torch
from .thermal_response import *
from .thermal_sweep import OLD,NS,COARSE,DENSE,CONFIG,file_sha,source_copy,select_n,batch_diagnostics
from . import thermal_response_run as base
from .validate_thermal_response import qa_check


def selection_check(data,selected):
    """Decisions are exact; scores tolerate only CSV floating-point round trips."""
    computed=select_n(data)
    assert len(computed)==len(selected)
    for actual,expected in zip(computed,selected):
        for key in ['response','kind','n_best','n_plus']:assert actual[key]==expected[key]
        for key in ['best_validation_AUC','plus_validation_AUC']:
            np.testing.assert_allclose(actual[key],expected[key],atol=1e-14,rtol=1e-13)


def lineage(trace,rows):
    obs=rows[['Ti','Tb','sin','cos']].to_numpy(np.float32);nxt=rows[['next_Ti','next_Tb','next_sin','next_cos']].to_numpy(np.float32)
    b=trace['real_batch'];ids=trace['real_ids'];seq=isinstance(b,SequenceBatch)
    np.testing.assert_array_equal(b.observation[:,0] if seq else b.observation,obs[ids])
    np.testing.assert_array_equal(b.action[:,0] if seq else b.action,rows.action.to_numpy()[ids])
    hs=b.horizon.numpy() if seq else np.ones(len(ids),int)
    for j,(origin,h) in enumerate(zip(ids,hs)):
        truth=rows.iloc[origin:origin+h];assert truth.episode.nunique()==1
        np.testing.assert_allclose(np.atleast_1d(b.reward[j].numpy())[:h],truth.reward,atol=1e-6)
        np.testing.assert_array_equal(trace['real']['next_observation'][j],nxt[origin+h-1])
        assert origin+h<=trace['step']
        assert origin>=max(0,trace['step']-20000)
    return obs,nxt


def validate_cell(s,out,cfg):
    folder=Path(s['folder']);cached=s['origin']=='cached';seed=s['seed'];response=s['response'];kind=s['kind'];n=s['n']
    initial=read(folder/'initialization.json');rows=pd.read_csv(folder/'interactions.csv.gz');updates=pd.read_csv(folder/'Q_updates.csv.gz');final=torch.load(folder/'checkpoint_final.pt',weights_only=True)
    assert s['status']=='complete' and s['step']==60000 and len(rows)==60000
    assert rows.step.tolist()==list(range(1,60001)) and not rows.terminated.any()
    assert rows.truncated.eq(rows.minute.eq(239)).all() and rows.episode.eq((rows.step-1)//240).all()
    eps=1-.95*np.minimum(1.,(rows.step.to_numpy()-1)/12000)
    np.testing.assert_allclose(rows.epsilon,eps,atol=1e-14,rtol=0)
    assert rows.loc[~rows.random_branch,'action'].eq(rows.loc[~rows.random_branch,'greedy_action']).all()
    assert initial['Q_optimizer_empty'] and initial['replay_empty'] and initial['Q_sha']==initial['target_sha']
    env=environment(response,role='validator_reset_only');expected_initial,_=env.reset(seed=seed+20000);env.close()
    np.testing.assert_array_equal(initial['initial_obs'],expected_initial)
    for key,offset in [('behavior',101),('real',202),('wm',303),('plan',404)]:assert initial['rng'][key]==np.random.default_rng(seed+offset).bit_generator.state
    expected=(60000-512)//4+1;assert s['counts']['Q_Adam']==expected==len(updates)
    assert updates.step.tolist()==list(range(512,60001,4));assert updates.optimizer_step.tolist()==list(range(1,expected+1))
    assert s['target_sync_steps']==list(range(500,60001,500))
    assert all(int(v['step'])==expected for v in final['optimizer']['state'].values())
    assert tensor_sha(final['online'])==tensor_sha(final['target'])
    for step in (COARSE if s['phase']=='grid' else DENSE):
        cp=torch.load(folder/f'checkpoint_{step}.pt',weights_only=True);assert cp['step']==step and tensor_sha(cp['online'])==tensor_sha(cp['target'])
    has_wm=kind in ['Dyna','C','D','E','F'];adaptive=has_wm and kind!='E';extra=has_wm or kind=='G'
    assert s['counts']['planning_backward']==(expected if extra else 0)
    assert s['counts']['imagined_transitions']==(expected*64 if has_wm else 0)
    wm_count=(60000-128)//4+1 if adaptive else 0
    assert s['counts']['WM_gradients']==wm_count and s['counts']['nonfinite']==0
    obs=rows[['Ti','Tb','sin','cos']].to_numpy(np.float32);nxt=rows[['next_Ti','next_Tb','next_sin','next_cos']].to_numpy(np.float32)
    mask=~rows.truncated.to_numpy()[:-1];np.testing.assert_array_equal(obs[1:][mask],nxt[:-1][mask])
    _,_,ad,bd=matrices(RESPONSES[response],1.2)
    expected_next=obs[:,:2]@ad.T+np.stack([rows.action,15+2*obs[:,2]],1)@bd.T
    np.testing.assert_allclose(nxt[:,:2],expected_next,atol=4e-6,rtol=1e-7)
    reward=-np.maximum(np.maximum(21.5-nxt[:,0],nxt[:,0]-22.5),0)
    np.testing.assert_allclose(rows.reward,reward,atol=2e-6,rtol=1e-6)
    np.testing.assert_allclose(nxt[:,2],obs[:,2]*np.cos(OMEGA)+obs[:,3]*np.sin(OMEGA),atol=1e-7)
    np.testing.assert_allclose(nxt[:,3],obs[:,3]*np.cos(OMEGA)-obs[:,2]*np.sin(OMEGA),atol=1e-7)
    source=base.source_folder(OLD if cached else out/('grid' if s['phase']=='grid' else 'confirmation'),seed,response)
    q0=torch.load(source/'Q_initial.pt',weights_only=True);assert tensor_sha(q0['online'])==initial['Q_sha']
    wm_L2=None;random_pretrained_L2=None
    if has_wm:
        initial_cp=torch.load(folder/'checkpoint_0.pt',weights_only=True);w0=initial_cp['wm'];assert not initial_cp['wm_optimizer']['state'] and initial['WM_optimizer_empty']
        if kind!='F':assert tensor_sha(w0)==tensor_sha(torch.load(source/'WM_pretrained.pt',weights_only=True)['weights'])
        model=make_world(seed,read(source/'transform.json')['delta_scale']);model.load_state_dict(final['wm'])
        wm_L2=float(sum((p.detach()-w0[k]).double().square().sum() for k,p in model.named_parameters()).sqrt())
        assert (wm_L2>0) if adaptive else wm_L2==0
        assert final['wm']['_extra_state']['training_steps']==w0['_extra_state']['training_steps']+wm_count
        assert all(int(v['step'])==wm_count for v in final['wm_optimizer']['state'].values())
        if kind=='E':assert tensor_sha(w0)==tensor_sha(final['wm']) and tensor_sha(initial_cp['wm_optimizer'])==tensor_sha(final['wm_optimizer']) and not final['wm_optimizer']['state']
        if kind=='F':
            pretrained=torch.load(source/'WM_pretrained.pt',weights_only=True)['weights']
            random_pretrained_L2=float(sum((w0[k]-pretrained[k]).double().square().sum() for k,_ in model.named_parameters()).sqrt())
            assert random_pretrained_L2>0
            random_initial=make_world(seed+800000,read(source/'transform.json')['delta_scale'])
            assert tensor_sha(w0)==tensor_sha(random_initial.state_dict()) and initial['random_WM_rng_seed']==seed+800090
        torch.testing.assert_close(final['wm']['delta_scale'],w0['delta_scale'],atol=0,rtol=0)
        if adaptive:
            wlog=pd.read_csv(folder/'WM_updates.csv.gz');assert wlog.step.tolist()==list(range(128,60001,4));assert wlog.optimizer_step.tolist()==list(range(1,wm_count+1))
            if not cached:
                assert (wlog.factual_min_id>=np.maximum(0,wlog.step-20000)).all() and (wlog.factual_max_id<wlog.step).all()
    autograd=0;forward_rows=0;loss_origin_rows=0;wm_prediction_rows=0;actual_h=[];new_diagnostics=[]
    traces=joblib.load(folder/'actual_batch_QA.joblib')
    for trace in traces:
        lineage(trace,rows);receipt=qa_check(trace,cfg);autograd+=receipt['autograd_evaluations'];loss_origin_rows+=receipt['Q_input_rows'];forward_rows+=3*receipt['Q_input_rows']
        hs=trace['real']['horizon'];actual_h.extend(hs.tolist())
        if trace['planning'] is not None:
            p=trace['planning'];w=make_world(seed,read(source/'transform.json')['delta_scale']);w.load_state_dict(p['WM_weights'])
            np.testing.assert_array_equal(p['origins'],obs[p['origin_ids']]);np.testing.assert_array_equal(p['actions'],rows.action.to_numpy()[p['origin_ids']])
            with torch.no_grad():pred=w.predict(p['origins'],p['actions']).next_observation
            np.testing.assert_array_equal(pred,p['raw_next']);np.testing.assert_array_equal(pred,trace['planning_batch'].next_observation)
            assert not trace['planning_batch'].next_observation.requires_grad and p['WM_SHA_before']==p['WM_SHA_after']
            forward_rows+=len(pred);wm_prediction_rows+=len(pred)
        if kind=='G':
            ids=trace['extra_factual_ids'];b=trace['planning_batch'];np.testing.assert_array_equal(b.observation,obs[ids]);np.testing.assert_array_equal(b.next_observation,nxt[ids]);np.testing.assert_allclose(b.reward,rows.reward.to_numpy()[ids],atol=1e-6);np.testing.assert_array_equal(b.action,rows.action.to_numpy()[ids]);np.testing.assert_array_equal(b.terminated,rows.terminated.to_numpy()[ids]);np.testing.assert_array_equal(b.truncated,rows.truncated.to_numpy()[ids])
    if not cached:
        assert sorted(t['step'] for t in traces)==s['diagnostic_rule']
        assert s['Q_skips']==0 and sum(s['horizon_histogram'].values())==expected*64
        assert sum(int(k)*v for k,v in s['horizon_histogram'].items())==s['sampled_reward_terms']==int(updates.m_sum.sum())
        assert s['environment_queries']['target_training']==60000==s['new_interactions']
        # The actual target counter equals one per factual step; no extra planning step.
        assert s['planning_environment_queries']==s['imagined_chains']==0
        assert all(x['unchanged'] for x in s['evaluation_QA'])
        assert s['extra_diagnostic_backwards']==0
    evaluation=pd.read_csv(folder/'evaluation.csv');at=COARSE if s['phase']=='grid' else DENSE
    expected_queries={'target':60000,'evaluation':14400} if cached else {'target_training':60000,('reference_evaluation' if s['phase']=='grid' else 'holdout'):len(at)*2400}
    assert s['environment_queries']==expected_queries,(s['environment_queries'],expected_queries)
    assert sorted(evaluation.step.unique())==at and evaluation.groupby('step').size().eq(10).all()
    seeds=read(out/'config.json')['reference_seeds' if s['phase']=='grid' else 'holdout_seeds']
    q=make_learner(seed,cfg);q.online_model.load_state_dict(final['online']);before=tensor_sha(q.online_model.state_dict())
    repeated,_=evaluate(q.online_model,response,seeds,role='validator');assert before==tensor_sha(q.online_model.state_dict())
    a=evaluation[evaluation.step.eq(60000)].sort_values('eval_seed');b=pd.DataFrame(repeated).sort_values('eval_seed')
    assert a.actions_sha256.tolist()==b.actions_sha256.tolist()
    for key in ['return_sum','reward_per_minute','band_fraction','Ti_MAE','ON_minutes','max_consecutive_ON']:np.testing.assert_allclose(a[key],b[key],atol=1e-10,rtol=1e-12)
    return dict(seed=seed,response=response,kind=kind,n=n,phase=s['phase'],origin=s['origin'],status='pass',manual_autograd=autograd,diagnostic_forward_rows=forward_rows,manual_Q_forward_rows=3*loss_origin_rows,manual_Q_forward_calls=3*autograd,WM_prediction_rows=wm_prediction_rows,forward_basis='one Q current plus online/target endpoint per loss; one WM prediction per recorded planning batch',actual_batch_count=len(traces),actual_h_min=int(min(actual_h)),actual_h_max=int(max(actual_h)),WM_parameter_L2=wm_L2,F_initial_pretrained_parameter_L2=random_pretrained_L2,Q_Adam=expected,WM_gradients=wm_count,checkpoint_reload_episodes=10,warmup_trajectory_SHA=tensor_sha(rows[['Ti','Tb','sin','cos','action','reward','next_Ti','next_Tb','next_sin','next_cos']].iloc[:512].to_numpy()))


def resume_state_check(folder,n):
    """Round-trip actual state and replay draws; no optimizer/model/env execution."""
    source=Path(folder)/'resume.joblib';source_sha=file_sha(source);saved_torch=torch.get_rng_state().clone()
    original=joblib.load(source)
    try:
        torch.set_rng_state(original['torch_rng']);before=base.fingerprint(original)
        with tempfile.TemporaryDirectory(prefix='thermal_sweep_state_') as temp:
            target=Path(temp)/'roundtrip.joblib';joblib.dump(original,target,compress=3);restored=joblib.load(target)
        torch.set_rng_state(restored['torch_rng']);assert before==base.fingerprint(restored)
        assert original['sync_steps']==restored['sync_steps'] and original['horizon_hist']==restored['horizon_hist']
        learner=restored['learner']
        assert {id(p) for g in learner.optimizer.param_groups for p in g['params']}=={id(p) for p in learner.online_model.parameters()}
        assert all(p.data_ptr()!=q.data_ptr() for p,q in zip(learner.online_model.parameters(),learner.target_model.parameters()))
        if restored['wm'] is not None:
            assert {id(p) for g in restored['wm_opt'].param_groups for p in g['params']}=={id(p) for p in restored['wm'].parameters()}
        for role,length,batch_size in [('real',n,64),('wm',1,128),('plan',1,64)]:
            a,ids_a=original['replay'].sample(deepcopy(original['rng'][role]),batch_size,length)
            b,ids_b=restored['replay'].sample(deepcopy(restored['rng'][role]),batch_size,length)
            np.testing.assert_array_equal(ids_a,ids_b)
            names=['observation','action','reward','next_observation','terminated','truncated']+(['valid','horizon'] if length>1 else [])
            for name in names:torch.testing.assert_close(getattr(a,name),getattr(b,name),atol=0,rtol=0)
        torch.set_rng_state(original['torch_rng']);assert before==base.fingerprint(original)
        assert file_sha(source)==source_sha
        return dict(folder=str(folder),step=original['step'],n=n,status='pass',original_sha256=source_sha,state_fingerprint=before,optimizer_parameter_identity=True,independent_target_storage=True,RNG_replay_draws_equal=True,environment_queries=0,model_inference=0,optimizer_steps=0)
    finally:torch.set_rng_state(saved_torch)


def validate(out):
    configure();out=Path(out).resolve();tick=time.perf_counter();query0=QUERY_COUNTS.copy();cfg=read(base.CONFIG);config=read(out/'config.json');statuses=read(out/'run_status.json')
    for name,receipt in [('amendment_frozen.json','amendment_sha256.json'),('timing_decision_frozen.json','timing_decision_sha256.json'),('selection_frozen.json','selection_sha256.json')]:assert file_sha(out/name)==read(out/receipt)['sha256']
    amendment=read(out/'amendment_frozen.json');assert config==amendment['config']
    for rel,h in amendment['source_sha256'].items():assert file_sha(ROOT/rel)==h,(rel,'frozen science code changed')
    decision=read(out/'timing_decision_frozen.json');seeds=decision['exploration_seeds'];selection=read(out/'selection_frozen.json');nstar=selection['n_star']
    assert nstar>1 and file_sha(out/'selection_input_validation.csv')==selection['input_sha256']
    assert selection['selector_code_sha256']==amendment['source_sha256']['experiments/thermal_sweep.py']
    assert selection['initial_conditions_sha256']==file_sha(out/'evaluation_initial_conditions.csv')
    assert selection['exploration_seeds']==seeds and selection['confirmation_seeds']==config['confirmation_seeds']
    assert nstar==next(r['n_plus'] for r in selection['rows'] if r['response']=='long' and r['kind']=='Dyna')
    data=pd.read_csv(out/'selection_input_validation.csv');assert set(data.seed)==set(seeds) and set(data.evaluation)=={'validation'}
    selection_check(data,selection['rows'])
    assert selection['allowed_input_role']=='validation only' and selection['holdout_inspected'] is False
    means=data.groupby(['response','kind','n']).size();assert len(means)==32 and means.eq(len(seeds)).all()
    validation_rows=pd.read_csv(out/'grid_validation_evaluation.csv')
    assert set(validation_rows.eval_seed)==set(config['validation_seeds'])
    for key,g in validation_rows.groupby(['seed','response','kind','n']):
        curve=g.groupby('step').reward_per_minute.mean().reindex(COARSE)
        assert curve.notna().all() and g.groupby('step').size().eq(10).all()
        expected=np.sum((curve.to_numpy()[:-1]+curve.to_numpy()[1:])/2*np.diff(COARSE))/60000
        row=data[(data.seed==key[0])&(data.response==key[1])&(data.kind==key[2])&(data.n==key[3])]
        assert len(row)==1;np.testing.assert_allclose(row.AUC.iloc[0],expected,atol=1e-14,rtol=1e-13)
    initial=pd.read_csv(out/'evaluation_initial_conditions.csv');assert initial.reset_seed.nunique()==20 and not initial[['Ti','Tb','sin','cos']].duplicated().any()
    assert read(out/'preflight.json')['evaluation_reset_collisions']==read(out/'preflight.json')['actual_initial_state_collisions']==0
    assert len(statuses)==32*len(seeds)+33
    assert sum(s['origin']=='cached' for s in statuses)==8*len(seeds)
    assert sum(s['origin']=='new' for s in statuses)==24*len(seeds)+33
    for s in statuses:
        if s['phase']!='grid':
            assert s['n']==(1 if s['kind'] in 'AC' else nstar)
            assert s['seed'] in config['confirmation_seeds']
            assert read(Path(s['folder'])/'initialization.json')['Q_optimizer_empty']
            # All new target checkpoints postdate n* freeze.
            assert (Path(s['folder'])/'checkpoint_0.pt').stat().st_mtime>(out/'selection_frozen.json').stat().st_mtime
    checked=[];source_rows=[];Q0={}
    for phase,sourceseeds in [('grid',seeds),('confirmation',config['confirmation_seeds'])]:
        for seed in sourceseeds:
            for response in RESPONSES:
                f=base.source_folder(out/phase,seed,response);d=dict(np.load(f/'source.npz'));split=np.load(f/'source_split.npz');tf=read(f/'transform.json');train=split['train'];val=split['validation']
                assert not set(d['episode'][train])&set(d['episode'][val]);np.testing.assert_array_equal(train,d['episode']%5!=4)
                std=np.maximum((d['next_observation'][train,:2]-d['observation'][train,:2]).std(0),1e-8);np.testing.assert_allclose(tf['delta_scale'],std,atol=0,rtol=0)
                support=np.concatenate([d['observation'][train,:2],d['next_observation'][train,:2]])
                np.testing.assert_array_equal(np.array(tf['source_temperature_range'],np.float32),[support.min(0),support.max(0)])
                ss=read(f/'source_status.json')
                for name,key in [('source.npz','source_sha256'),('source_split.npz','split_sha256'),('target_probe.npz','probe_sha256'),('transform.json','transform_sha256')]:assert file_sha(f/name)==ss[key]
                p=read(f/'pretrain_status.json');q0=torch.load(f/'Q_initial.pt',weights_only=True);fresh=make_learner(seed,cfg)
                assert not q0['optimizer']['state'];assert tensor_sha(q0['online'])==tensor_sha(fresh.online_model.state_dict())
                Q0[seed,response]=tensor_sha(q0['online']);assert p['Q_optimizer_steps']==p['Q_replay_insertions']==0
                curve=pd.read_csv(f/'pretrain_curve.csv');selected=torch.load(f/'WM_pretrained.pt',weights_only=True)
                assert selected['step']==int(curve.loc[curve.source_validation_scaled_MSE.idxmin(),'step'])
                source_rows.append(dict(phase=phase,seed=seed,response=response,train_rows=int(train.sum()),validation_rows=int(val.sum()),new_source_queries=20000 if phase=='confirmation' else 0,new_pretrain_gradients=3000 if phase=='confirmation' else 0))
            assert Q0[seed,'short']==Q0[seed,'long']
    for i,s in enumerate(statuses):
        checked.append(validate_cell(s,out,cfg))
        print(f'validated {i+1}/{len(statuses)} {s["seed"]} {s["response"]} {s["arm"]}',flush=True)
    warmup=pd.DataFrame(checked).groupby(['seed','response']).warmup_trajectory_SHA.nunique();assert warmup.eq(1).all()
    for seed in config['confirmation_seeds']:
        for response in RESPONSES:
            starts={k:read(base.source_folder(out/'confirmation',seed,response)/k/'initialization.json') for k in 'ABCD'}
            keys=['Q_sha','target_sha','initial_obs','rng']
            for key in keys:assert all(starts[k][key]==starts['A'][key] for k in 'BCD')
            assert starts['C']['WM_sha']==starts['D']['WM_sha']
        long={k:read(base.source_folder(out/'confirmation',seed,'long')/k/'initialization.json') for k in 'DEFG'}
        for key in keys:assert all(long[k][key]==long['D'][key] for k in 'EFG')
        assert long['D']['WM_sha']==long['E']['WM_sha'] and long['F']['WM_sha']!=long['D']['WM_sha']
    resume_checks=[resume_state_check(base.source_folder(out/'confirmation',config['confirmation_seeds'][0],'long')/kind,1 if kind in 'AC' else nstar) for kind in 'ABCDEFG']
    write(out/'resume_state_validation.json',dict(status='pass',checks=resume_checks,environment_queries=0,model_inference=0,optimizer_steps=0))
    preserved=read(out/'protected_sha256.json');changed=[p for p,h in preserved.items() if not Path(p).exists() or file_sha(p)!=h];assert not changed,changed
    completion=read(out/'worker_completion.json');assert completion['summed_worker_seconds']<=21600
    expected_queries=dict(target_training=(24*len(seeds)+33)*60000,reference_evaluation=24*len(seeds)*6*2400,validation=32*len(seeds)*6*2400,source=120000,probe=6000,holdout=33*11*2400)
    assert completion['environment_queries']==expected_queries,(completion['environment_queries'],expected_queries)
    pd.DataFrame(checked).to_csv(out/'actual_run_validation.csv',index=False)
    result=dict(status='pass',conditions=len(checked),checks=checked,source_checks=source_rows,resume_state_checks=len(resume_checks),protected_files=len(preserved),changed_protected_files=changed,environment_queries=dict(QUERY_COUNTS-query0),manual_autograd=sum(r['manual_autograd'] for r in checked),diagnostic_forward_rows=sum(r['diagnostic_forward_rows'] for r in checked),manual_Q_forward_rows=sum(r['manual_Q_forward_rows'] for r in checked),manual_Q_forward_calls=sum(r['manual_Q_forward_calls'] for r in checked),WM_prediction_rows=sum(r['WM_prediction_rows'] for r in checked),optimizer_steps=0,planning_env_queries=0,imagined_chains=0,wall_seconds=time.perf_counter()-tick,checked_at=now())
    write(out/'validation.json',result);print({k:v for k,v in result.items() if k not in ['checks','source_checks']},flush=True)


def tests(out):
    import pytest
    out=Path(out);out.mkdir(parents=True,exist_ok=True);configure()
    local=types.ModuleType('tests');local.__path__=[str(ROOT/'tests')];sys.modules['tests']=local
    tick=time.perf_counter();q0=QUERY_COUNTS.copy()
    code=pytest.main(['-q','-p','no:cacheprovider',str(ROOT/'tests'),'--junitxml='+str(out/'pytest.xml')])
    write(out/'pytest_result.json',dict(status='pass' if code==0 else 'fail',exitcode=code,seconds=time.perf_counter()-tick,thermal_fixture_queries=dict(QUERY_COUNTS-q0)))
    if code:raise SystemExit(code)


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--tests-only',action='store_true');a=p.parse_args()
    tests(a.run) if a.tests_only else validate(a.run)
if __name__=='__main__':main()
