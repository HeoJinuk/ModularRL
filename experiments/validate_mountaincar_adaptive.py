"""Actual MountainCar run validation, distinct from deterministic pytest fixtures."""
import argparse
from pathlib import Path
from copy import deepcopy
import time
import hashlib
import subprocess
import joblib
import numpy as np
import pandas as pd
import torch
from .mountaincar_adaptive import (ROOT,ARMS,read,write,sha,configure,make_learner,loss_details,planning,Transform,predict_world,make_world,tensor_sha,fingerprint,evaluate)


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


def smoke(out):
    configure();out=Path(out);tick=time.perf_counter();cfg=read(out/'config.json');p=read(out/'profile_timing_budget_decision.json');checks=[];autograd=0
    for status in p['profile_statuses']:
        folder=out/'profile'/f'seed_{cfg["seeds"][0]}'/status['arm'];ctx=joblib.load(folder/'resume.joblib');updates=pd.read_csv(folder/'Q_updates.csv.gz');rows=pd.read_csv(folder/'interactions.csv.gz')
        assert status['step']==4000 and status['Q_update_events']>=100 and status['counts']['Q_Adam']==1504
        assert updates.groupby('step').size().eq(8).all() and updates.optimizer_step.tolist()==list(range(1,1505))
        assert rows.loc[rows.step.le(2000),'gravity'].eq(.0025).all() and rows.loc[rows.step.gt(2000),'gravity'].eq(.00275).all()
        assert status['target_sync_steps']==list(range(600,4001,600))
        if status['arm'][0]=='D':assert status['counts']['WM_gradients']==969 and status['counts']['planning_backward']==1504 and status['WM_start_sha']!=status['WM_final_sha']
        for q in joblib.load(folder/'actual_batch_QA.joblib'):autograd+=qa_check(q,cfg)['autograd_evaluations']
        checks.append(dict(arm=status['arm'],status='pass',actual_Q_Adam=1504,real_n=3,phase_shift=2000))
    result=dict(status='pass',profile_runs=checks,actual_gradient_QA=True,manual_Adam=True,validator_autograd_evaluations=autograd,validator_optimizer_steps=0,validator_environment_queries=0,wall_seconds=time.perf_counter()-tick)
    write(out/'smoke_validation.json',result);print(result,flush=True);return result


def validate(out):
    configure();out=Path(out);tick=time.perf_counter();m=read(out/'manifest_frozen.json');cfg=m['config'];assert sha(out/'manifest_frozen.json')==read(out/'manifest_sha256.json')['sha256']
    source_proof={}
    for rel,h in m['source_sha256'].items():
        frozen=out/'source_frozen'/Path(rel).name;assert sha(frozen)==h
        if sha(ROOT/rel)!=h:
            assert Path(rel).name=='mountaincar_adaptive.py'
            expected=frozen.read_text().replace('out=prepare();profile_and_freeze(out);worker(out)', 'out=prepare();profile_and_freeze(out)\n        from .validate_mountaincar_adaptive import smoke\n        smoke(out);worker(out)').replace('reference_files_missing=', 'reference_files_missing_at_design_commit_0b97e45=')
            assert (ROOT/rel).read_text()==expected,'Only the documented post-run CLI smoke/metadata fix may differ'
            source_proof[rel]=dict(frozen_sha256=h,current_sha256=sha(ROOT/rel),change='bare CLI now calls smoke before worker; historical missing-reference metadata explicitly pinned to design commit; all scientific code byte-identical')
    statuses=read(out/'run_status.json');queries=0;autograd=0;checked=[];WM_rows=0
    for seed in cfg['seeds']:
        sf=out/f'seed_{seed}';sdata=read(sf/'source_status.json');data=dict(np.load(sf/'source.npz'));sp=np.load(sf/'source_split.npz');probe=dict(np.load(sf/'B_probe.npz'))
        assert sha(sf/'source.npz')==sdata['source_sha256'] and sha(sf/'B_probe.npz')==sdata['probe_sha256']
        assert len(data['action'])==40000 and len(probe['action'])==2000
        assert not set(data['episode'][sp['train']])&set(data['episode'][sp['validation']])
        for z in ['train','validation']:assert set(data['policy'][sp[z]])=={'random','momentum'}
        tf=Transform.load(read(sf/'WM_transform_train_only.json'));ref=Transform.fit(data,sp['train'])
        for k in vars(tf):np.testing.assert_allclose(getattr(tf,k),getattr(ref,k),atol=0,rtol=0)
        pre=torch.load(sf/'WM_pretrained.pt',weights_only=True);curve=pd.read_csv(sf/'pretrain_curve.csv')
        assert pre['step']==int(curve.loc[curve.source_validation_scaled_MSE.idxmin(),'step']) and read(sf/'pretrain_status.json')['Q_optimizer_steps']==0
        q0=torch.load(sf/'Q_initial.pt',weights_only=True)
        for arm in ARMS:
            s=next(r for r in statuses if r['seed']==seed and r['arm']==arm)
            if s['status']!='complete':checked.append(dict(seed=seed,arm=arm,status=s['status']));continue
            folder=sf/arm;ctx=joblib.load(folder/'resume.joblib');torch.set_rng_state(ctx['torch_rng']);before=fingerprint(ctx)
            assert ctx['step']==cfg['actual_steps'] and len(ctx['replay'])==10000 and ctx['replay'].total==ctx['step']
            assert s['counts']['Q_Adam']==8*(cfg['actual_steps']//16-999//16)
            assert s['target_sync_steps']==list(range(600,cfg['actual_steps']+1,600))
            assert all(int(v['step'])==s['counts']['Q_Adam'] for v in ctx['learner'].optimizer.state.values())
            final=torch.load(folder/'checkpoint_final.pt',weights_only=True)
            assert tensor_sha(final['online'])==tensor_sha(ctx['learner'].online_model.state_dict())
            rows=pd.read_csv(folder/'interactions.csv.gz');assert len(rows)==s['new_interactions']
            assert rows.loc[rows.step.gt(cfg['shift']),'gravity'].eq(.00275).all()
            if arm[0]!='E':
                init=read(folder/'initialization.json');assert init['Q_sha']==tensor_sha(q0['online']) and init['Q_target_sha']==tensor_sha(q0['target']) and init['Q_optimizer_empty'] and init['Q_replay_empty']
                assert rows.loc[rows.step.le(cfg['shift']),'gravity'].eq(.0025).all()
            else:
                br=read(folder/'branch_restoration.json');assert sha(Path(br['source']))==br['source_sha256'];assert br['status']=='pass' and s['local_counts']['WM_gradients']==0 and s['WM_start_sha']==s['WM_final_sha']==br['WM_frozen_sha']
                dctx=joblib.load(sf/'D_Dyna_n_pretrained_adaptive/branch_at_shift.joblib');torch.set_rng_state(dctx['torch_rng']);assert fingerprint(dctx)==br['exact_fingerprint'];assert tensor_sha(ctx['wm_opt'].state_dict())==tensor_sha(dctx['wm_opt'].state_dict());torch.set_rng_state(ctx['torch_rng'])
                drows=pd.read_csv(sf/'D_Dyna_n_pretrained_adaptive/interactions.csv.gz');cols=['position','velocity','action','reward','next_position','next_velocity','terminated','truncated']
                pd.testing.assert_frame_equal(rows[cols].head(16).reset_index(drop=True),drows[drows.step.gt(cfg['shift'])][cols].head(16).reset_index(drop=True))
            if arm[0] in 'CDF':
                wtrace=pd.read_csv(folder/'WM_updates.csv.gz');assert len(wtrace)==(cfg['actual_steps']-128)//4+1
                assert s['WM_start_sha']!=s['WM_final_sha'] and all(int(v['step'])==s['counts']['WM_gradients'] for v in ctx['wm_opt'].state.values())
                if arm[0]!='F':assert read(folder/'initialization.json')['WM_sha']==tensor_sha(pre['weights'])
                else:assert read(folder/'initialization.json')['WM_sha']!=tensor_sha(pre['weights'])
            factual=rows.copy()
            if arm[0]=='E':
                prefix=pd.read_csv(sf/'D_Dyna_n_pretrained_adaptive/interactions.csv.gz');factual=pd.concat([prefix[prefix.step.le(cfg['shift'])],rows],ignore_index=True)
            factual=factual.set_index('step')
            for sample in joblib.load(folder/'actual_batch_QA.joblib'):
                autograd+=qa_check(sample,cfg)['autograd_evaluations']
                source=factual.loc[sample['real_ids']+1]
                np.testing.assert_array_equal(source[['position','velocity']].to_numpy(np.float32),sample['real']['observation'])
                assert (sample['real_ids']+1<=sample['step']).all()
                p=sample['planning']
                if p is not None:
                    observed=factual.loc[p['origin_ids']+1]
                    np.testing.assert_array_equal(observed[['position','velocity']].to_numpy(np.float32),p['origins'])
                    np.testing.assert_array_equal(observed.action,p['actions'])
                    assert (p['origin_ids']+1<=sample['step']).all()
                    net=make_world(0);net.load_state_dict(p['WM_weights']);nxt=p['origins']+predict_world(net,tf,p['origins'],p['actions']);WM_rows+=len(nxt)
                    np.testing.assert_array_equal(nxt,p['raw_next']);bounded=np.clip(nxt,[-1.2,-.07],[.6,.07]).astype(np.float32);bounded[(bounded[:,0]<=-1.2)&(bounded[:,1]<0),1]=0
                    np.testing.assert_array_equal(bounded,p['predicted_next']);np.testing.assert_array_equal(bounded,sample['plan']['next_observation']);assert p['WM_SHA_before']==p['WM_SHA_after']
            reload=make_learner(0,cfg).online_model;reload.load_state_dict(final['online']);ev=evaluate(reload,.00275,cfg['evaluation_seeds']);queries+=sum(r['length'] for r in ev)
            dest=out/'validator_reload';dest.mkdir(exist_ok=True);pd.DataFrame(ev).to_csv(dest/f'{seed}_{arm}.csv',index=False)
            write(out/'validator_progress.json',dict(seed=seed,arm=arm,environment_queries=queries,autograd_evaluations=autograd))
            saved=pd.read_csv(folder/'evaluation.csv');saved=saved[saved.phase.eq('B')&saved.step.eq(cfg['actual_steps'])].sort_values('eval_seed')
            for fresh,(_,row) in zip(ev,saved.iterrows()):assert fresh['actions_sha256']==row.actions_sha256 and fresh['goal_success']==row.goal_success and fresh['return_sum']==row.return_sum
            assert before==fingerprint(ctx) and all(q['unchanged'] for q in s['evaluation_QA'])
            B=saved # fixed B curve must include all eleven fractions exactly once per seed
            alle=pd.read_csv(folder/'evaluation.csv');counts=alle[alle.phase.eq('B')].groupby('B_steps').size();assert len(counts)==11 and counts.eq(10).all()
            checked.append(dict(seed=seed,arm=arm,status='pass',checkpoint_reload=True,updates=s['counts']['Q_Adam'],new_interactions=s['new_interactions']))
    preserved=0;foreign_changes=[];additive_exports=[]
    allowed={'modular_rl/data/__init__.py','modular_rl/component/world_model/__init__.py','modular_rl/world_models.py'}
    for p,h in read(out/'protected_inputs_sha256.json').items():
        if sha(p)!=h:
            rel=str(Path(p).relative_to(ROOT))
            if rel in allowed:
                expected=hashlib.sha256(subprocess.check_output(['git','show','8906c37:'+rel],cwd=ROOT)).hexdigest()
                assert sha(p)==expected,'unexpected additional core change: '+p
                additive_exports.append(dict(path=rel,baseline_sha256=h,current_sha256=expected,concurrent_commit='8906c37',change='additive world-model exports; original batch bindings/data implementations unchanged'))
            elif 'modular_rl' in Path(p).parts:raise AssertionError('used/other core source changed: '+p)
            else:foreign_changes.append(p)
        else:preserved+=1
    receipt=read(out/'worker_receipts.json');assert receipt['active'] is None and sum(p['wall_seconds'] for p in receipt['phases'])<=14400
    result=dict(status='pass',run=str(out),conditions=checked,validation_environment_queries=queries,validation_autograd_evaluations=autograd,validation_optimizer_steps=0,post_execution_source_proof=source_proof,validation_WM_forward_rows=WM_rows,protected_files=preserved,concurrent_foreign_file_changes=foreign_changes,concurrent_additive_exports=additive_exports,wall_seconds=time.perf_counter()-tick)
    write(out/'validation.json',result);print(result,flush=True);return result



def run_tests(out):
    """Pin this checkout's namespace; the shared venv has another tests package."""
    import sys,types,importlib.machinery,pytest
    package=types.ModuleType('tests');package.__path__=[str(ROOT/'tests')]
    package.__spec__=importlib.machinery.ModuleSpec('tests',loader=None,is_package=True)
    sys.modules['tests']=package
    paths=['tests/test_mountaincar_adaptive.py','tests/test_double_dqn.py','tests/test_n_step_replay_learning.py','tests/test_sequence_replay.py','tests/test_dqn_learner.py']
    return pytest.main(paths+['-q','-p','no:cacheprovider','--junitxml='+str(Path(out)/'pytest.xml')])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--smoke-only',action='store_true');p.add_argument('--tests-only',action='store_true');a=p.parse_args()
    if a.tests_only:raise SystemExit(run_tests(a.run))
    smoke(a.run) if a.smoke_only else validate(a.run)
