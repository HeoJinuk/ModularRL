"""Saved factual batches, reward routing, manual Adam and frozen policy audit."""
import argparse,time
from pathlib import Path
from types import SimpleNamespace
import joblib
import numpy as np
import pandas as pd
import torch
from . import thermal_reward_sensitivity as rs



def validate_actual_trace(trace,cfg,arm):
    """Validate target arithmetic independently, then isolate gradient/Adam.

    Float64 reward summation and production float32 reduction can round to
    neighboring targets. Near cancellation of real+planning gradients magnifies
    their relative difference. First check target against the independent scalar
    reference with the unchanged tolerance. Then use the recorded detached
    target for the gradient/Adam check, retaining its original strict tolerance.
    This does not change any learned checkpoint, production equation or target.
    """
    q=rs.make_learner(0,cfg);q.online_model.load_state_dict(trace['Q_before']);q.target_model.load_state_dict(trace['target_weights'])
    expected=rs.scalar_target(trace['real_batch'],q.online_model,q.target_model,cfg['gamma'],arm,trace.get('mu'))
    np.testing.assert_allclose(expected,trace['real']['target'],atol=5e-5,rtol=5e-6)
    if 'WM_SHA_after_Q' in trace['planning']:
        result=rs.manual_gradient_adam(trace,cfg,np.asarray(trace['real']['target'],dtype=np.float64))
        result.update(max_target_error=float(np.max(np.abs(expected-trace['real']['target']))),gradient_reference='recorded detached target after independent float64 target validation')
        return result
    return rs.validate_trace(trace,cfg,arm)


def validate(out):
    rs.configure();out=Path(out);tick=time.perf_counter();q0=rs.QUERY_COUNTS.copy();f0=rs.FORWARDS.copy();manifest=rs.read(out/'manifest_frozen.json')
    assert rs.file_sha(out/'manifest_frozen.json')==rs.read(out/'manifest_sha256.json')['sha256']
    for p,h in manifest['source_sha256'].items():assert rs.file_sha(rs.ROOT/p)==h,p
    assert rs.read(out/'cache_evaluation.json')['status']=='pass'
    results=[];checks=[];trajectory=[];diagnostics=[];examples=[];allupdates=[];wmmetrics=[];eval_seconds=0.;cold={};wmcold={};initial_common={}
    for s in rs.read(out/'run_status.json'):
        if s['status'] not in ['complete','cached_complete']:continue
        new=s['origin']=='new';rid=s['reward_id'];cfg=rs.cell_config(rid);f=Path(s['folder']);seed=s['seed'];response=s['response'];arm=s['arm'];init=rs.read(f/'initialization.json');sf=f.parent
        qinitial=torch.load(sf/'Q_initial.pt',weights_only=True);w0=torch.load(sf/'WM_pretrained.pt',weights_only=True)['weights'];tf=rs.read(sf/'transform.json')
        assert init['Q_sha']==init['target_sha']==rs.tensor_sha(qinitial['online']) and init['Q_optimizer_empty'] and init['WM_optimizer_empty'] and init['replay_empty'] and init['WM_sha']==rs.tensor_sha(w0)
        key=(seed,response);cold.setdefault(key,init['Q_sha']);wmcold.setdefault(key,init['WM_sha']);assert cold[key]==init['Q_sha'] and wmcold[key]==init['WM_sha']
        rows=pd.read_csv(f/'interactions.csv.gz');updates=pd.read_csv(f/'Q_updates.csv.gz');wupdates=pd.read_csv(f/'WM_updates.csv.gz');steps=s['step']
        assert len(rows)==steps==60000 and updates.step.tolist()==list(range(512,60001,4)) and wupdates.step.tolist()==list(range(128,60001,4))
        assert updates.optimizer_step.tolist()==list(range(1,14874)) and wupdates.optimizer_step.tolist()==list(range(1,14970))
        assert s['counts']['Q_Adam']==14873 and s['counts']['WM_gradients']==14969 and s['counts']['imagined_transitions']==951872
        assert not rows.terminated.any() and rows.truncated.eq(rows.minute.eq(239)).all() and rows.episode.eq((rows.step-1)//240).all()
        np.testing.assert_allclose(rows.epsilon,1-.95*np.minimum(1.,(rows.step-1)/12000),atol=1e-14,rtol=0)
        obs=rows[['Ti','Tb','sin','cos']].to_numpy(np.float32);nxt=rows[['next_Ti','next_Tb','next_sin','next_cos']].to_numpy(np.float32);ongoing=~rows.truncated.to_numpy()[:-1]
        np.testing.assert_array_equal(obs[1:][ongoing],nxt[:-1][ongoing]);_,_,ad,bd=rs.matrices(rs.RESPONSES[response],1.2)
        np.testing.assert_allclose(nxt[:,:2],obs[:,:2]@ad.T+np.stack([rows.action,15+2*obs[:,2]],1)@bd.T,atol=4e-6,rtol=1e-7)
        if new:
            assert rid=='R_abs' and rows.reward_id.eq(rid).all() and rows.config_hash.eq(cfg['config_hash']).all()
            np.testing.assert_allclose(rows.reward,rs.reward_value(rows.next_Ti_native.to_numpy(),rid),atol=1e-14,rtol=0)
            np.testing.assert_allclose(rows.reward.mean(),-np.abs(rows.next_Ti_native-22).mean(),atol=1e-14,rtol=0)
            np.testing.assert_allclose(rows.mu_collect,(1-rows.epsilon)*rows.action.eq(rows.greedy_action)+rows.epsilon/2,atol=1e-14,rtol=0)
            behavior=np.random.default_rng(seed+101)
            for eps,g,branch,action in zip(rows.epsilon,rows.greedy_action,rows.random_branch,rows.action):
                sampled=bool(behavior.random()<eps);chosen=int(behavior.integers(2)) if sampled else int(g)
                assert sampled==bool(branch) and chosen==int(action)
        else:np.testing.assert_allclose(rows.reward,rs.reward_value(nxt[:,0],rid),atol=2e-6,rtol=1e-6)
        traces=joblib.load(f/'actual_batch_QA.joblib');target_checks=[]
        for trace in traces:
            target_checks.append(validate_actual_trace(trace,cfg,arm));b=trace['real_batch'];seq=isinstance(b,rs.SequenceBatch)
            for i,idx in enumerate(trace['real_ids']):
                h=int(b.horizon[i]) if seq else 1;truth=rows.iloc[idx:idx+h];assert truth.episode.nunique()==1
                if seq:
                    assert h==min(10,240-int(truth.minute.iloc[0])) and idx<=max(trace['step']-10,(trace['step']//240)*240-1)
                    np.testing.assert_array_equal(b.observation[i,:h],obs[idx:idx+h]);np.testing.assert_array_equal(b.next_observation[i,:h],nxt[idx:idx+h]);np.testing.assert_array_equal(b.action[i,:h],truth.action.to_numpy());np.testing.assert_array_equal(b.reward[i,:h],truth.reward.to_numpy(np.float32))
                else:
                    np.testing.assert_array_equal(b.observation[i],obs[idx]);np.testing.assert_array_equal(b.next_observation[i],nxt[idx]);assert float(b.reward[i])==float(np.float32(truth.reward.iloc[0]))
                if new:np.testing.assert_allclose(trace['mu'][i,:h],truth.mu_collect,atol=1e-14,rtol=0)
            p=trace['planning']
            if trace['step']==512:
                initial_common[(seed,response,arm,rid)]=dict(factual512=rs.tensor_sha(dict(obs=obs[:512],action=rows.action.to_numpy()[:512],next_obs=nxt[:512])),Q_before=rs.tensor_sha(trace['Q_before']),target_before=rs.tensor_sha(trace['target_weights']),WM_before=rs.tensor_sha(p['WM_weights']),real_origin_ids=rs.tensor_sha(trace['real_ids']),planning_origin_ids=rs.tensor_sha(p['origin_ids']),planning_next=rs.tensor_sha(trace['planning_batch'].next_observation))
                assert not trace['optimizer_before']['state']
            wm=rs.RewardWorldModel(tf['delta_scale'],rid);wm.load_state_dict(p['WM_weights']);pb=trace['planning_batch'];pids=p['origin_ids'];np.testing.assert_array_equal(pb.observation,obs[pids]);np.testing.assert_array_equal(pb.action,rows.action.to_numpy()[pids])
            with torch.no_grad():pred=wm.predict(pb.observation,pb.action)
            torch.testing.assert_close(pred.next_observation,pb.next_observation,atol=0,rtol=0);torch.testing.assert_close(pred.reward,pb.reward,atol=0,rtol=0);torch.testing.assert_close(pred.reward,rs.reward_value(pred.next_observation[:,0],rid),atol=0,rtol=0)
            assert not pb.terminated.any() and not pb.next_observation.requires_grad and not pb.reward.requires_grad
            q=rs.make_learner(0,cfg);q.online_model.load_state_dict(trace['Q_before']);q.target_model.load_state_dict(trace['target_weights'])
            if 'planning_Q_gap' not in trace:
                with torch.no_grad():v=q.online_model(pb.observation).values.q[0].numpy()
                trace['planning_Q_gap']=np.abs(v[:,1]-v[:,0])
            if arm=='D':
                g0,d0=rs.tb.tree_target(q,b,True);d=trace['real'];np.testing.assert_allclose(g0,d['sigma0'],atol=5e-5,rtol=5e-6);np.testing.assert_array_equal(d['first_zero'],d0['first_non_greedy']);np.testing.assert_array_equal(d['ell'],d0['ell'])
                np.testing.assert_allclose(d['rho'],d['pi']/trace['mu'][:,1:].numpy(),atol=2e-6,rtol=2e-6);np.testing.assert_allclose(d['c'],.5*d['rho']+.5*d['pi'],atol=1e-6,rtol=1e-6)
                np.testing.assert_allclose(d['Q_target_origin']+d['contribution'].sum(1),d['target'],atol=5e-5,rtol=5e-6)
            diag=rs.diagnostics(trace,b,trace['real_ids'],SimpleNamespace(total=trace['step'],reward_id=rid),trace['step'],arm)
            for row in diag:
                row.update(seed=seed,response=response)
                i=int(np.flatnonzero(trace['real_ids']==row['origin_id'])[0]);m=int(b.horizon[i]) if seq else 1
                row['depth_action']=int(b.action[i,int(row['depth'])]) if seq else int(b.action[i])
                if arm=='C':row['actual_bootstrap']=float(trace['real']['bootstrap'][i])
                elif arm in ['A','B']:row['actual_bootstrap']=float(trace['real']['target'][i]-row['nominal_reward_prefix'])
                else:
                    d=trace['real'];row['weighted_reward_prefix']=float(np.dot(d['weights'][i,:m],b.reward[i,:m].numpy()));row['weighted_CV_and_bootstrap']=float(d['target'][i]-row['weighted_reward_prefix']);row['nominal_endpoint_bootstrap']=float(cfg['gamma']**m*d['values'][i,m-1]*(not bool(b.terminated[i,m-1])))
            diagnostics+=diag
            if trace['step'] in [512,30000,60000]:
                examples.append(dict(seed=seed,response=response,arm=arm,reward_id=rid,step=trace['step'],origin=int(trace['real_ids'][0]),target=float(trace['real']['target'][0]),prediction=float(trace['real']['prediction'][0]),rewards=(b.reward[0,:int(b.horizon[0])].tolist() if seq else [float(b.reward[0])]),planning_reward=float(pb.reward[0]),planning_native_next_Ti=float(pb.next_observation[0,0])))
        cp=torch.load(f/'checkpoint_final.pt',weights_only=True);assert cp['counts']==s['counts'];assert rs.tensor_sha(cp['wm'])!=rs.tensor_sha(w0);torch.testing.assert_close(cp['wm']['delta_scale'],w0['delta_scale'],atol=0,rtol=0)
        assert cp['wm']['_extra_state']['training_steps']==w0['_extra_state']['training_steps']+14969
        assert all(int(state['step'])==14873 for state in cp['optimizer']['state'].values())
        if new:
            assert cp['reward_id']==rid and cp['config_hash']==cfg['config_hash']
            context=joblib.load(f/'resume.joblib');rs.guard_resume(context,cfg);replay=context['replay'];assert replay.total==60000 and replay.capacity==20000
            ids=np.arange(40000,60000);slots=ids%replay.capacity
            for saved,truth in [('obs',obs),('nxt',nxt),('action',rows.action.to_numpy()),('reward',rows.reward.to_numpy(np.float32)),('term',rows.terminated.to_numpy()),('trunc',rows.truncated.to_numpy()),('episode',rows.episode.to_numpy())]:np.testing.assert_array_equal(getattr(replay,saved)[slots],truth[ids])
            np.testing.assert_allclose(replay.mu[slots],rows.mu_collect.to_numpy()[ids],atol=1e-14,rtol=0);np.testing.assert_array_equal(replay.collected_greedy[slots],rows.greedy_action.to_numpy()[ids]);assert not replay.phase[slots].any()
            assert rs.tensor_sha(context['learner'].online_model.state_dict())==rs.tensor_sha(cp['online']) and rs.tensor_sha(context['wm'].state_dict())==rs.tensor_sha(cp['wm'])
        delta=float(sum((cp['wm'][name]-w0[name]).double().square().sum() for name in cp['wm'] if isinstance(cp['wm'][name],torch.Tensor) and name!='delta_scale').sqrt())
        evaluation=pd.read_csv(f/'evaluation.csv' if new else s['evaluation_file']);eval_at=rs.DENSE if new else [60000]
        for step in eval_at:
            path=f/f'checkpoint_{step}.pt';cp_at=torch.load(path,weights_only=True)
            if new:assert cp_at['reward_id']==rid and cp_at['config_hash']==cfg['config_hash']
            q.online_model.load_state_dict(cp_at['online']);before=rs.tensor_sha(q.online_model.state_dict());rng=torch.get_rng_state().clone();et=time.perf_counter()
            repeated,tr=rs.evaluate(q.online_model,response,manifest['config']['evaluation_seeds'],role='frozen_checkpoint_validator',curves=step==60000,reward_id=rid);eval_seconds+=time.perf_counter()-et
            assert before==rs.tensor_sha(q.online_model.state_dict()) and torch.equal(rng,torch.get_rng_state());a=pd.DataFrame(repeated).sort_values('eval_seed');b_eval=evaluation[evaluation.step.eq(step)].sort_values('eval_seed')
            assert a.actions_sha256.tolist()==b_eval.actions_sha256.tolist()
            for key in ['reward_per_minute','return_sum','Ti_MAE','band_distance_cost','band_fraction','ON_minutes','max_consecutive_ON','max_overshoot_C','Ti_abs_error_q99']:np.testing.assert_allclose(a[key],b_eval[key],atol=1e-10,rtol=1e-12)
            if rid=='R_abs':np.testing.assert_allclose(a.reward_per_minute,-a.Ti_MAE,atol=1e-12,rtol=1e-12)
            checks.append(dict(seed=seed,response=response,arm=arm,reward_id=rid,step=step,checkpoint_SHA=rs.file_sha(path),status='pass'))
            for row in tr:row.update(seed=seed,response=response,arm=arm,reward_id=rid,step=step)
            trajectory+=tr
        allupdates.append(updates.assign(seed=seed,response=response,arm=arm,reward_id=rid));wmmetrics.append(pd.read_csv(f/'WM_metrics.csv').assign(seed=seed,response=response,arm=arm,reward_id=rid))
        results.append(dict(seed=seed,response=response,arm=arm,reward_id=rid,status='pass',actual_targets=sum(t['rows'] for t in target_checks),max_target_error=max(t['max_target_error'] for t in target_checks),Q_Adam=14873,WM_Adam=14969,WM_weight_change_L2=delta,planning_environment_queries=0,imagined_chain_links=0,new_source_pretrain=0))
        rs.base.log(f'validated {seed} {response} {rid} {arm}')
    common_checks=[]
    for (seed,response,arm,rid),a in initial_common.items():
        if rid!='R_abs' or (seed,response,arm,'R_band') not in initial_common:continue
        b=initial_common[(seed,response,arm,'R_band')];checks_common={name:a[name]==b[name] for name in a};assert all(checks_common.values()),(seed,response,arm,checks_common)
        common_checks.append(dict(seed=seed,response=response,arm=arm,**checks_common))
    pd.DataFrame(common_checks).to_csv(out/'first512_reward_only_change_checks.csv',index=False)
    changed=[p for p,h in rs.read(out/'protected_sha256.json').items() if rs.file_sha(p)!=h];assert not changed,changed
    pd.DataFrame(results).to_csv(out/'actual_run_validation.csv',index=False);pd.DataFrame(checks).to_csv(out/'frozen_checkpoint_validation.csv',index=False);pd.DataFrame(trajectory).to_csv(out/'final_trajectories.csv.gz',index=False);pd.DataFrame(diagnostics).to_csv(out/'all_batch_diagnostics.csv.gz',index=False);pd.concat(allupdates,ignore_index=True).to_csv(out/'all_Q_updates.csv.gz',index=False);pd.concat(wmmetrics,ignore_index=True).to_csv(out/'WM_probe_metrics.csv',index=False);rs.write(out/'actual_target_examples.json',examples)
    result=dict(status='pass',conditions=len(results),complete_comparison=len(results)==48,new_actual_targets=sum(s['actual_targets'] for s in results if s['reward_id']=='R_abs'),cached_actual_targets=sum(s['actual_targets'] for s in results if s['reward_id']=='R_band'),frozen_checkpoint_evaluations=len(checks),queries=dict(rs.QUERY_COUNTS-q0),forward_counts=dict(rs.FORWARDS-f0),seconds=time.perf_counter()-tick,evaluation_seconds=eval_seconds,protected_files=len(rs.read(out/'protected_sha256.json')),changed_protected=changed)
    rs.write(out/'validation.json',result);print(result,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);args=p.parse_args()
    with rs.count_forwards():validate(args.run)
if __name__=='__main__':main()
