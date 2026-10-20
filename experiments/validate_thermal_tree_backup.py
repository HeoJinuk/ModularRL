"""Independent saved-batch/Adam, factual data and frozen-policy validation."""
import argparse,time
from unittest.mock import patch
from pathlib import Path
from collections import Counter
import joblib
import numpy as np
import pandas as pd
import torch
from . import thermal_tree_backup as tb
from .validate_thermal_response import qa_check


def _validate(out,forward_counts):
    tb.configure();out=Path(out);tick=time.perf_counter();start=tb.QUERY_COUNTS.copy();cfg=tb.read(tb.base.CONFIG);m=tb.read(out/'manifest_frozen.json')
    assert tb.file_sha(out/'manifest_frozen.json')==tb.read(out/'manifest_sha256.json')['sha256']
    assert all(tb.file_sha(tb.ROOT/p)==h for p,h in m['source_sha256'].items())
    results=[];examples=[];trajectories=[];checks=[];q=tb.make_learner(0,cfg);model_rows=Counter();eval_seconds=0
    for s in tb.read(out/'run_status.json'):
        if s['status'] not in ['complete','cached_complete']:continue
        f=Path(s['folder']);new=s['origin']=='new';init=tb.read(f/'initialization.json');sf=f.parent
        q0=torch.load(sf/'Q_initial.pt',weights_only=True);w0=torch.load(sf/'WM_pretrained.pt',weights_only=True)['weights']
        assert init['Q_sha']==init['target_sha']==tb.tensor_sha(q0['online']) and init['Q_optimizer_empty'] and init['WM_optimizer_empty'] and init['replay_empty']
        assert init['WM_sha']==tb.tensor_sha(w0)
        rows=pd.read_csv(f/'interactions.csv.gz');steps=s['step'];updates=pd.read_csv(f/'Q_updates.csv.gz');wmupdates=pd.read_csv(f/'WM_updates.csv.gz')
        assert len(rows)==steps and updates.step.tolist()==list(range(512,steps+1,4)) and wmupdates.step.tolist()==list(range(128,steps+1,4))
        assert updates.optimizer_step.tolist()==list(range(1,len(updates)+1))
        assert wmupdates.optimizer_step.tolist()==list(range(1,len(wmupdates)+1))
        assert s['counts']['Q_Adam']==len(updates) and s['counts']['WM_gradients']==len(wmupdates)
        assert s['counts']['imagined_transitions']==64*len(updates) and s['counts']['planning_backward']==len(updates)
        assert not rows.terminated.any() and rows.truncated.eq(rows.minute.eq(239)).all()
        np.testing.assert_allclose(rows.epsilon,1-.95*np.minimum(1.,(rows.step.to_numpy()-1)/12000),atol=1e-14,rtol=0)
        obs=rows[['Ti','Tb','sin','cos']].to_numpy(np.float32);nxt=rows[['next_Ti','next_Tb','next_sin','next_cos']].to_numpy(np.float32)
        ongoing=~rows.truncated.to_numpy()[:-1];np.testing.assert_array_equal(obs[1:][ongoing],nxt[:-1][ongoing])
        assert rows.episode.eq((rows.step-1)//240).all()
        _,_,ad,bd=tb.matrices(tb.RESPONSES[s['response']],1.2)
        np.testing.assert_allclose(nxt[:,:2],obs[:,:2]@ad.T+np.stack([rows.action,15+2*obs[:,2]],1)@bd.T,atol=4e-6,rtol=1e-7)
        np.testing.assert_allclose(rows.reward,-np.maximum(np.maximum(21.5-nxt[:,0],nxt[:,0]-22.5),0),atol=2e-6,rtol=1e-6)
        traces=joblib.load(f/'actual_batch_QA.joblib');validation=[]
        for trace in traces:
            validation.append(tb.validate_trace(trace,cfg) if new else qa_check(trace,cfg))
            b=trace['real_batch'];seq=isinstance(b,tb.SequenceBatch)
            for i,idx in enumerate(trace['real_ids']):
                h=int(b.horizon[i]) if seq else 1;truth=rows.iloc[idx:idx+h];assert truth.episode.nunique()==1
                assert h==min(10,240-int(truth.minute.iloc[0])) if seq else h==1
                if seq:
                    np.testing.assert_array_equal(b.observation[i,:h],obs[idx:idx+h]);np.testing.assert_array_equal(b.next_observation[i,:h],nxt[idx:idx+h]);np.testing.assert_array_equal(b.action[i,:h],rows.action.to_numpy()[idx:idx+h])
                    np.testing.assert_allclose(b.reward[i,:h],truth.reward,atol=1e-6)
                # C/B use identical nominal eligibility: no unobserved suffix.
                assert idx<=max(trace['step']-10,(trace['step']//240)*240-1) if seq else idx<trace['step']
            p=trace['planning'];wm=tb.make_world(0,tb.read(sf/'transform.json')['delta_scale']);wm.load_state_dict(p['WM_weights'])
            pb=trace['planning_batch'];pids=p['origin_ids'];np.testing.assert_array_equal(pb.observation,obs[pids]);np.testing.assert_array_equal(pb.action,rows.action.to_numpy()[pids])
            with torch.no_grad():raw=wm.predict(pb.observation,pb.action)
            torch.testing.assert_close(raw.next_observation,pb.next_observation,atol=0,rtol=0);torch.testing.assert_close(raw.reward,pb.reward,atol=0,rtol=0)
            assert not pb.terminated.any() and not pb.next_observation.requires_grad and not pb.reward.requires_grad
            model_rows['WM_validation_rows']+=len(pids)
            if new:
                d=trace['real'];np.testing.assert_allclose(d['target'],d['reward_prefix']+d['bootstrap'],atol=3e-5,rtol=3e-6)
                if trace['step'] in [512,30000,60000]:
                    for cut in [True,False]:
                        candidates=np.flatnonzero((d['ell']<d['m'])==cut)
                        if not len(candidates):continue
                        i=int(candidates[0]);idx=int(trace['real_ids'][i]);h=int(d['m'][i]);ell=int(d['ell'][i])
                        examples.append(dict(seed=s['seed'],response=s['response'],update=trace['step'],origin=idx,m=h,ell=ell,TB=float(d['target'][i]),uncorrected=float(d['uncorrected'][i]),reward_prefix=float(d['reward_prefix'][i]),bootstrap=float(d['bootstrap'][i]),steps=[dict(relative=j,action=int(b.action[i,j]),reward=float(b.reward[i,j]),used=j<ell,current_greedy_at_state=None if j==0 else int(d['greedy'][i,j-1]),collected_random_branch=bool(rows.random_branch.iloc[idx+j]),collected_greedy_action=int(rows.greedy_action.iloc[idx+j])) for j in range(h)]))
        cp=torch.load(f/'checkpoint_final.pt',weights_only=True)
        assert cp['counts']==s['counts'];assert tb.tensor_sha(cp['wm'])!=tb.tensor_sha(w0)
        assert cp['wm']['_extra_state']['training_steps']==w0['_extra_state']['training_steps']+len(wmupdates)
        assert all(int(v['step'])==len(updates) for v in cp['optimizer']['state'].values())
        if new:
            context=joblib.load(f/'resume.joblib');replay=context['replay'];assert replay.total==steps and replay.capacity==20000
            ids=np.arange(max(0,steps-replay.capacity),steps);slots=ids%replay.capacity
            for saved,truth in [('obs',obs),('nxt',nxt),('action',rows.action.to_numpy()),('reward',rows.reward.to_numpy(np.float32)),('term',rows.terminated.to_numpy()),('trunc',rows.truncated.to_numpy()),('episode',rows.episode.to_numpy())]:np.testing.assert_array_equal(getattr(replay,saved)[slots],truth[ids])
            assert not replay.phase[slots].any()
            assert tb.tensor_sha(context['learner'].online_model.state_dict())==tb.tensor_sha(cp['online'])
            assert tb.tensor_sha(context['wm'].state_dict())==tb.tensor_sha(cp['wm'])
        parameter_delta=float(sum((cp['wm'][name]-w0[name]).double().square().sum() for name in cp['wm'] if isinstance(cp['wm'][name],torch.Tensor) and name!='delta_scale').sqrt())
        torch.testing.assert_close(cp['wm']['delta_scale'],w0['delta_scale'],atol=0,rtol=0)
        evaluation=pd.read_csv(f/'evaluation.csv' if new else s['evaluation_file'])
        eval_at=[t for t in tb.DENSE if t<=steps] if new else [60000]
        for t in eval_at:
            cpfile=f/f'checkpoint_{t}.pt';weights=torch.load(cpfile,weights_only=True);q.online_model.load_state_dict(weights['online']);before=tb.tensor_sha(q.online_model.state_dict());torch_state=torch.get_rng_state().clone();et=time.perf_counter()
            repeated,curves=tb.evaluate(q.online_model,s['response'],m['config']['evaluation_seeds'],role='frozen_checkpoint_validator',curves=t==60000)
            eval_seconds+=time.perf_counter()-et
            assert before==tb.tensor_sha(q.online_model.state_dict()) and torch.equal(torch_state,torch.get_rng_state())
            original=evaluation[evaluation.step.eq(t)].sort_values('eval_seed');re=pd.DataFrame(repeated).sort_values('eval_seed')
            assert original.actions_sha256.tolist()==re.actions_sha256.tolist()
            for key in ['return_sum','reward_per_minute','band_fraction','Ti_MAE','ON_minutes','max_consecutive_ON']:np.testing.assert_allclose(original[key],re[key],atol=1e-10,rtol=1e-12)
            checks.append(dict(seed=s['seed'],response=s['response'],arm=s['arm'],step=t,checkpoint_sha256=tb.file_sha(cpfile),status='pass'))
            for row in curves:row.update(seed=s['seed'],response=s['response'],arm=s['arm'])
            trajectories.extend(curves)
        results.append(dict(seed=s['seed'],response=s['response'],arm=s['arm'],status='pass',actual_batch_checks=len(traces),actual_target_rows=sum(len(t['real_ids']) for t in traces),max_target_error=max([v.get('max_target_error',0) for v in validation]),WM_weight_change_L2=parameter_delta,Q_Adam=len(updates),WM_Adam=len(wmupdates),planning_env_queries=0,source_pretrain_new=0))
    protected=tb.read(out/'protected_sha256.json');changed=[p for p,h in protected.items() if tb.file_sha(p)!=h]
    assert not changed,changed
    pd.DataFrame(results).to_csv(out/'actual_run_validation.csv',index=False);pd.DataFrame(checks).to_csv(out/'frozen_checkpoint_validation.csv',index=False);pd.DataFrame(trajectories).to_csv(out/'final_trajectories.csv.gz',index=False);tb.write(out/'actual_target_examples.json',examples)
    result=dict(status='pass',conditions=len(results),independent_actual_batch_targets=sum(r['actual_target_rows'] for r in results if r['arm']=='C'),frozen_checkpoint_evaluations=len(checks),queries=dict(tb.QUERY_COUNTS-start),model_validation_rows=dict(model_rows),forward_counts=dict(forward_counts),seconds=time.perf_counter()-tick,evaluation_seconds=eval_seconds,protected_files=len(protected),changed_protected=changed,complete_comparison=len(results)==18)
    tb.write(out/'validation.json',result);print(result,flush=True);return result


def validate(out):
    counts=Counter();original_Q=tb.Model.forward;original_WM=tb.ThermalWorldModel.predict
    def counted_Q(self,observation,*args,**kwargs):
        shape=np.shape(observation);counts['Q_forward_calls']+=1;counts['Q_forward_rows']+=1 if len(shape)==1 else shape[0]
        return original_Q(self,observation,*args,**kwargs)
    def counted_WM(self,observation,*args,**kwargs):
        shape=np.shape(observation);counts['WM_predict_calls']+=1;counts['WM_predict_rows']+=1 if len(shape)==1 else shape[0]
        return original_WM(self,observation,*args,**kwargs)
    with patch.object(tb.Model,'forward',counted_Q),patch.object(tb.ThermalWorldModel,'predict',counted_WM):
        return _validate(out,counts)


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);args=p.parse_args();validate(args.run)
if __name__=='__main__':main()
