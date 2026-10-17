"""Complete per-branch target/TD tables; no additional backward or Adam steps.

The initial worker retained aggregate F effects but not its per-row oracle
targets. This phase explicitly accounts the repeated diagnostic queries needed
to expose those values, under the same cumulative query and worker caps.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd

from . import thermal_response as core
from . import thermal_response_run as base
from .thermal_cause_audit import Audit,TIMES,ARMS,band,batch_arrays,save_json


def complete(out):
    core.configure();out=Path(out).resolve()
    if (out/'branch_sample_terms.csv').exists():
        raise FileExistsError('per-row terms already generated; do not repeat diagnostic cost')
    ledger=json.loads((out/'query_compute_ledger.json').read_text())
    assert ledger['status']=='complete'
    a=Audit(out,1200-ledger['worker_seconds'])
    a.cost['diagnostic_oracle_step_queries']=ledger['diagnostic_oracle_step_queries']
    old_queries=ledger['diagnostic_oracle_step_queries']
    rng=core.tensor_sha(dict(numpy=np.random.get_state(),torch=core.torch.get_rng_state()))
    run=Path(json.loads((out/'manifest.json').read_text())['run'])
    statuses=json.loads((run/'run_status.json').read_text());cfg=core.read(base.CONFIG)
    rows=[];norms=[]
    for s in statuses:
        if s['arm'] not in ARMS:continue
        folder=Path(s['folder']);factual=pd.read_csv(folder/'interactions.csv.gz')
        traces=joblib.load(folder/'actual_batch_QA.joblib')
        for tr in traces:
            if tr['step'] not in TIMES:continue
            a.check();q=core.make_learner(s['seed'],cfg)
            q.online_model.load_state_dict(tr['Q_before']);q.target_model.load_state_dict(tr['target_weights'])
            rb,pb=batch_arrays(tr['real_batch']),batch_arrays(tr['planning_batch'])
            rv=a.qv(q.online_model,tr['real']['observation']).numpy();pv=a.qv(q.online_model,tr['plan']['observation']).numpy()
            reward_sum=lambda b:np.array([np.dot(.99**np.arange(int(m)),b['reward'][i,:int(m)]) for i,m in enumerate(b['horizon'])])
            rreward=reward_sum(rb);preward=reward_sum(pb)
            rtargets=np.asarray(tr['real']['target']);ptargets=np.asarray(tr['plan']['target'])
            targets={'real':(rtargets,rreward,rb['horizon']),'plan':(ptargets,preward,pb['horizon'])}
            if s['real_n']==10:
                target=rb['reward'][:,0]+.99*a.bootstrap(q,rb['next_observation'][:,0])
                targets['real1']=(target,rb['reward'][:,0],np.ones(64,int))
            if s['planning_horizon']==10:
                target=pb['reward'][:,0]+.99*a.bootstrap(q,pb['next_observation'][:,0])
                targets['plan1']=(target,pb['reward'][:,0],np.ones(64,int))
            ends=[];oreward=[]
            for i,origin in enumerate(tr['planning']['origin_ids']):
                m=int(pb['horizon'][i]);ns,rr,_=a.oracle(s['response'],pb['observation'][i,0],actions=pb['action'][i,:m],minute=int(factual.minute.iloc[origin]))
                ends.append(ns[-1]);oreward.append(float(np.dot(.99**np.arange(m),rr)))
            oboot=.99**pb['horizon']*a.bootstrap(q,np.asarray(ends))
            otarget=np.asarray(np.asarray(oreward)+oboot,np.float32)
            targets['oracle']=(otarget,np.asarray(oreward),pb['horizon'])
            specs=[('A_combined','real','plan'),('B_real_only','real',None),('C_planning_only',None,'plan'),('F_oracle_same_actions','real','oracle')]
            if s['real_n']==10:specs.append(('D_real1','real1','plan'))
            if s['planning_horizon']==10:specs.append(('E_planning1','real','plan1'))
            if tr['step'] in (512,1000):specs.append(('A_fresh_Adam','real','plan'))
            identity={k:s[k] for k in ('seed','response','arm','real_n','planning_horizon')};identity['step']=tr['step']
            rg=np.asarray(tr['real_gradient']);pg=np.asarray(tr['total_gradient'])-rg
            norms.append(identity|dict(real_gradient_norm=float(np.linalg.norm(rg)),planning_gradient_norm=float(np.linalg.norm(pg)),combined_gradient_norm=float(np.linalg.norm(tr['total_gradient']))))
            for branch,rkey,pkey in specs:
                for role,key in [('real',rkey),('plan',pkey)]:
                    if key is None:continue
                    d=tr[role];values=rv if role=='real' else pv
                    ts,rs,hs=targets[key]
                    ids=tr['real_ids'] if role=='real' else tr['planning']['origin_ids']
                    for i,x in enumerate(d['observation']):
                        action=int(d['action'][i]);pred=float(values[i,action]);td=float(ts[i]-pred)
                        rows.append(identity|dict(branch=branch,role=role,row=i,origin_id=int(ids[i]),target_variant=key,action=action,
                            Ti=x[0],Tb=x[1],sin=x[2],cos=x[3],band=band(x[0]),horizon=int(hs[i]),reward_sum=float(rs[i]),
                            bootstrap=float(ts[i]-rs[i]),target=float(ts[i]),TD_error=td,linear_SmoothL1=abs(td)>1,Q_OFF=float(values[i,0]),Q_ON=float(values[i,1]),
                            age=tr['step']-1-int(ids[i]),minute=int(factual.minute.iloc[ids[i]])))
        print(f'TERMS {s["response"]} {s["arm"]} {s["seed"]} oracle cumulative={a.cost["diagnostic_oracle_step_queries"]}',flush=True)
    assert rng==core.tensor_sha(dict(numpy=np.random.get_state(),torch=core.torch.get_rng_state()))
    frame=pd.DataFrame(rows);frame.to_csv(out/'branch_sample_terms.csv',index=False)
    frame.groupby(['response','arm','seed','step','branch','role','action','band']).agg(rows=('row','size'),reward_sum=('reward_sum','mean'),bootstrap=('bootstrap','mean'),target=('target','mean'),TD_error=('TD_error','mean'),linear_fraction=('linear_SmoothL1','mean'),Q_OFF=('Q_OFF','mean'),Q_ON=('Q_ON','mean'),age=('age','mean')).reset_index().to_csv(out/'branch_action_state_terms.csv',index=False)
    pd.DataFrame(norms).to_csv(out/'actual_gradient_norms.csv',index=False)
    seconds=time.perf_counter()-a.tick
    ledger['primary_worker_seconds']=ledger['worker_seconds'];ledger['terms_worker_seconds']=seconds;ledger['worker_seconds']+=seconds
    for k in ('Q_forward_calls','Q_forward_rows'):
        ledger[k]+=a.cost[k]
    ledger['terms_repeated_oracle_queries']=a.cost['diagnostic_oracle_step_queries']-old_queries
    ledger['diagnostic_oracle_step_queries']=a.cost['diagnostic_oracle_step_queries']
    ledger['terms_rows']=len(frame);ledger['terms_additional_backward']=0;ledger['terms_additional_Adam']=0
    assert ledger['worker_seconds']<1200 and ledger['diagnostic_oracle_step_queries']<=200000
    save_json(out/'query_compute_ledger.json',ledger)
    save_json(out/'branch_terms_receipt.json',dict(status='pass',seconds=seconds,rows=len(frame),repeated_oracle_queries=ledger['terms_repeated_oracle_queries'],
        reason='initial worker did not retain F per-row oracle targets; repeated diagnostic-only queries explicitly counted',clone_Adam=0,backward=0,global_RNG_unchanged=True))
    print(ledger)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True,type=Path);complete(p.parse_args().run)
