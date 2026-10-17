"""Evaluation-only factual-action WM rollouts, separate from greedy counterfactuals."""
import argparse
from collections import Counter
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from .thermal_response import *
from .thermal_planning import PRIOR,file_sha
from .thermal_sweep_diagnostics import rollout_origins,predict_rollout
from .thermal_sweep import stats
import joblib
from . import thermal_response_run as base


def diagnose(out):
    configure();out=Path(out);tick=time.perf_counter();q0=QUERY_COUNTS.copy();seed=read(out/'config.json')['seeds'][0];statuses=read(out/'run_status.json');rows=[];provenance=[];cost=Counter()
    for response in ['long','short']:
        source=base.source_folder(out/'training',seed,response);data=dict(np.load(source/'target_probe.npz'));origins=rollout_origins(data)
        pd.DataFrame(dict(origin=origins,episode=data['episode'][origins],minute=data['timestep'][origins])).to_csv(out/f'factual_rollout_origins_{response}.csv',index=False)
        paths=[('WM0',0,source/'WM_pretrained.pt','weights')]
        for arm in ['R1P1','R10P1','R1P10','R10P10']:
            s=next(x for x in statuses if (x['seed'],x['response'],x['arm'])==(seed,response,arm))
            for step in [500,1000,2000,4000,6000,15000,60000]:
                f=Path(s['folder'])/f'checkpoint_{step}.pt'
                if f.exists():paths.append((arm,step,f,'wm'))
        for arm,step,file,key in paths:
            wm=make_world(seed,read(source/'transform.json')['delta_scale']);weights=torch.load(file,weights_only=True)[key];wm.load_state_dict(weights);before=tensor_sha(wm.state_dict())
            rr,cc=predict_rollout(wm,data,origins);assert before==tensor_sha(wm.state_dict())
            for r in rr:r.update(seed=seed,response=response,arm=arm,checkpoint=step)
            rows+=rr;cost.update(cc);provenance.append(dict(seed=seed,response=response,arm=arm,checkpoint=step,path=str(file),sha256=file_sha(file),probe_sha256=file_sha(source/'target_probe.npz'),origins=len(origins),WM_SHA=before))
    # Reconstruct action gaps only from the actually recorded pre-update snapshot.
    # This is new diagnostic inference, explicitly outside the saved-only renderer.
    action_rows=[]
    for item in statuses:
        file=Path(item['folder'])/'actual_batch_QA.joblib'
        if not file.exists():continue
        q=make_learner(item['seed'],read(base.CONFIG))
        for trace in joblib.load(file):
            q.online_model.load_state_dict(trace['Q_before'])
            for branch in ['real','plan']:
                d=trace.get(branch)
                if d is None:continue
                with torch.no_grad():values=q.online_model(torch.as_tensor(d['observation'])).values.q[0].numpy()
                cost['action_diagnostic_Q_forward_calls']+=1;cost['action_diagnostic_Q_forward_rows']+=len(values)
                action=d['action'];m=d['horizon'];reward=d['reward'];reward=reward[:,None] if reward.ndim==1 else reward
                discounted=(reward*.99**np.arange(reward.shape[1])[None,:]).sum(1)
                terminal=d['terminated'];terminal=terminal if terminal.ndim==1 else terminal[np.arange(len(m)),m-1]
                boot=np.where(terminal,0,.99**m*d['next_value'])
                logged=values[np.arange(len(m)),action];other=values[np.arange(len(m)),1-action]
                np.testing.assert_allclose(logged,d['prediction'],atol=0,rtol=0)
                for a in [-1,0,1]:
                    use=np.ones(len(m),bool) if a==-1 else action==a
                    if not use.any():continue
                    r=dict(seed=item['seed'],response=item['response'],arm=item['arm'],real_n=item['real_n'],planning_horizon=item['planning_horizon'],origin=item['origin'],step=trace['step'],branch=branch,first_action=a,rows=int(use.sum()),coverage='actual recorded pre-update snapshot only; no absent historical trace imputed')
                    for name,value in [('reward_term',discounted),('bootstrap_term',boot),('target',d['target']),('TD_error',d['target']-d['prediction']),('Q_selected',logged),('Q_gap_abs',np.abs(logged-other)),('Q_logged_minus_other',logged-other)]:r.update(stats(value[use],name))
                    action_rows.append(r)
    pd.DataFrame(action_rows).to_csv(out/'batch_action_diagnostics.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'factual_WM_rollout_diagnostics.csv',index=False)
    write(out/'diagnostics_provenance.json',dict(status='pass',provenance=provenance,cost=dict(cost),wall_seconds=time.perf_counter()-tick,environment_queries=dict(QUERY_COUNTS-q0),fit_rows=0,greedy_counterfactual_accuracy=None,reason='true futures do not exist for model-greedy counterfactual paths; only stored factual action sequences evaluated',origin_scope='first reused learner seed, both responses, common30-complete origins all horizons',not_policy_comparison=True))
    print(dict(status='pass',model_snapshots=len(provenance),rows=len(rows),cost=dict(cost)),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True,type=Path);a=p.parse_args();diagnose(a.run)
