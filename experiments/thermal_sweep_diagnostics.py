"""Evaluation-only historical batch summaries and multi-step WM predictions.

This is separate from the saved-results-only report/notebook. It never fits a
model, changes selection or inserts the probe into replay.
"""
import argparse
from collections import Counter
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
import torch
from .thermal_response import *
from .thermal_sweep import file_sha,batch_diagnostics
from . import thermal_response_run as base


def rollout_origins(data):
    origins=[];length=30
    for i in np.flatnonzero(data['timestep']%10==0):
        if i+length>len(data['action']):continue
        z=slice(i,i+length)
        if len(set(data['episode'][z]))!=1:continue
        if not np.array_equal(data['timestep'][z],np.arange(data['timestep'][i],data['timestep'][i]+length)):continue
        if data['terminated'][i:i+length-1].any() or data['truncated'][i:i+length-1].any():continue
        origins.append(int(i))
    return np.array(origins,np.int64)


def predict_rollout(wm,data,origins,hs=(1,3,5,10,20,30)):
    assert len(origins)>0
    index=origins[:,None]+np.arange(30)[None,:];truth=data['next_observation'][index];reward=data['reward'][index];actions=data['action'][index]
    one=[];one_r=[];free=[];free_r=[];x=data['observation'][origins].copy()
    with torch.no_grad():
        for k in range(30):
            tf=wm.predict(data['observation'][index[:,k]],actions[:,k]);fr=wm.predict(x,actions[:,k])
            one.append(tf.next_observation.numpy().copy());one_r.append(tf.reward.numpy().copy())
            x=fr.next_observation.numpy().copy();free.append(x);free_r.append(fr.reward.numpy().copy())
    one=np.stack(one,axis=1);one_r=np.stack(one_r,axis=1);free=np.stack(free,axis=1);free_r=np.stack(free_r,axis=1)
    rows=[]
    for h in hs:
        for mode,pred,rr in [('teacher_forced',one,one_r),('free_running',free,free_r)]:
            for j,name in enumerate(['Ti','Tb']):
                rows.append(dict(horizon=h,mode=mode,target=name,origins=len(origins),trajectory_MAE=float(np.abs(pred[:,:h,j]-truth[:,:h,j]).mean()),endpoint_MAE=float(np.abs(pred[:,h-1,j]-truth[:,h-1,j]).mean()),reward_MAE=float(np.abs(rr[:,:h]-reward[:,:h]).mean()),nonfinite_rows=int((~np.isfinite(pred[:,:h])).any(-1).sum()),ON_action_rows=int(actions[:,:h].sum()),OFF_action_rows=int((actions[:,:h]==0).sum())))
    return rows,dict(forward_calls=60,forward_rows=len(origins)*60,environment_queries=0,optimizer_steps=0,fit_rows=0)


def diagnose(out):
    configure();out=Path(out).resolve();tick=time.perf_counter();q0=QUERY_COUNTS.copy();cfg=read(out/'config.json');seed=cfg['confirmation_seeds'][0];selection=read(out/'selection_frozen.json');selection_sha=file_sha(out/'selection_frozen.json');rows=[];cost=Counter();provenance=[];cached=[]
    for response in RESPONSES:
        f=base.source_folder(out/'confirmation',seed,response);data=dict(np.load(f/'target_probe.npz'));origins=rollout_origins(data)
        pd.DataFrame(dict(origin=origins,episode=data['episode'][origins],minute=data['timestep'][origins])).to_csv(out/f'rollout_origins_{response}.csv',index=False)
        initial=torch.load(f/'WM_pretrained.pt',weights_only=True)['weights'];final=torch.load(f/'D/checkpoint_final.pt',weights_only=True)['wm']
        for label,weights in [('WM0',initial),('D_final',final)]:
            wm=make_world(seed,read(f/'transform.json')['delta_scale']);wm.load_state_dict(weights);before=tensor_sha(wm.state_dict())
            rr,cc=predict_rollout(wm,data,origins)
            assert before==tensor_sha(wm.state_dict())
            for r in rr:r.update(seed=seed,response=response,model=label)
            rows+=rr;cost.update(cc)
            provenance.append(dict(seed=seed,response=response,model=label,WM_SHA=before,probe_path=str(f/'target_probe.npz'),probe_sha256=file_sha(f/'target_probe.npz'),origin_count=len(origins),trajectory='existing continuous factual random/threshold target probe; no new collection'))
    # These are summaries of the recorded historical actual batches, not fabricated
    # traces at checkpoints that were not captured by the original runner.
    for s in read(out/'run_status.json'):
        if s['origin']!='cached':continue
        f=Path(s['folder']);interactions=pd.read_csv(f/'interactions.csv.gz',usecols=['minute']);traces=joblib.load(f/'actual_batch_QA.joblib')
        for trace in traces:
            r=ThermalReplay(20000);r.total=trace['step'];r.last_boundary=(r.total//240)*240-1
            ids=np.arange(max(0,r.total-r.capacity),r.total);r.minute[ids%r.capacity]=interactions.minute.to_numpy()[ids]
            d=batch_diagnostics(trace,trace['real_batch'],trace['real_ids'],r,s['n'],.99,trace['step'])
            d.update(seed=s['seed'],response=s['response'],kind=s['kind'],coverage='cached historical recorded actual batch only; other times NA')
            cached.append(d)
    pd.DataFrame(rows).to_csv(out/'WM_rollout_diagnostics.csv',index=False);pd.DataFrame(cached).to_csv(out/'cached_batch_diagnostics.csv',index=False)
    write(out/'diagnostics_provenance.json',dict(provenance=provenance,cost=dict(cost),selection_sha256=selection_sha,unchanged_selection=file_sha(out/'selection_frozen.json')==selection_sha,environment_queries=dict(QUERY_COUNTS-q0),wall_seconds=time.perf_counter()-tick,action_rank_accuracy=None,action_rank_reason='no paired same-state both-action counterfactual ground truth in factual probe',no_long_planning_policy_comparison=True,training_modified=False))
    print(dict(status='complete',rollout_rows=len(rows),cost=dict(cost)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();diagnose(a.run)
