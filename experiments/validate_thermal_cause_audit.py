"""Validate saved cause-audit evidence without model inference or gradient work."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def file_sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()


def validate(out):
    tick=time.perf_counter();out=Path(out)
    load=lambda name:pd.read_csv(out/(name+'.csv'))
    ledger=json.loads((out/'query_compute_ledger.json').read_text())
    assert ledger['status']=='complete' and ledger['completed_actual_snapshots']==144
    assert ledger['worker_seconds']<=1200 and ledger['diagnostic_clone_Adam_steps']<=1000 and ledger['diagnostic_oracle_step_queries']<=200000
    assert ledger['diagnostic_clone_Adam_steps']==len(load('clone_interventions'))==768
    assert ledger['original_global_RNG_unchanged'] and not ledger['changed_input_paths']
    for key in ('production_policy_gradients','production_WM_gradients','source_collection','WM_pretraining','new_policy_training_trajectories','new_seed_training','source_queries','training_planning_queries','package_installations','push'):
        assert ledger[key]==0
    line=load('snapshot_lineage');assert len(line)==144 and set(line.grade)=={'actual'}
    assert (line.requested==line.step).all() and set(line.seed)=={20261028,20261029,20261030}
    assert line.groupby(['response','arm','seed']).size().eq(6).all()
    checks=load('H0_checks');assert len(checks)==288 and checks.passed.all()
    oracle=load('oracle_factual_validation');assert oracle.passed.all()
    assert oracle.state_max_abs_error.max()<=6e-6 and oracle.reward_max_abs_error.max()<=6e-6
    targets=load('same_origin_targets')
    assert targets.filter(like='residual').abs().to_numpy().max()<1e-10
    for name in ('reward','bootstrap'):
        np.testing.assert_allclose(targets['model_'+name]+targets['feedback_'+name]+targets['behavior_'+name],targets['M10_'+name]-targets['F10_'+name],atol=1e-10)
    np.testing.assert_allclose(targets.model+targets.feedback+targets.behavior,targets.Y_M10-targets.Y_F10,atol=1e-10)
    np.testing.assert_allclose(targets.one_model+targets.horizon+targets.behavior,targets.Y_M1-targets.Y_F10,atol=1e-10)
    assert (targets.feedback_action_mismatch>=0).all()
    clones=load('clone_interventions');aa=clones[clones.branch=='A_combined']
    assert len(aa)==144 and aa.actual_A_parameter_max_error.max()<=2e-7 and aa.actual_A_optimizer_max_error.max()<=2e-6
    historical_run=Path(json.loads((out/'manifest.json').read_text())['run'])
    statuses=json.loads((historical_run/'run_status.json').read_text())
    for s in statuses:
        z=aa[(aa.response==s['response'])&(aa.arm==s['arm'])&(aa.seed==s['seed'])]
        if z.empty:continue
        old=pd.read_csv(Path(s['folder'])/'Q_updates.csv.gz')
        joined=z.merge(old[['step','real_loss','plan_loss']],on='step',suffixes=('_clone','_logged'),validate='one_to_one')
        np.testing.assert_allclose(joined.real_loss_clone,joined.real_loss_logged,atol=1e-7,rtol=1e-7)
        np.testing.assert_allclose(joined.plan_loss_clone,joined.plan_loss_logged,atol=1e-7,rtol=1e-7)
    assert (clones.Adam_step_after==clones.Adam_step_before+1).all()
    assert len(clones[clones.branch=='F_oracle_same_actions'])==144
    assert clones.loc[clones.branch=='F_oracle_same_actions','oracle_scope'].str.startswith('entire actual planning batch').all()
    assert clones[clones.branch=='D_real1'].real_n.eq(10).all() and clones[clones.branch=='E_planning1'].planning_horizon.eq(10).all()
    assert load('clone_noninterference')[['original_trace_unchanged','clones_reset_from_identical_pre_state','source_optimizer_unchanged']].all().all()
    per_row_loss_max_error=None
    if (out/'branch_sample_terms.csv').exists():
        terms=load('branch_sample_terms')
        assert len(terms)==79872 and terms.groupby(['response','arm','seed','step','branch','role']).size().eq(64).all()
        selected=np.where(terms.action==1,terms.Q_ON,terms.Q_OFF)
        np.testing.assert_allclose(terms.target-selected,terms.TD_error,atol=2e-6)
        abs_td=abs(terms.TD_error)
        terms['loss']=np.where(abs_td<1,.5*abs_td**2,abs_td-.5)
        keys=['response','arm','seed','step','branch']
        loss=terms.groupby(keys+['role']).loss.mean().groupby(keys).sum().reset_index()
        joined=loss.merge(clones[keys+['loss_sum']],on=keys,validate='one_to_one')
        per_row_loss_max_error=float(abs(joined.loss-joined.loss_sum).max())
        np.testing.assert_allclose(joined.loss,joined.loss_sum,atol=3e-5,rtol=2e-6)
    gaps=load('probe_gap_changes');assert len(gaps)==len(clones)*32
    np.testing.assert_allclose(gaps.gap_delta,gaps.gap_after-gaps.gap_before,atol=1e-6)
    reconstructed=(gaps.Q_ON_after-gaps.Q_OFF_after)-(gaps.Q_ON_before-gaps.Q_OFF_before)
    # Historical inference is float32; CSV scalar formatting independently rounds
    # both large Q values before subtraction. Bound that cancellation explicitly.
    rounding_bound=4*np.finfo(np.float32).eps*(gaps[['Q_ON_after','Q_OFF_after','Q_ON_before','Q_OFF_before']].abs().sum(axis=1)+1)
    assert (abs(gaps.gap_delta-reconstructed)<=rounding_bound).all()
    assert load('common_probes').groupby('response').size().eq(32).all()
    pulses=load('physical_pulse');assert len(pulses)==80 and set(pulses.horizon)=={1,3,10,30,100}
    assert pulses.continuation.str.startswith('fixed OFF').all()
    inventory=load('evidence_inventory');changed=[]
    for r in inventory.itertuples():
        if r.grade!='unavailable' and file_sha(r.path)!=r.sha256:changed.append(r.path)
    assert not changed
    source=ROOT/'notebooks/benchmarks/thermal_cause_audit_eli5.ipynb'
    notebook_pass=None
    if source.exists():
        nb=json.loads(source.read_text());notebook_pass=True
        for c in nb['cells']:
            if c['cell_type']!='code':continue
            assert c['execution_count'] is None and not c['outputs']
            tree=ast.parse(''.join(c['source']))
            imports=[x for x in ast.walk(tree) if isinstance(x,(ast.Import,ast.ImportFrom))]
            for node in imports:
                modules=[node.module or ''] if isinstance(node,ast.ImportFrom) else [n.name for n in node.names]
                assert all(not m.startswith(('torch','experiments.thermal_response','joblib','gym')) for m in modules)
            for node in ast.walk(tree):
                if isinstance(node,ast.Call):
                    assert getattr(node.func,'attr',getattr(node.func,'id','')) not in {'predict','load_state_dict','backward','step','fit','train','make_learner','make_world','oracle'}
    result=dict(status='pass',seconds=time.perf_counter()-tick,actual_snapshots=144,actual_A_parameter_max_error=float(aa.actual_A_parameter_max_error.max()),
        actual_A_optimizer_max_error=float(aa.actual_A_optimizer_max_error.max()),oracle_factual_windows=len(oracle),
        oracle_max_state_error=float(oracle.state_max_abs_error.max()),oracle_max_reward_error=float(oracle.reward_max_abs_error.max()),
        decomposition_max_residual=float(targets.filter(like='residual').abs().to_numpy().max()),input_files_verified=int((inventory.grade!='unavailable').sum()),unavailable_resources=int((inventory.grade=='unavailable').sum()),changed_input_paths=changed,
        source_notebook_output_free=notebook_pass,validator_model_loads=0,validator_inference=0,validator_backward=0,validator_oracle_queries=0)
    result['per_branch_per_row_loss_max_error']=per_row_loss_max_error
    (out/'validation.json').write_text(json.dumps(result,indent=2));print(result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True,type=Path);validate(p.parse_args().run)
