"""Reward routing, unchanged dynamics/WM, scalar targets and safe resume."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import joblib
import numpy as np
import pytest
import torch
from experiments import thermal_reward_sensitivity as rs
from test_thermal_tree_backup import toy

@pytest.mark.parametrize('rid,expected',[('R_band',[0,0,0,-.5]),('R_abs',[-.4,0,-.4,-1.])])
def test_native_reward_examples_boundaries_and_no_normalization(rid,expected):
    t=np.array([21.6,22.,22.4,23.]);np.testing.assert_allclose(rs.reward_value(t,rid),expected,atol=2e-15)
    np.testing.assert_allclose(rs.reward_value(torch.tensor(t),rid),expected,atol=2e-15)
    assert rs.reward_value(0.,rid)<-20 # Normalized0 must not mean native22C.
    np.testing.assert_allclose(rs.reward_value(np.array([21.5,22.5]),'R_band'),[0,0],atol=0)

@pytest.mark.parametrize('rid',['R_band','R_abs'])
def test_environment_post_action_native_and_WM_planning_routing(rid):
    rs.configure();old=rs.core.environment('long',role='reward_fixture');new=rs.environment('long',role='reward_fixture',reward_id=rid)
    old.reset(seed=33);new.reset(seed=33)
    for a in [0,1,1,0]:
        o,r,_,_,_=old.step(a);n,nr,_,_,info=new.step(a);np.testing.assert_array_equal(o,n)
        assert nr==rs.reward_value(new.unwrapped.state[0],rid)
        assert nr==rs.reward_value(info['native_next_Ti'],rid)
        if rid=='R_band':assert nr==r
    wm=rs.RewardWorldModel([1.,1.],rid)
    x=torch.tensor([[20.,22.,0.,1.]]);action=torch.tensor([0])
    with patch.object(wm,'standardized_delta',return_value=torch.tensor([[1.6,0.]])):
        p=wm.predict(x,action)
    torch.testing.assert_close(p.reward,rs.reward_value(p.next_observation[:,0],rid),atol=0,rtol=0)
    assert p.reward.item()==pytest.approx(-.4 if rid=='R_abs' else 0.,abs=2e-6)


def test_WM_dynamics_fit_ignores_source_rewards_and_matches_state_dict():
    rs.configure();wm=rs.make_world(4,[.1,.2]);initial=deepcopy(wm.state_dict());a=rs.RewardWorldModel([.1,.2],'R_band');b=rs.RewardWorldModel([.1,.2],'R_abs')
    a.load_state_dict(initial);b.load_state_dict(initial);oa=torch.optim.Adam(a.parameters(),lr=.001,foreach=False);ob=torch.optim.Adam(b.parameters(),lr=.001,foreach=False)
    x=torch.tensor([[20.,22.,0.,1.],[21.,23.,.5,.5]]);act=torch.tensor([0,1]);nxt=x+torch.tensor([[.01,.02,0,0],[.02,.03,0,0]])
    def batch(reward):return rs.TransitionBatch(x,act,torch.full((2,),reward),nxt,torch.zeros(2,dtype=torch.bool),torch.zeros(2,dtype=torch.bool))
    la=a.learn_delta(batch(-999.),oa);lb=b.learn_delta(batch(999.),ob)
    assert la==lb and rs.tensor_sha(a.state_dict())==rs.tensor_sha(b.state_dict()) and rs.tensor_sha(oa.state_dict())==rs.tensor_sha(ob.state_dict())
    assert not hasattr(a,'reward_head') and not hasattr(a,'termination_head')
    torch.testing.assert_close(a.delta_scale,initial['delta_scale'],atol=0,rtol=0)

@pytest.mark.parametrize('terminal,truncated',[(False,False),(True,False),(False,True)])
def test_all_real_reward_terms_scalar_reference_and_m1_endpoints(terminal,truncated):
    b,q=toy((0,0,0),terminal,truncated);b.reward[:]=rs.reward_value(b.next_observation[:,:,0],'R_abs');mu=torch.full_like(b.reward,.5,dtype=torch.float64)
    for arm in ['B','C','D']:
        expected=rs.scalar_target(b,q.online_model,q.target_model,.9,arm,mu)
        if arm=='B':actual=rs.NStepTargetGenerator(.9).generate(b.reward,torch.tensor([3.]),b.terminated,b.valid)
        elif arm=='C':actual,_=rs.tb.tree_target(q,b)
        else:actual,_=rs.qs.sigma_target(q,b,mu)
        np.testing.assert_allclose(actual,expected,atol=2e-5,rtol=2e-6)
    one,q=toy((1,),terminal,truncated);one.reward[:]=rs.reward_value(one.next_observation[:,:,0],'R_abs')
    expected=-21+(0 if terminal else .9*3)
    assert float(rs.tb.tree_target(q,one)[0][0])==pytest.approx(expected,abs=2e-6)
    assert float(rs.qs.sigma_target(q,one,torch.ones(1,1,dtype=torch.float64))[0][0])==pytest.approx(expected,abs=2e-6)


def test_common_evaluation_native_identity_and_legacy_band_compatibility():
    rs.configure();q=rs.make_learner(5,rs.read(rs.base.CONFIG));before=rs.tensor_sha(q.online_model.state_dict());rng=torch.get_rng_state().clone()
    a,_=rs.evaluate(q.online_model,'short',[980001],role='reward_fixture',reward_id='R_abs')
    assert a[0]['reward_per_minute']==pytest.approx(-a[0]['Ti_MAE'],abs=1e-12)
    b,_=rs.evaluate(q.online_model,'short',[980001],role='reward_fixture',reward_id='R_band')
    c,_=rs.core.evaluate(q.online_model,'short',[980001],role='reward_fixture')
    assert b[0]['actions_sha256']==c[0]['actions_sha256'] and b[0]['reward_per_minute']==c[0]['reward_per_minute']
    assert b[0]['observation32_Ti_MAE']==c[0]['Ti_MAE']
    assert before==rs.tensor_sha(q.online_model.state_dict()) and torch.equal(rng,torch.get_rng_state())

@pytest.mark.parametrize('arm',list('ABCD'))
def test_frozen_band_targets_gradients_and_reward_route_unchanged(arm):
    if not (rs.PRIOR/'run_status.json').exists():pytest.skip('local frozen integration cache unavailable')
    rs.configure();s=next(s for s in rs.read(rs.PRIOR/'run_status.json') if s['arm']==arm);trace=joblib.load(Path(s['folder'])/'actual_batch_QA.joblib')[0]
    assert rs.validate_trace(trace,rs.cell_config('R_band'),arm)['manual_Adam']
    p=trace['planning'];wm=rs.RewardWorldModel(rs.read(Path(s['folder']).parent/'transform.json')['delta_scale'],'R_band');wm.load_state_dict(p['WM_weights'])
    with patch.object(rs.ThermalEnv,'step',side_effect=AssertionError('planning oracle')):
        predicted=wm.predict(trace['planning_batch'].observation,trace['planning_batch'].action)
    torch.testing.assert_close(predicted.next_observation,trace['planning_batch'].next_observation,atol=0,rtol=0)
    torch.testing.assert_close(predicted.reward,trace['planning_batch'].reward,atol=0,rtol=0)


def test_cold_metadata_cross_reward_resume_rejected_and_resume_exact(tmp_path):
    rs.configure();cfg=rs.cell_config('R_abs');source=rs.base.source_folder(rs.PRIOR/'training',20261028,'long');seed=20390061
    if not (source/'WM_pretrained.pt').exists():pytest.skip('local frozen source unavailable')
    for name in ['whole','resumed']:rs.copy_source(rs.base.source_folder(tmp_path/name,seed,'long'),source)
    c=rs.make_context(tmp_path/'whole',seed,'long','D',cfg,'reward_fixture');assert len(c['replay'])==0 and not c['learner'].optimizer.state
    with pytest.raises(ValueError,match='mismatch'):rs.guard_resume(c,rs.cell_config('R_band'))
    altered=dict(cfg,config_hash='wrong')
    with pytest.raises(ValueError,match='mismatch'):rs.guard_resume(c,altered)
    a=rs.train_cell(tmp_path/'whole',seed,'long','D',cfg,120,steps=800,profile=True)
    rs.train_cell(tmp_path/'resumed',seed,'long','D',cfg,120,steps=800,profile=True,interrupt_at=640)
    b=rs.train_cell(tmp_path/'resumed',seed,'long','D',cfg,120,steps=800,profile=True)
    ca=joblib.load(Path(a['folder'])/'resume.joblib');cb=joblib.load(Path(b['folder'])/'resume.joblib')
    assert rs.base.fingerprint(ca)==rs.base.fingerprint(cb)
    cp=torch.load(Path(a['folder'])/'checkpoint_final.pt',weights_only=True);assert cp['reward_id']=='R_abs' and cp['config_hash']==cfg['config_hash'] and ca['replay'].reward_id=='R_abs'
    rows=rs.pd.read_csv(Path(a['folder'])/'interactions.csv.gz');np.testing.assert_allclose(rows.reward,rs.reward_value(rows.next_Ti_native,'R_abs'),atol=1e-14,rtol=0)
    with pytest.raises(ValueError,match='mismatch'):rs.train_cell(tmp_path/'whole',seed,'long','D',rs.cell_config('R_band'),120,steps=800,profile=True)

@pytest.mark.parametrize('arm',list('ABCD'))
def test_every_requested_arm_starts_with_identical_pretrained_WM(tmp_path,arm):
    rs.configure();source=rs.base.source_folder(rs.PRIOR/'training',20261028,'long');
    if not (source/'WM_pretrained.pt').exists():pytest.skip('local frozen source unavailable')
    rs.copy_source(rs.base.source_folder(tmp_path,20261028,'long'),source)
    c=rs.make_context(tmp_path,20261028,'long',arm,rs.cell_config('R_abs'),'reward_fixture')
    expected=torch.load(source/'WM_pretrained.pt',weights_only=True)['weights']
    assert rs.tensor_sha(c['wm'].state_dict())==rs.tensor_sha(expected)
    assert not c['wm_opt'].state and not c['learner'].optimizer.state and len(c['replay'])==0
    assert c['wm'].reward_id=='R_abs'

@pytest.mark.parametrize('arm',list('ABCD'))
def test_new_reward_all_family_batch_shapes_single_combined_Adam(arm):
    rs.configure();cfg=rs.cell_config('R_abs');q=rs.make_learner(7,cfg);wm=rs.RewardWorldModel([.1,.1],'R_abs');wmopt=torch.optim.Adam(wm.parameters(),lr=.001,foreach=False);replay=rs.RewardReplay(1000,'R_abs',cfg['config_hash'])
    for i in range(720):
        x=np.array([20+i%240*.001,22,0,1],np.float32);n=np.array([20+(i%240+1)*.001,22,0,1],np.float32)
        replay.add_behavior(x,i%2,float(rs.reward_value(n[0],'R_abs')),n,False,i%240==239,0,i//240,i%240,1.,0)
    real,ids=replay.sample(np.random.default_rng(1),64,1 if arm=='A' else 10);factual,pids=replay.sample(np.random.default_rng(2),64);wm.learn_delta(factual,wmopt);wm.zero_grad(set_to_none=True)
    wh=rs.tensor_sha(wm.state_dict());grad=rs.tensor_sha([p.grad for p in wm.parameters()])
    with patch.object(rs.ThermalEnv,'step',side_effect=AssertionError('planning oracle')):plan,_,_,pqa=rs.rollout_plan(wm,q.online_model,factual,pids,replay,np.array([[0,0],[100,100]]),1,True)
    before=deepcopy(q.online_model.state_dict());target=deepcopy(q.target_model.state_dict());optbefore=deepcopy(q.optimizer.state_dict());mu=replay.sampled_mu(real,ids) if arm!='A' else torch.full((64,1),.5,dtype=torch.float64)
    with patch.object(q.optimizer,'step',wraps=q.optimizer.step) as step:_,trace=rs.update(q,real,plan,mu,arm,True);assert step.call_count==1
    assert all(p.grad is None for p in wm.parameters()) and wh==rs.tensor_sha(wm.state_dict())
    pqa.update(WM_SHA_before=wh,WM_SHA_after_Q=wh,WM_gradient_SHA_before_Q=grad,WM_gradient_SHA_after_Q=grad)
    trace.update(Q_before=before,Q_after=deepcopy(q.online_model.state_dict()),target_weights=target,optimizer_before=optbefore,optimizer_after=deepcopy(q.optimizer.state_dict()),real_batch=real,real_ids=ids,mu=mu,planning_batch=plan,planning=pqa)
    assert rs.validate_trace(trace,cfg,arm)['manual_Adam']


def _wall_guard_fixture(tmp_path):
    import json
    from datetime import datetime,timezone
    (tmp_path/'profile_timing.json').write_text(json.dumps({'profile_worker_seconds':56}))
    log=tmp_path/'worker.log';log.write_text('worker test')
    if not hasattr(log.stat(),'st_birthtime'):pytest.skip('macOS-specific host-sleep wall guard')
    return log.stat().st_birthtime,datetime.now(timezone.utc).isoformat()


def test_wall_guard_complete_accounting_has_no_process_signal(tmp_path,monkeypatch):
    import json
    from experiments import thermal_reward_wall_guard as wg
    start,end=_wall_guard_fixture(tmp_path);(tmp_path/'worker_completion.json').write_text(json.dumps(dict(status='complete',finished=end,profile_plus_fit_worker_seconds=50)))
    calls=[];monkeypatch.setattr(wg.os,'kill',lambda *x:calls.append(x));result=wg.guard(tmp_path,303030)
    assert result['within_cap'] and result['profile_plus_fit_calendar_upper_seconds']>=56 and not calls and not result['guard_terminated']


def test_wall_guard_cap_targets_only_authorized_worker(tmp_path,monkeypatch):
    import signal
    from experiments import thermal_reward_wall_guard as wg
    start,_=_wall_guard_fixture(tmp_path);calls=[];monkeypatch.setattr(wg.os,'kill',lambda *x:calls.append(x));monkeypatch.setattr(wg.time,'time',lambda:start+7200)
    result=wg.guard(tmp_path,303030)
    assert result['guard_terminated'] and result['status']=='partial' and calls==[(303030,0),(303030,signal.SIGTERM)]


def test_wall_guard_missing_worker_preserves_interruption(tmp_path,monkeypatch):
    from experiments import thermal_reward_wall_guard as wg
    _wall_guard_fixture(tmp_path)
    def absent(*args):raise ProcessLookupError()
    monkeypatch.setattr(wg.os,'kill',absent);result=wg.guard(tmp_path,303030)
    assert result['status']=='interrupted' and not result['guard_terminated']

@pytest.mark.parametrize('arm',list('ABCD'))
def test_independent_target_and_recorded_gradient_validation_are_separate(arm):
    """Frozen actual traces exercise float64 reduction without retraining."""
    from experiments.validate_thermal_reward_sensitivity import validate_actual_trace
    out=rs.ROOT/'runs/thermal_reward_sensitivity/20261020_143206'
    if not (out/'run_status.json').exists():pytest.skip('local completed reward sensitivity cache unavailable')
    rs.configure();s=next(s for s in rs.read(out/'run_status.json') if s['origin']=='new' and s['seed']==20261029 and s['response']=='long' and s['arm']==arm)
    if s['status']!='complete':pytest.skip('local actual fit incomplete')
    path=Path(s['folder'])/'actual_batch_QA.joblib';before=rs.file_sha(path);traces=joblib.load(path);results=[]
    for trace in traces if arm=='B' else traces[:1]:
        result=validate_actual_trace(trace,rs.cell_config('R_abs'),arm)
        assert result['manual_Adam'] and result['rows']==64 and result['gradient_reference'].startswith('recorded detached target')
        results.append(result)
    assert rs.file_sha(path)==before
    if arm=='B':assert max(r['max_target_error'] for r in results)>0
