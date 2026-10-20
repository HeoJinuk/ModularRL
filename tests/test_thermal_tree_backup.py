"""Independent targets, boundary contracts, detach, single Adam and resume."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import joblib
import numpy as np
import pytest
import torch
from experiments import thermal_tree_backup as tb

class TableQ:
    def __init__(self,table):self.table=torch.tensor(table,dtype=torch.float32)
    def __call__(self,x):return SimpleNamespace(values=SimpleNamespace(q=[self.table[x[:,0].long()]]))

def toy(actions=(0,0,0,0),terminal=False,truncated=False,m=None,online=None):
    n=len(actions);m=n if m is None else m
    obs=torch.zeros(1,n,4);obs[0,:,0]=torch.arange(n)
    nxt=obs.clone();nxt[0,:,0]+=1
    valid=torch.arange(n)[None,:]<m
    term=torch.zeros(1,n,dtype=torch.bool);term[0,m-1]=terminal
    trunc=torch.zeros_like(term);trunc[0,m-1]=truncated
    b=tb.SequenceBatch(obs,torch.tensor([actions]),torch.tensor([[-float(j+1) for j in range(n)]]),nxt,term,trunc,valid,torch.tensor([m]))
    oq=[[2,0] for _ in range(n+1)] if online is None else online
    # Target prefers action1; DDQN must select online action0 anyway.
    q=SimpleNamespace(online_model=TableQ(oq),target_model=TableQ([[3.,99.] for _ in range(n+1)]),target_generator=SimpleNamespace(gamma=.9))
    return b,q

def check(b,q):
    g,d=tb.tree_target(q,b,True)
    expected=tb.scalar_reference(b,q.online_model,q.target_model,.9)
    np.testing.assert_allclose(g,expected,atol=2e-6)
    np.testing.assert_allclose(g,d['reward_prefix']+d['bootstrap'],atol=2e-6)
    assert not g.requires_grad
    return float(g[0]),d

@pytest.mark.parametrize('terminal,truncated',[(False,False),(True,False),(False,True)])
def test_n1_ddqn_and_time_limit(terminal,truncated):
    b,q=toy((1,),terminal,truncated);g,d=check(b,q)
    assert g==pytest.approx(-1+(0 if terminal else .9*3))
    assert d['ell'][0]==1

def test_greedy_equals_uncorrected_and_origin_action_unweighted():
    b,q=toy((1,0,0,0));g,d=check(b,q)
    assert g==pytest.approx(sum(.9**j*float(b.reward[0,j]) for j in range(4))+.9**4*3)
    assert d['ell'][0]==4 and d['first_non_greedy'][0]==-1
    old=tb.NStepTargetGenerator(.9).generate(b.reward,torch.tensor([3.]),b.terminated,b.valid)
    assert g==pytest.approx(float(old[0]),abs=2e-6)

def test_first_non_greedy_discards_its_reward_and_later_rewards():
    b,q=toy((1,1,0,0));g,d=check(b,q);assert g==pytest.approx(-1+.9*3)
    b.reward[0,1:]=torch.tensor([-999.,777.,-888.]);assert check(b,q)[0]==g
    assert d['ell'][0]==1

def test_later_cut_and_non_greedy_own_origin():
    b,q=toy((0,0,1,0));g,d=check(b,q)
    assert g==pytest.approx(-1+.9*(-2)+.9**2*3)
    assert d['ell'][0]==2
    own,q2=toy((1,0));own.reward[0,0]=-77
    assert check(own,q2)[0]==pytest.approx(-77+.9*(-2)+.9**2*3)

def test_random_branch_matching_greedy_tie_and_current_policy_drift():
    b,q=toy((0,0,0,0),online=[[0,0]]*5)
    _,d=check(b,q);assert d['ell'][0]==4 # no branch flag enters target
    q.online_model.table[1]=torch.tensor([0.,1.])
    g,d=check(b,q);assert d['ell'][0]==1 and g==pytest.approx(-1+.9*99)

def test_suffix_natural_terminal_and_no_reward_double_count():
    for terminal in [False,True]:
        b,q=toy((0,0,0,0),terminal=terminal,truncated=not terminal,m=2)
        b.reward[0,2:]=99999
        q.target_model.table[2,0]=7. # Actual final s2 differs from padded/reset candidates.
        g,d=check(b,q);assert d['ell'][0]==2
        assert g==pytest.approx(-1-.9*2+(0 if terminal else .9**2*7))

def test_replay_preserves_B_eligibility_pending_suffix_and_episode_boundary():
    replay=tb.ThermalReplay(64)
    for i in range(25):
        minute=i%12;x=np.array([i,22,0,1],np.float32);nxt=x.copy();nxt[0]+=1
        replay.add(x,0,-i,nxt,False,minute==11,0,i//12,minute)
    # Observed boundary id23 allows origins0..23; pending id24 excluded for n10.
    b,ids=replay.sample(np.random.default_rng(1),24,10)
    assert set(ids)==set(range(24))
    for row,origin in enumerate(ids):
        m=int(b.horizon[row]);assert m==min(10,12-origin%12)
        assert float(b.reward[row,m-1])==-(origin+m-1)
        if m<10:assert b.truncated[row,m-1]


def test_detach_factual_WM_and_independent_combined_Adam():
    tb.configure();cfg=tb.read(tb.base.CONFIG);q=tb.make_learner(7,cfg);wm=tb.make_world(7,[.1,.1])
    opt=torch.optim.Adam(wm.parameters(),lr=.001,foreach=False)
    replay=tb.ThermalReplay(1000)
    for i in range(720):
        x=np.array([20+i%240*.001,22,0,1],np.float32);nxt=np.array([20+(i%240+1)*.001,22,0,1],np.float32)
        replay.add(x,i%2,-.4,nxt,False,i%240==239,0,i//240,i%240)
    real,ids=replay.sample(np.random.default_rng(1),64,10);factual,pids=replay.sample(np.random.default_rng(2),64)
    initial=tb.tensor_sha(wm.state_dict());wm.learn_delta(factual,opt);assert initial!=tb.tensor_sha(wm.state_dict())
    wm.zero_grad(set_to_none=True);before_wm=tb.tensor_sha(wm.state_dict())
    with patch.object(tb.ThermalEnv,'step',side_effect=AssertionError('planning oracle')):
        plan,_,_,pqa=tb.rollout_plan(wm,q.online_model,factual,pids,replay,np.array([[0,0],[100,100]]),1,True)
    assert not plan.next_observation.requires_grad and not plan.reward.requires_grad
    before=deepcopy(q.online_model.state_dict());target=deepcopy(q.target_model.state_dict());optbefore=deepcopy(q.optimizer.state_dict())
    pqa.update(WM_SHA_before=before_wm,WM_SHA_after_Q=before_wm,WM_gradient_SHA_before_Q='none',WM_gradient_SHA_after_Q='none')
    with patch.object(q.optimizer,'step',wraps=q.optimizer.step) as step:
        _,trace=tb.tree_update(q,real,plan,True);assert step.call_count==1
    assert all(p.grad is None for p in wm.parameters()) and before_wm==tb.tensor_sha(wm.state_dict())
    trace.update(Q_before=before,Q_after=deepcopy(q.online_model.state_dict()),target_weights=target,optimizer_before=optbefore,optimizer_after=deepcopy(q.optimizer.state_dict()),real_batch=real,planning_batch=plan,planning=pqa)
    assert tb.validate_trace(trace,cfg)['manual_Adam']


def test_actual_source_resume_matches_uninterrupted(tmp_path):
    tb.configure();source=tb.base.source_folder(tb.SWEEP/'confirmation',20261028,'long');seed=20390041;cfg=tb.read(tb.base.CONFIG)
    if not source.exists():pytest.skip('source unavailable')
    for name in ['whole','resumed']:tb.copy_source(tb.base.source_folder(tmp_path/name,seed,'long'),source)
    a=tb.train_cell(tmp_path/'whole',seed,'long','C',cfg,120,steps=800,profile=True)
    part=tb.train_cell(tmp_path/'resumed',seed,'long','C',cfg,120,steps=800,profile=True,interrupt_at=640)
    assert part['status']=='partial'
    b=tb.train_cell(tmp_path/'resumed',seed,'long','C',cfg,120,steps=800,profile=True)
    ca=joblib.load(Path(a['folder'])/'resume.joblib');cb=joblib.load(Path(b['folder'])/'resume.joblib')
    for role in ['online_model','target_model']:
        assert tb.tensor_sha(getattr(ca['learner'],role).state_dict())==tb.tensor_sha(getattr(cb['learner'],role).state_dict())
    assert tb.tensor_sha(ca['learner'].optimizer.state_dict())==tb.tensor_sha(cb['learner'].optimizer.state_dict())
    assert tb.tensor_sha(ca['wm'].state_dict())==tb.tensor_sha(cb['wm'].state_dict())
    assert tb.tensor_sha(ca['wm_opt'].state_dict())==tb.tensor_sha(cb['wm_opt'].state_dict())
    assert tb.tensor_sha(vars(ca['replay']))==tb.tensor_sha(vars(cb['replay']))
    assert ca['counts']==cb['counts'] and b['resume_count']==1
    assert all(ca['rng'][k].bit_generator.state==cb['rng'][k].bit_generator.state for k in ca['rng'])


def test_worker_active_receipt_budget_does_not_count_unfinished_seconds(tmp_path,monkeypatch):
    tb.write(tmp_path/'manifest_frozen.json',{'source_sha256':{}})
    tb.write(tmp_path/'manifest_sha256.json',{'sha256':tb.file_sha(tmp_path/'manifest_frozen.json')})
    tb.write(tmp_path/'profile_timing.json',{'status':'pass','profile':{'worker_wall_seconds':20.}})
    tb.write(tmp_path/'run_status.json',[dict(seed=1,response='short',arm='C',origin='new',status='not_run')])
    remaining=[]
    def train(root,seed,response,arm,cfg,budget):
        remaining.append(budget)
        return dict(seed=seed,response=response,arm=arm,origin='new',status='partial')
    monkeypatch.setattr(tb,'train_cell',train);tb.worker(tmp_path)
    assert remaining==[7180.] and tb.read(tmp_path/'worker_receipts.json')[0]['status']=='partial'


def test_saved_metrics_pair_learners_auc_and_two_checkpoint_band_rule(tmp_path):
    """Episodes aggregate within learner; they never inflate paired seed n."""
    from experiments.thermal_tree_backup_report import metrics
    statuses=[]
    for seed in [1,2,3]:
        for response in ['short','long']:
            for arm,offset in [('A',0.),('B',-2.),('C',1.)]:
                f=tmp_path/f'{seed}_{response}_{arm}';f.mkdir();rows=[]
                for step in tb.DENSE:
                    for reset in range(980001,980011):
                        reward=seed+offset+step/60000
                        rows.append(dict(seed=seed,response=response,arm=arm,step=step,eval_seed=reset,reward_per_minute=reward,return_sum=reward*240,band_fraction=.8 if step==0 else .91,Ti_MAE=.1,ON_minutes=120,max_consecutive_ON=4,length=240,below_fraction=0,above_fraction=0))
                pd=__import__('pandas');pd.DataFrame(rows).to_csv(f/'evaluation.csv',index=False)
                statuses.append(dict(seed=seed,response=response,arm=arm,status='complete' if arm=='C' else 'cached_complete',step=60000,origin='new' if arm=='C' else 'cached',folder=str(f),evaluation_file=str(f/'evaluation.csv')))
                if arm=='C':
                    pd.DataFrame([dict(step=512,action=0,m=10,ell=2,policy_cut=True,boundary_short=False,mismatch_count=1,age=100,target_delta=3.)]).to_csv(f/'batch_diagnostics.csv',index=False)
                    pd.DataFrame([dict(stage=0,MAE=.1)]).to_csv(f/'WM_metrics.csv',index=False)
                    pd.DataFrame([dict(step=0,cosine=.5)]).to_csv(f/'fixed_probes.csv',index=False)
    tb.write(tmp_path/'run_status.json',statuses);tb.write(tmp_path/'config.json',{'evaluation_seeds':list(range(980001,980011))})
    cp,seeds,differences,summary,diag=metrics(tmp_path)
    assert len(cp)==18*11 and len(differences)==2*3*2*5
    assert summary.learner_seeds.eq(3).all()
    assert seeds.band90_first_step.eq(500).all() and seeds.band90_confirmation_step.eq(1000).all()
    assert not seeds.band90_censored.any()
    a=seeds[(seeds.seed==1)&(seeds.response=='short')&(seeds.arm=='A')].iloc[0]
    assert a.AUC_reward_per_minute==pytest.approx(1.5)
    primary=summary[summary.metric.eq('final_reward_per_minute')&summary.contrast.eq('C-B')]
    assert primary['mean'].eq(3.).all() and primary.sample_SD.eq(0.).all()
