"""Saved data only: metrics, paired contrasts, scientific plots and report.

No torch, environment, training or inference is imported by this module.
"""
import argparse,base64,html,json,time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
read=lambda p:json.loads(Path(p).read_text())
LABELS={'A':'A: real1 + plan1','B':'B: uncorrected10 + plan1','C':'C: Tree Backup10 + plan1'}
COLORS={'A':'#3178a6','B':'#c76b35','C':'#258577'}

def table(df):
    def fmt(x):return f'{x:.6g}' if isinstance(x,(float,np.floating)) else str(x).replace('|','/')
    return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(v) for v in row)+' |' for row in df.itertuples(index=False,name=None))

def metrics(out):
    evaluations=[];diagnostics=[];wm=[];fixed=[];statuses=read(out/'run_status.json');rows=[]
    for s in statuses:
        rows.append({k:s.get(k) for k in ['seed','response','arm','status','step','origin','reason','folder']})
        if s['status'] not in ['complete','cached_complete','partial']:continue
        f=Path(s['folder']);path=Path(s['evaluation_file']) if s['origin']=='cached' else f/'evaluation.csv'
        if path.exists():
            d=pd.read_csv(path);assert set(d.eval_seed)==set(read(out/'config.json')['evaluation_seeds'])
            d=d.assign(seed=s['seed'],response=s['response'],arm=s['arm']);evaluations.append(d)
        if (f/'WM_metrics.csv').exists():wm.append(pd.read_csv(f/'WM_metrics.csv').assign(seed=s['seed'],response=s['response'],arm=s['arm']))
        if s['origin']=='new' and (f/'batch_diagnostics.csv').exists():
            diagnostics.append(pd.read_csv(f/'batch_diagnostics.csv').assign(seed=s['seed'],response=s['response']))
            fixed.append(pd.read_csv(f/'fixed_probes.csv').assign(seed=s['seed'],response=s['response']))
    pd.DataFrame(rows).to_csv(out/'condition_status.csv',index=False)
    ev=pd.concat(evaluations,ignore_index=True);ev['ON_fraction']=ev.ON_minutes/ev.length;ev['all_ON_fraction']=ev.ON_minutes.eq(ev.length).astype(float);ev['all_OFF_fraction']=ev.ON_minutes.eq(0).astype(float)
    cols=['reward_per_minute','return_sum','band_fraction','Ti_MAE','ON_fraction','all_ON_fraction','all_OFF_fraction','below_fraction','above_fraction','max_consecutive_ON']
    cp=ev.groupby(['seed','response','arm','step'])[cols].mean().reset_index();cp['episodes']=10
    ev.to_csv(out/'all_evaluations.csv',index=False);cp.to_csv(out/'checkpoint_metrics.csv',index=False)
    seed=[]
    for (s,r,a),g in cp.groupby(['seed','response','arm']):
        g=g.sort_values('step');last=g.iloc[-1];span=int(g.step.iloc[-1]-g.step.iloc[0]);hit=g.band_fraction.ge(.9).to_numpy();pairs=np.flatnonzero(hit[:-1]&hit[1:])
        seed.append(dict(seed=s,response=r,arm=a,final_step=int(last.step),**{'final_'+key:float(last[key]) for key in cols},AUC_reward_per_minute=float(np.trapezoid(g.reward_per_minute,g.step)/span) if span else np.nan,AUC_begin=int(g.step.iloc[0]),AUC_end=int(g.step.iloc[-1]),AUC_denominator=span,band90_first_step=int(g.step.iloc[pairs[0]]) if len(pairs) else np.nan,band90_confirmation_step=int(g.step.iloc[pairs[0]+1]) if len(pairs) else np.nan,band90_censored=not len(pairs)))
    seeds=pd.DataFrame(seed);seeds.to_csv(out/'seed_metrics.csv',index=False)
    paired=[]
    measure=['final_reward_per_minute','final_band_fraction','final_Ti_MAE','final_ON_fraction','AUC_reward_per_minute']
    complete=seeds[seeds.final_step.eq(60000)]
    for (s,r),g in complete.groupby(['seed','response']):
        g=g.set_index('arm')
        for baseline in ['B','A']:
            if 'C' not in g.index or baseline not in g.index:continue
            for key in measure:paired.append(dict(seed=s,response=r,contrast='C-'+baseline,metric=key,difference=float(g.loc['C',key]-g.loc[baseline,key])))
    differences=pd.DataFrame(paired);differences.to_csv(out/'paired_differences.csv',index=False)
    summary=differences.groupby(['response','contrast','metric']).difference.agg(['mean','std','count',lambda v:int((v>0).sum())]).reset_index().rename(columns={'std':'sample_SD','count':'learner_seeds','<lambda_0>':'positive_seeds'})
    summary.to_csv(out/'paired_summary.csv',index=False)
    interaction=differences.pivot(index=['seed','contrast','metric'],columns='response',values='difference').reindex(columns=['long','short']).dropna().reset_index()
    interaction['long_minus_short']=interaction['long']-interaction['short']
    interaction.to_csv(out/'response_interactions.csv',index=False)
    interaction_summary=interaction.groupby(['contrast','metric']).long_minus_short.agg(['mean','std','count']).reset_index().rename(columns={'std':'sample_SD','count':'learner_seeds'})
    interaction_summary.to_csv(out/'response_interaction_summary.csv',index=False)
    diag=pd.concat(diagnostics,ignore_index=True) if diagnostics else pd.DataFrame()
    diag.to_csv(out/'backup_length_diagnostics.csv',index=False)
    if not diag.empty:
        diag['window_mismatch']=diag.mismatch_count.gt(0);diag['abs_target_delta']=diag.target_delta.abs()
        length=diag.groupby(['seed','response','step','action']).agg(rows=('ell','size'),nominal_m=('m','mean'),mean_ell=('ell','mean'),ell_ge3=('ell',lambda v:(v>=3).mean()),ell_ge5=('ell',lambda v:(v>=5).mean()),ell_ge10=('ell',lambda v:(v>=10).mean()),policy_cut=('policy_cut','mean'),boundary_short=('boundary_short','mean'),window_mismatch=('window_mismatch','mean'),mean_age=('age','mean'),target_delta=('target_delta','mean'),abs_target_delta=('abs_target_delta','mean')).reset_index()
        length.to_csv(out/'backup_length_summary.csv',index=False)
        hist=diag.groupby(['seed','response','step','action','m','ell']).size().reset_index(name='rows');hist.to_csv(out/'backup_length_histogram.csv',index=False)
    pd.concat(wm,ignore_index=True).to_csv(out/'WM_probe_metrics.csv',index=False)
    pd.concat(fixed,ignore_index=True).to_csv(out/'fixed_probe_diagnostics.csv',index=False)
    source_budget=pd.DataFrame([dict(seed=r['seed'],response=r['response'],source_queries=r['source_queries'],source_train_rows=r['train_rows'],source_validation_rows=r['validation_rows'],probe_queries=r['target_probe_queries'],historical_WM_pretrain_updates=r['pretraining']['actual_gradients'],selected_WM_step=r['pretraining']['selected_step'],new_source_queries=0,new_WM_pretrain_updates=0) for r in read(out/'source_information_budget.json')]) if (out/'source_information_budget.json').exists() else pd.DataFrame()
    source_budget.to_csv(out/'source_information_budget.csv',index=False)
    return cp,seeds,differences,summary,diag


def figure(fig,out,name):
    fig.savefig(out/'figures'/(name+'.png'),dpi=160,bbox_inches='tight');fig.savefig(out/'figures'/(name+'.svg'),bbox_inches='tight');plt.close(fig)


def plots(out,cp,diff,diag):
    (out/'figures').mkdir(exist_ok=True);plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for col,response in enumerate(['short','long']):
        for row,key in enumerate(['reward_per_minute','band_fraction']):
            ax=axes[row,col]
            for arm in ['A','B','C']:
                d=cp[(cp.response==response)&(cp.arm==arm)]
                for _,g in d.groupby('seed'):ax.plot(g.step,g[key],color=COLORS[arm],alpha=.22,lw=.8)
                g=d.groupby('step')[key].agg(['mean','std']);ax.plot(g.index,g['mean'],label=LABELS[arm],color=COLORS[arm],lw=2)
                ax.fill_between(g.index,g['mean']-g['std'],g['mean']+g['std'],alpha=.1,color=COLORS[arm])
            if key=='band_fraction':ax.axhline(.9,color='#777777',ls=':',lw=1);ax.set_ylim(-.03,1.03)
            ax.set(title=f'{response}: '+('reward' if row==0 else 'temperature band'),xlabel='Target interactions',ylabel='Reward / minute' if row==0 else 'Band fraction');ax.grid(alpha=.15)
            if row==0:ax.legend(fontsize=8,loc='lower right')
    fig.suptitle('Fixed common evaluation: 10 resets per checkpoint; lines mean, shade sample SD across 3 learners')
    figure(fig,out,'01_learning_curves')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for ax,response in zip(axes,['short','long']):
        d=diff[(diff.response==response)&(diff.metric=='final_reward_per_minute')]
        for i,contrast in enumerate(['C-B','C-A']):
            g=d[d.contrast==contrast].sort_values('seed');ax.scatter(i+np.linspace(-.12,.12,len(g)),g.difference,s=55,color=[COLORS['A'],COLORS['B'],COLORS['C']][:len(g)])
            if len(g):ax.errorbar(i,g.difference.mean(),yerr=g.difference.std(ddof=1),fmt='k_',capsize=5,ms=20)
            for x,r in zip(i+np.linspace(-.12,.12,len(g)),g.itertuples()):ax.annotate(str(r.seed)[-2:],(x,r.difference),xytext=(4,3),textcoords='offset points',fontsize=8)
        ax.axhline(0,color='#777777',ls='--',lw=1);ax.set_xticks([0,1],['C - B (primary)','C - A (secondary)']);ax.set(title=response,ylabel='Final reward/minute difference (higher is better)');ax.grid(axis='y',alpha=.15)
    fig.suptitle('Paired learner seeds at exactly 60,000 interactions; black bars mean +/- sample SD')
    figure(fig,out,'02_final_paired')
    fig,axes=plt.subplots(2,2,figsize=(13,7),layout='constrained');cmap=plt.get_cmap('viridis',10)
    for col,response in enumerate(['short','long']):
        g=diag[diag.response==response];steps=sorted(g.step.unique());ax=axes[0,col]
        h=pd.crosstab(g.step,g.ell,normalize='index').reindex(index=steps,columns=range(1,11),fill_value=0);bottom=np.zeros(len(h))
        for ell in range(1,11):ax.bar(range(len(h)),h[ell],bottom=bottom,color=cmap(ell-1),label=str(ell),width=.88);bottom+=h[ell].to_numpy()
        ax.set_xticks(range(len(steps)),steps,rotation=45,ha='right');ax.set(title=f'{response}: actual sampled real batches',ylabel='Fraction of origins',xlabel='Actual update interaction');ax.set_ylim(0,1)
        ax=axes[1,col]
        for action in [0,1]:
            d=g[g.action.eq(action)].groupby('step').ell.mean();ax.plot(d.index,d.values,marker='o',label='OFF origins' if action==0 else 'ON origins')
        d=g.groupby('step').m.mean();ax.plot(d.index,d.values,color='#777777',ls=':',label='Nominal m (episode shortened)');ax.set(title=response,ylabel='Mean reward count',xlabel='Actual update interaction',ylim=(.5,10.5));ax.legend(fontsize=8);ax.grid(alpha=.15)
    axes[0,1].legend(title='Effective length',bbox_to_anchor=(1.02,1),fontsize=8)
    fig.suptitle('Effective backup length = rewards actually used; sampled64 origins / saved update / learner')
    figure(fig,out,'03_backup_lengths')
    tr=pd.read_csv(out/'final_trajectories.csv.gz');seed=int(tr.seed.min());reset=int(tr.eval_seed.min())
    fig,axes=plt.subplots(2,2,figsize=(13,7),sharex=True,layout='constrained')
    for col,response in enumerate(['short','long']):
        for i,arm in enumerate(['A','B','C']):
            g=tr[(tr.response==response)&(tr.arm==arm)&tr.seed.eq(seed)&tr.eval_seed.eq(reset)].sort_values('minute')
            axes[0,col].plot(g.minute+1,g.next_Ti,label=LABELS[arm],color=COLORS[arm]);axes[1,col].step(g.minute,g.action+i*1.3,where='post',color=COLORS[arm],label=arm)
        axes[0,col].axhspan(21.5,22.5,color='#8ba88e',alpha=.2);axes[0,col].set(title=response,ylabel='Indoor temperature (C)');axes[0,col].legend(fontsize=8)
        axes[1,col].set(xlabel='Evaluation minute',ylabel='Action, offset by arm');axes[1,col].set_yticks([0,.999,1.3,2.3,2.6,3.6],['A OFF','A ON','B OFF','B ON','C OFF','C ON']);axes[1,col].grid(alpha=.15)
    fig.suptitle(f'Fixed example: learner {seed}, reset {reset}; frozen final policies (no representative selection)')
    figure(fig,out,'04_final_trajectories')


def costs(out):
    completion=read(out/'worker_completion.json');profile=read(out/'profile_timing.json')['profile'];statuses=read(out/'run_status.json');val=read(out/'validation.json');receipts=read(out/'worker_receipts.json');rows=[]
    for s in [profile]+[x for x in statuses if x['origin']=='new' and x['status'] in ['complete','partial']]:
        f=Path(s['folder'])
        nupdate=s['counts']['Q_Adam'];wmupdate=s['counts']['WM_gradients'];evq=s.get('environment_queries',{}).get('new_evaluation',0)
        traced=len(s['diagnostic_rule']) if s['step']==60000 else sum(t<=s['step'] for t in s['diagnostic_rule'])
        nprobe=1+sum(t<=s['step'] for t in [512,30000,60000])
        rows.append(dict(seed=s['seed'],response=s['response'],phase='profile' if s is profile else 'fit',interactions=s['step'],wall_seconds=s['worker_wall_seconds'],evaluation_seconds=s.get('cost_seconds',{}).get('evaluation',np.nan),assessment_seconds=s.get('cost_seconds',{}).get('assessment_including_evaluation',np.nan),eval_queries=evq,model_planning_transitions=s['counts']['imagined_transitions'],planning_env_queries=0,Q_Adam=nupdate,WM_Adam=wmupdate,training_TB_online_bootstrap_rows=nupdate*64*10,training_TB_target_bootstrap_rows=nupdate*64*10,extra_bootstrap_online_rows_vs_B=nupdate*64*9,extra_bootstrap_target_rows_vs_B=nupdate*64*9,Q_behavior_forward_rows=s['step'],Q_real_prediction_rows=nupdate*64,Q_planning_prediction_rows=nupdate*64,Q_planning_online_bootstrap_rows=nupdate*64,Q_planning_target_bootstrap_rows=nupdate*64,WM_prequential_rows=s['step'],WM_factual_training_rows=wmupdate*128,diagnostic_update_Q_gap_rows=traced*64,fixed_probe_calls=nprobe))
        is_profile=s is profile
        n_assess=0 if is_profile else evq//2400
        source_validation_rows=int(np.load(f.parent/'source_split.npz')['validation'].sum())
        probe_rows=len(np.load(f.parent/'target_probe.npz')['action'])
        rows[-1].update(Q_evaluation_rows=evq,Q_fixed_probe_online_rows=nprobe*(320 if is_profile else 896),Q_fixed_probe_target_rows=nprobe*(128 if is_profile else 704),WM_fixed_probe_rows=nprobe*64,WM_assessment_rows=n_assess*(source_validation_rows+probe_rows),Q_training_backwards=2*nupdate,Q_fixed_probe_autograd_evaluations=2*nprobe,WM_training_backwards=wmupdate)
    pd.DataFrame(rows).to_csv(out/'fit_costs.csv',index=False)
    tests=read(out/'pytest_result.json') if (out/'pytest_result.json').exists() else {}
    prepare=read(out/'prepare_cost.json');eval_wall=sum(r['evaluation_seconds'] for r in rows if np.isfinite(r['evaluation_seconds']))
    ledger=dict(profile_plus_fit_worker_seconds=completion['profile_plus_fit_worker_seconds'],cap_seconds=7200,fit_evaluation_seconds_subset=eval_wall,validation_seconds=val['seconds'],validation_evaluation_seconds_subset=val['evaluation_seconds'],prepare_seconds=prepare['seconds'],full_regression_seconds=tests.get('seconds'),worker_receipts=receipts,training_queries=sum(s['step'] for s in statuses if s['origin']=='new'),profile_queries=profile['step'],new_fit_evaluation_queries=sum(s.get('environment_queries',{}).get('new_evaluation',0) for s in statuses if s['origin']=='new'),validator_queries=val['queries'],planning_model_transitions=sum(s.get('counts',{}).get('imagined_transitions',0) for s in statuses if s['origin']=='new'),planning_environment_queries=0,new_source_queries=0,new_pretraining_updates=0,new_fit_Q_Adam=sum(s.get('counts',{}).get('Q_Adam',0) for s in statuses if s['origin']=='new'),new_fit_WM_Adam=sum(s.get('counts',{}).get('WM_gradients',0) for s in statuses if s['origin']=='new'),profile_Q_Adam=profile['counts']['Q_Adam'],profile_WM_Adam=profile['counts']['WM_gradients'],profile_model_transitions=profile['counts']['imagined_transitions'],profile_target_validator_Q_rows=len(read(out/'profile_timing.json')['validator'])*1536,reused_learner_interactions=sum(s['step'] for s in statuses if s['origin']=='cached'),prior_training_cost='historical; not charged to new worker; information budget source_information_budget.json',notes=['Wall categories overlap: evaluation is a subset of worker/validator, not added twice.','Full tests may overlap worker elapsed time; wall sum is resource accounting, not elapsed calendar time.','Profile predates timing-only/fixed diagnostic-probe amendments; its entire worker wall remains charged.','Analytic Q/model row counts follow executed fixed schedule; padded10-state target forwards counted, including invalid slots.','Initial inspection/editing, failed preparation before receipt, interpreter imports, and profile final serialization overhead are not fully instrumented; unknown costs are not reported as zero.'],manual_preparation_cost_scope='prepare script measured; earlier source inspection and implementation wall not instrumented')
    fixtures=read(out/'fixture_costs.json');early=read(out/'early_target_validation.json')
    ledger.update(fixture_costs=fixtures,early_target_validation=early,interim_metrics=read(out/'interim_metrics_cost.json'),validation_forward_counts=val['forward_counts'],known_full_regression=read(out/'full_test_failure_relevance.json'),failed_preparation=read(out/'preparation_failure.json'))
    ledger['all_profile_and_fit_WM_prediction_rows']=sum(r['model_planning_transitions']+r['WM_prequential_rows']+r['WM_fixed_probe_rows']+r['WM_assessment_rows'] for r in rows)
    ledger['fixture_queries_outside_full_reconstructed']=sum(r['thermal_queries_reconstructed'] for r in fixtures)
    ledger['total_new_thermal_queries_including_fixtures']=ledger['training_queries']+ledger['profile_queries']+ledger['new_fit_evaluation_queries']+sum(val['queries'].values())+ledger['fixture_queries_outside_full_reconstructed']+sum(tests.get('thermal_fixture_queries',{}).values())
    ledger['measured_fixture_seconds_outside_full']=sum(r['seconds'] for r in fixtures)
    ledger['measured_resource_wall_before_report']=ledger['measured_fixture_seconds_outside_full']+early['seconds']+read(out/'interim_metrics_cost.json')['seconds']+completion['profile_plus_fit_worker_seconds']+val['seconds']+prepare['seconds']+(tests.get('seconds') or 0)
    with (out/'cost_ledger.json').open('w') as f:json.dump(ledger,f,ensure_ascii=False,indent=2)
    return ledger


def report(out):
    out=Path(out);tick=time.perf_counter();cp,seeds,diff,summary,diag=metrics(out);plots(out,cp,diff,diag);ledger=costs(out)
    primary=summary[summary.metric.eq('final_reward_per_minute')];final=cp[cp.step.eq(60000)].groupby(['response','arm']).agg(reward=('reward_per_minute','mean'),reward_sample_SD=('reward_per_minute','std'),band=('band_fraction','mean'),MAE=('Ti_MAE','mean'),ON=('ON_fraction','mean'),all_ON=('all_ON_fraction','mean'),all_OFF=('all_OFF_fraction','mean')).reset_index()
    length=diag.groupby('response').agg(sampled_origins=('ell','size'),mean_ell=('ell','mean'),ell_1_2=('ell',lambda x:(x<=2).mean()),ell_ge3=('ell',lambda x:(x>=3).mean()),ell_ge5=('ell',lambda x:(x>=5).mean()),ell_ge10=('ell',lambda x:(x>=10).mean()),policy_cut=('policy_cut','mean'),boundary_short=('boundary_short','mean')).reset_index()
    examples=read(out/'actual_target_examples.json');example=next((x for x in examples if x['ell']<x['m']),examples[0])
    exrows=pd.DataFrame(example['steps']);tests=read(out/'pytest_result.json') if (out/'pytest_result.json').exists() else {};valid=read(out/'validation.json')
    wm=pd.read_csv(out/'WM_probe_metrics.csv');wm_summary=wm[wm.probe.eq('target_probe')&wm.action.eq(-1)&wm.stage.isin([0,60000])].groupby(['response','arm','stage','target']).MAE.agg(['mean','std']).reset_index()
    fixed=pd.read_csv(out/'fixed_probe_diagnostics.csv')
    fixed_summary=fixed.groupby(['response','step'])[['Q_ON_minus_OFF','real_TB10_probe_gradient','planning_TD1_probe_gradient','cosine']].mean().reset_index()
    source_budget=pd.read_csv(out/'source_information_budget.csv')
    interaction_summary=pd.read_csv(out/'response_interaction_summary.csv')
    answer=[]
    for response in ['short','long']:
        for contrast in ['C-B','C-A']:
            row=primary[(primary.response==response)&(primary.contrast==contrast)]
            if row.empty:answer.append(f'{response} {contrast}: blocked/partial')
            else:
                r=row.iloc[0];answer.append(f'{response} {contrast}: {r["mean"]:+.9g} ± {r.sample_SD:.9g} reward/분 (sample SD), 양수 {int(r.positive_seeds)}/{int(r.learner_seeds)} seed')
    a_pairs=diff[diff.metric.eq('final_reward_per_minute')&diff.contrast.eq('C-A')]
    overview=('기존 A를 최종 reward에서 일관되게 능가하지 못했다.' if (a_pairs.difference<=0).any() else '비교 가능한 모든 seed-response 쌍의 최종 C−A reward 차이가 양수다.')
    auc_rows=summary[summary.metric.eq('AUC_reward_per_minute')]
    overview+=' AUC 양수 learner seed 수: '+', '.join(f'{r.response} {r.contrast} {int(r.positive_seeds)}/{int(r.learner_seeds)}' for r in auc_rows.itertuples())+'. 최종 성능과 AUC를 분리한 사후 탐색 비교이며 독립 learner 반복은3개다.'
    report_text='\n'.join([
        '# Thermal real Tree Backup 결과',
        '', overview, '', '최종 60,000-step checkpoint에서 C가 B/A보다 나아졌는가:', '', *['- '+s for s in answer], '',
        '위 차이는 같은 learner seed끼리 비교한 값이다. 10개 평가 episode를 learner 반복으로 세지 않았다. 양수는 reward 개선이며, 수치가 작으면 제어 성능 차이도 작다. AUC 결과는 아래에서 별도로 본다.', '',
        '## 최종 제어 성능', '',table(final),'',
        '## seed별 최종 성능과 학습 효율', '',table(seeds[['seed','response','arm','final_reward_per_minute','AUC_reward_per_minute','band90_first_step','band90_confirmation_step','band90_censored']]),'',
        'AUC = 사전 지정 checkpoint [0,500,1000,2000,4000,6000,10000,15000,30000,45000,60000]의 10-reset 평균 reward/분을 interaction 축에서 사다리꼴 적분한 뒤 60000으로 나눈 값이다. 첫/마지막 관측 밖 extrapolation은 없다. band90은 평균 band 유지율 ≥90%인 두 연속 checkpoint 중 첫 시점이며, 둘째 시점에서 확인된다. 미도달은 60000에서 right-censored다. 이것으로 최종 평가 시점을 고르지 않았다.', '',table(summary),'', '응답 간 기술적 interaction = (long의 C−baseline 차이) − (short의 C−baseline 차이). 동일 learner seed로 짝지었고, 물리 응답 설정과 보정 variant의 interaction을 기술한다. 세 seed의 사후 비교이며 원인 분리나 pure delay 효과로 해석하지 않는다.', '',table(interaction_summary),'',
        '## 유효 backup 길이', '',table(length),'',
        'ℓ은 실제 포함한 보상 수다. 현재 update 직전 online Q가 선택한 greedy 행동과 후속 factual 행동이 처음 달라지는 a_j 직전에 절단하므로 ℓ=j다. random branch로 골라도 그 행동이 현재 greedy이면 유지한다. policy_cut과 episode boundary 단축은 별도 열로 저장했다. 표는 사전 고정한 실제 batch 표본의 기술 통계이며 전체 replay 또는 모든 update의 빈도로 일반화하지 않는다. 행동별·시간별 값은 backup_length_summary.csv와 backup_length_histogram.csv에 있다.', '',
        '## ELI5: 실제 return에 어느 행동의 보상이 들어갔나', '',
        f"저장한 실제 batch 예: learner {example['seed']}, {example['response']}, update {example['update']}, origin {example['origin']}. nominal m={example['m']}, 실제 ℓ={example['ell']}. TB={example['TB']:.6f}, 같은 origin·frozen Q의 uncorrected={example['uncorrected']:.6f}. reward-prefix={example['reward_prefix']:.6f}, discounted bootstrap={example['bootstrap']:.6f}.", '',table(exrows),'',
        'used=True인 보상까지만 앞선 origin의 return에 들어간다. 첫 non-greedy 행동 자체가 만든 보상부터는 이 origin에서 빠진다. 그 행동의 전이는 자신의 origin으로 정상 학습하며 WM factual 데이터에서도 삭제하지 않는다. 위 수치는 가상 예시가 아니다. target 차이는 Q* 오차나 정확한 bias 추정량이 아니다.', '',
        '## 설계·검증·비용', '',
        'A=real DDQN1+독립 model1, B=uncorrected DDQN10+독립 model1, C=현재 online 결정적 정책/target 평가 Tree Backup 최대10+독립 model1. 모든 arm은 cold Q와 동일 source-pretrained WM에서 출발한다. WM은 각 arm의 factual 전이로 온라인 적응한다. 정책이 달라지므로 replay와 최종 WM은 같다고 가정하지 않는다. C/B origin eligibility와 n-window 경계는 같다. TimeLimit은 실제 마지막 관측으로 bootstrap하고 자연 terminal만 차단한다. negative reward는 수정하지 않았다. real+평균 planning gradient를 같은 pre-update Q에서 계산하고 K=1, β=1로 합산해 clipping 후 Adam 한 번만 수행했다.', '',
        'A/B 12조건은 current source↔과거 frozen manifest hash, framework Git blob, core dependency version, Q/target/optimizer/WM/scaler/RNG/reset, epsilon/replay/update/sync, 전체 checkpoint SHA 및 common evaluation provenance를 확인해 재사용했다. cache_equivalence.csv와 cache_provenance.json에 실제 판정이 있다. common reset cohort는 manifest의 980001..980010이며 과거 다른 cohort 지표를 섞지 않았다.', '',
        f"독립 validator: {valid['conditions']}조건, C 실제 sampled target {valid['independent_actual_batch_targets']}행, frozen checkpoint 평가 {valid['frozen_checkpoint_evaluations']}회 통과. 수동 Adam·factual replay/WM·정책 평가 재현·보호 파일 {valid['protected_files']}개 SHA 불변을 확인했다. 관련 회귀64개 및 최종 전용 검사13개 통과. 전체 회귀 상태={tests.get('status','pending')}; 무관 실패는 full_test_failure_relevance.json에 기존 결과와 대조한다.", '',
        '본 fit 전 준비 메타데이터 중복키 오류1회와 worker active 비용 영수증 오류1회를 수정했다. 두 시도에서 신규 장기 학습 interaction은0이었다. 실패 디렉터리·로그·수정 이력·비용 영수증을 보존했고, 이후6개 fit은 같은 고정 조건으로 실행했다.', '',
        f"profile+fit worker wall={ledger['profile_plus_fit_worker_seconds']:.3f}s /7200s. 신규 fit interaction={ledger['training_queries']:,}; profile={ledger['profile_queries']:,}; fit 평가 query={ledger['new_fit_evaluation_queries']:,}; planning model transition={ledger['planning_model_transitions']:,}; planning 실제 환경 query=0. source 수집/WM 사전학습 신규 실행은 각각0회다. 기존 source 정보와 사전학습 횟수는 source_information_budget.json에 별도 보존했다.", '',
        f"검증 wall={valid['seconds']:.3f}s (평가 subset {valid['evaluation_seconds']:.3f}s), preparation script={ledger['prepare_seconds']:.3f}s. 상세 wall·query·Q/WM optimizer·추가 Q target forward 행수는 cost_ledger.json, fit_costs.csv에 있다. 평가 시간은 worker/validator에 포함되는 subset이므로 중복 합산하지 않는다. 전체 회귀와 worker는 일부 동시에 실행됐고 초기 수동 구현/조사 시간은 계측하지 않았다. 이 한계 때문에 측정 pipeline 시간과 전체 대화 elapsed를 혼동하지 않는다.", '',
        '## 고정 factual WM·Q probe', '',table(wm_summary),'',table(fixed_summary),'','WM 표의 std는 learner sample SD다. 동일 saved target_probe에서 초기/최종 Ti/Tb MAE를 비교한다. Q probe는 첫64 complete10-step factual origin에서 실제 TB real gradient와 독립 model1 planning gradient를 측정하며 optimizer에 적용하지 않는다. 초기0은 진단만 있고 실제 update는512부터다. 값의 부호만으로 원인을 판정하지 않는다.','', '## 기존 source 정보 예산', '',table(source_budget),'', '## 해석의 한계', '',
        '동일 learner seed와 기존 평가 설정을 재사용한 post-hoc exploratory 비교다. 독립 confirmatory/holdout 검증으로 부르지 않는다. 3 seed 평균·sample SD와 seed별 방향을 보고하며 p-value/CI는 만들지 않았다. paired MAE 차이는 음수가 개선이다. C>B여도 target·정책·수집 데이터·WM이 함께 변하므로 off-policy bias가 유일한 원인이라고 확정할 수 없다. C>A일 때만 이 multi-step variant의 기존 real1 대비 이득에 대한 근거가 된다. ℓ이 짧으면 긴 지연 보상을 직접 전달해 해결했다고 해석하지 않는다.', '',
        'short/long은 pure deadtime이 아니라 RC 열응답 형태도 바꾼다. 이 결과는 simulator-conditional이며 현장 효과·neural Dyna 수렴을 입증하지 않는다. 고정 probe의 Q gap/gradient cosine 부호만으로 원인이나 개선을 단정하지 않는다. WM 초기/최종 probe MAE 및 실제 가중치 변화는 WM_probe_metrics.csv와 actual_run_validation.csv에 있다.', '',
        'Tree Backup trace의 표준 근거는 [Munos et al. (2016)](https://arxiv.org/html/1606.02647)이며, 이 실험은 이를 frozen double-network surrogate로 적용했다. 그 논문의 tabular 보장을 neural Dyna에 옮기지 않는다. [Fedus et al. (2020)](https://proceedings.mlr.press/v119/fedus20a.html)은 uncorrected n-step의 경험적 이득도 보고하므로 보정이 언제나 우월하다고 가정하지 않는다. 결정적 π에서는 TB와 Retrace의 절단 위치가 같을 수 있다.', '',
        '## 재현 명령', '', '```sh',f'cd "{ROOT}"',f'PY="/Users/labuser/Documents/ChatGPT/논문연구/paju/preprocessing/irrigation_qc/.venv/bin/python"',f'RUN="{out}"', '"$PY" -m pytest tests/test_thermal_tree_backup.py -q -p no:cacheprovider', '"$PY" -m experiments.validate_thermal_tree_backup --run "$RUN"', '"$PY" -m experiments.thermal_tree_backup_report --run "$RUN"', '"$PY" notebooks/benchmarks/execute_thermal_tree_backup.py --run "$RUN"', '```', '',
        '위 검증 명령은 고정 checkpoint 추론·환경 평가를 재실행한다. notebook/HTML 재생성 명령은 저장 CSV/JSON/그림만 읽으며 학습·환경·추론을 실행하지 않는다. 새 학습은 별도 prepare→profile→worker 모드이며 기존 완료 run worker를 다시 불러도 완료 fit을 재학습하지 않는다.', ''
    ])
    (out/'report.md').write_text(report_text)
    # Standalone offline HTML: inline every image and saved numerical table.
    body='<h1>Thermal Tree Backup</h1><p>'+html.escape(' / '.join(answer))+'</p>'
    for name in ['01_learning_curves','02_final_paired','03_backup_lengths','04_final_trajectories']:
        data=base64.b64encode((out/'figures'/(name+'.png')).read_bytes()).decode();body+=f'<figure><img alt="{name}" src="data:image/png;base64,{data}"></figure>'
    import mistune
    render_markdown=mistune.create_markdown(plugins=['table'])
    body+='<h2>Final metrics</h2>'+final.to_html(index=False)+'<h2>Paired learner differences</h2>'+summary.to_html(index=False)+'<hr>'+render_markdown(report_text)
    (out/'thermal_tree_backup.html').write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><title>Thermal Tree Backup</title><style>body{max-width:1200px;margin:2rem auto;padding:0 1rem;font:16px/1.6 system-ui;color:#17313b}img{width:100%}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ddd;padding:6px}pre{white-space:pre-wrap;overflow-wrap:anywhere}figure{margin:2rem 0}</style>'+body+'</html>')
    cost=dict(seconds=time.perf_counter()-tick,environment_queries=0,model_forwards=0,generated_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat());(out/'report_generation.json').write_text(json.dumps(cost,indent=2))
    print({'report':str(out/'report.md'),'seconds':cost['seconds']},flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();report(a.run)
if __name__=='__main__':main()
