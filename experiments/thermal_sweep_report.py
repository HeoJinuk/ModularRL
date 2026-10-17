"""Saved-results-only thermal sweep analysis, figures and Korean ELI5 text.

No environment, learner, model, checkpoint loader or training import is used.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
NS=[1,3,5,10,20,30,60,100]
COARSE=[0,6000,15000,30000,45000,60000]
DENSE=[0,500,1000,2000,4000,6000,10000,15000,30000,45000,60000]
COLORS=dict(A='#6b7280',B='#d97706',C='#0284c7',D='#08916d',E='#8b5cf6',F='#db2777',G='#a16207')

def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x)))
def absolute(p):return p if Path(p).is_absolute() else ROOT/p

def pytest_counts(path):
    suites=list(ET.parse(path).getroot().iter('testsuite'))
    totals={k:sum(int(x.get(k,0)) for x in suites) for k in ['tests','failures','errors','skipped']}
    return dict(passed=totals['tests']-totals['failures']-totals['errors']-totals['skipped'],failed=totals['failures']+totals['errors'],skipped=totals['skipped'])

def md_table(df):
    cols=df.columns.tolist();lines=['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']
    for _,row in df.iterrows():lines.append('| '+' | '.join('NA' if pd.isna(v) else f'{v:.6f}' if isinstance(v,(float,np.floating)) else str(v) for v in row)+' |')
    return '\n'.join(lines)

def metrics(evaluation):
    rows=[]
    for (seed,response,arm),g in evaluation.groupby(['seed','response','arm']):
        curve=g.groupby('step').reward_per_minute.mean().sort_index()
        assert curve.index.tolist()==DENSE
        dense=float(np.trapezoid(curve,curve.index)/60000)
        coarse=curve.loc[COARSE];early=curve[curve.index<=15000]
        row=dict(seed=int(seed),response=response,arm=arm,dense_AUC=dense,coarse_AUC=float(np.trapezoid(coarse,coarse.index)/60000),early_AUC=float(np.trapezoid(early,early.index)/15000))
        final=g[g.step==60000]
        for k in ['reward_per_minute','band_fraction','Ti_MAE','below_fraction','above_fraction','ON_minutes','max_consecutive_ON']:row['final_'+k]=float(final[k].mean())
        rows.append(row)
    return pd.DataFrame(rows)

def summarize(df,keys,value):
    count_name='paired_seeds' if 'n' in keys else 'n'
    return df.groupby(keys)[value].agg(**{count_name:'count','mean':'mean','sample_SD':'std','positive':lambda x:int((x>0).sum())}).reset_index()

def grid_contrasts(df):
    rows=[]
    for seed in sorted(df.seed.unique()):
        d=df[df.seed==seed].set_index(['response','kind','n']).AUC
        for n in NS:
            for response in ['short','long']:
                for kind in ['DDQN','Dyna']:
                    rows.append(dict(seed=seed,n=n,contrast=f'{kind}(n)-{kind}(1)_{response}',effect=d[response,kind,n]-d[response,kind,1]))
                rows.append(dict(seed=seed,n=n,contrast=f'Dyna-DDQN_{response}',effect=d[response,'Dyna',n]-d[response,'DDQN',n]))
            for kind in ['DDQN','Dyna']:
                effect=(d['long',kind,n]-d['long',kind,1])-(d['short',kind,n]-d['short',kind,1])
                rows.append(dict(seed=seed,n=n,contrast=f'response_interaction_{kind}',effect=effect))
    return pd.DataFrame(rows)

def confirmation_contrasts(df):
    rows=[]
    for metric in ['dense_AUC','coarse_AUC','early_AUC','final_reward_per_minute']:
        for seed in sorted(df.seed.unique()):
            d=df[df.seed==seed].set_index(['response','arm'])[metric]
            if not all((r,a) in d for r in ['short','long'] for a in 'ABCD'):continue
            effects={}
            for response in ['short','long']:
                effects['D-C_'+response]=d[response,'D']-d[response,'C'];effects['B-A_'+response]=d[response,'B']-d[response,'A'];effects['D-B_'+response]=d[response,'D']-d[response,'B']
                effects['coupling_'+response]=effects['D-C_'+response]-effects['B-A_'+response]
            effects['H1_long_D-C']=effects['D-C_long'];effects['H2_response_interaction']=effects['D-C_long']-effects['D-C_short']
            for arm in 'EFG':
                if ('long',arm) in d:effects['D-'+arm+'_long']=d['long','D']-d['long',arm]
            rows.extend(dict(seed=seed,metric=metric,contrast=k,effect=float(v)) for k,v in effects.items())
    return pd.DataFrame(rows)

def savefig(fig,folder,name):
    fig.tight_layout();fig.savefig(folder/(name+'.png'),dpi=155,bbox_inches='tight');fig.savefig(folder/(name+'.pdf'),bbox_inches='tight');fig.savefig(folder/(name+'.svg'),bbox_inches='tight');plt.close(fig)

def figures(out,reference,validation,evaluation,results,effects,wm,batches,rollout,nstar):
    f=out/'figures';f.mkdir(exist_ok=True);paper=out/'paper';paper.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'})
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
    for i,response in enumerate(['short','long']):
        for j,kind in enumerate(['DDQN','Dyna']):
            ax=axes[i,j]
            for df,label,color,style in [(validation,'Selection validation','#087f8c','-'),(reference,'Reference test (not selected)','#9ca3af','--')]:
                g=df[(df.response==response)&(df.kind==kind)].groupby('n').AUC.agg(['mean','std']).reindex(NS)
                ax.errorbar(NS,g['mean'],yerr=g['std'],fmt='o',linestyle=style,color=color,label=label,capsize=3)
            ax.set(xscale='log',xticks=NS,title=f'{response} / {kind}',ylabel='Coarse AUC / 60,000 (higher is better)');ax.set_xticklabels(NS);ax.grid(alpha=.15)
            if response=='long' and kind=='Dyna':
                ax.axvline(nstar,color='#cf4b22',alpha=.5);ax.text(nstar,.97,f' n*={nstar}',color='#a33a1a',transform=ax.get_xaxis_transform(),va='top')
            if i==0 and j==0:ax.legend(fontsize=8)
    fig.suptitle(f'Post-hoc sensitivity; {reference.seed.nunique()} exploration seeds, separate validation selection',y=1.015)
    savefig(fig,f,'01_n_sensitivity')
    fig,axes=plt.subplots(1,2,figsize=(13,4.5),sharey=True)
    labels=dict(A='A DDQN n1',B=f'B DDQN n{nstar}',C='C Dyna n1',D=f'D Dyna n{nstar}')
    for ax,response in zip(axes,['short','long']):
        for arm in 'ABCD':
            g=evaluation[(evaluation.response==response)&(evaluation.arm==arm)].groupby(['seed','step']).reward_per_minute.mean().groupby('step').agg(['mean','std'])
            ax.plot(g.index,g['mean'],label=labels[arm],color=COLORS[arm],marker='.',linewidth=1.6);ax.fill_between(g.index,g['mean']-g['std'],g['mean']+g['std'],color=COLORS[arm],alpha=.1)
        ax.set(title=response,xlabel='Factual target interactions (minutes)',ylabel='Holdout reward / minute');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Fresh training seeds: dense observed checkpoints; mean ± sample SD')
    savefig(fig,f,'02_confirmation_learning')
    names=['H1_long_D-C','H2_response_interaction','B-A_short','B-A_long','coupling_short','coupling_long','D-E_long','D-F_long','D-G_long']
    fig,ax=plt.subplots(figsize=(12,5));primary=effects[(effects.metric=='dense_AUC')&effects.contrast.isin(names)]
    for i,name in enumerate(names):
        g=primary[primary.contrast==name].sort_values('seed');x=i+np.linspace(-.15,.15,len(g));ax.scatter(x,g.effect,s=45,color=['#2563eb','#d97706','#0f916d'][:len(g)],zorder=3)
        ax.errorbar(i,g.effect.mean(),yerr=g.effect.std(ddof=1),fmt='_',color='black',capsize=5,markersize=17)
    from matplotlib.lines import Line2D
    seed_labels=sorted(primary.seed.unique())
    ax.legend(handles=[Line2D([0],[0],marker='o',linestyle='',color=color,label=str(seed)) for seed,color in zip(seed_labels,['#2563eb','#d97706','#0f916d'])],title='Training seed',loc='best',fontsize=8,ncol=3)
    ax.axhline(0,color='grey',linewidth=1);ax.set_xticks(range(len(names)),names,rotation=25,ha='right');ax.set_ylabel('Paired dense-AUC difference');ax.set_title('Each dot = one learning seed; black mean ± sample SD (n=3)');ax.grid(axis='y',alpha=.15)
    savefig(fig,f,'03_paired_effects')
    fig,ax=plt.subplots(figsize=(10,4.8))
    for arm in 'CDEFG':
        g=evaluation[(evaluation.response=='long')&(evaluation.arm==arm)].groupby(['seed','step']).reward_per_minute.mean().groupby('step').agg(['mean','std'])
        ax.plot(g.index,g['mean'],marker='.',label={'C':'C TD1 adaptive','D':'D pretrained adaptive','E':'E pretrained frozen','F':'F random adaptive','G':'G extra factual replay'}[arm],color=COLORS[arm]);ax.fill_between(g.index,g['mean']-g['std'],g['mean']+g['std'],color=COLORS[arm],alpha=.08)
    ax.set(xlabel='Factual target minutes',ylabel='Holdout reward / minute',title=f'Long response ablations, common n*={nstar}; 3 fresh seeds');ax.legend(fontsize=8);ax.grid(alpha=.15)
    savefig(fig,f,'04_long_ablations')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    probe=wm[(wm.probe=='target_probe')&(wm.action==-1)&(wm.target=='Ti')&(wm.response=='long')&(wm.phase!='grid')]
    for arm in 'CDEF':
        g=probe[probe.arm==arm]
        if len(g):
            v=g.groupby('stage').MAE.agg(['mean','std']).sort_index();axes[0].plot(v.index,v['mean'],marker='.',label=arm,color=COLORS[arm])
    axes[0].set(yscale='log',xlabel='Factual target minutes',ylabel='Common probe Ti MAE (°C)',title='Prediction accuracy is a separate outcome');axes[0].legend()
    fresh=batches[(batches.phase!='grid')&(batches.response=='long')&batches.kind.isin(list('CDEFG'))]
    for arm in 'CDEFG':
        g=fresh[fresh.kind==arm];axes[1].scatter(g.gradient_cosine,g.extra_gradient_norm/(g.real_gradient_norm+1e-12),s=22,alpha=.55,label=arm,color=COLORS[arm])
    axes[1].axvline(0,color='grey',linewidth=.7);axes[1].set(yscale='log',xlabel='Cosine(real, additional branch)',ylabel='Additional / real gradient norm',title='Actual prespecified batches, beta=1');axes[1].legend()
    savefig(fig,f,'05_WM_and_gradients')
    fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True)
    for i,response in enumerate(['short','long']):
        for j,target in enumerate(['Ti','Tb']):
            ax=axes[i,j]
            for label,color in [('WM0','#9ca3af'),('D_final','#087f8c')]:
                for mode,ls in [('teacher_forced','--'),('free_running','-')]:
                    g=rollout[(rollout.response==response)&(rollout.target==target)&(rollout.model==label)&(rollout['mode']==mode)].sort_values('horizon')
                    ax.plot(g.horizon,g.trajectory_MAE,marker='.',linestyle=ls,color=color,label=f'{label} {mode}')
            ax.set(yscale='log',title=f'{response} / {target}',ylabel='Trajectory MAE (°C; log scale)',xticks=[1,3,5,10,20,30],xlabel='Prediction horizon (minutes)');ax.grid(alpha=.15)
            if i==0 and j==0:ax.legend(fontsize=7)
    fig.suptitle('Evaluation-only predictions: same factual origins/actions; no policy comparison',y=1.01)
    savefig(fig,f,'06_WM_rollouts')
    import shutil
    for name in ['01_n_sensitivity','02_confirmation_learning','03_paired_effects','04_long_ablations']:
        for ext in ['png','pdf','svg']:shutil.copy2(f/(name+'.'+ext),paper/(name+'.'+ext))


def generate(out):
    out=Path(out).resolve();tick=time.perf_counter();cfg=read(out/'config.json');decision=read(out/'timing_decision_frozen.json');selection=read(out/'selection_frozen.json');nstar=selection['n_star'];statuses=read(out/'run_status.json');validation=read(out/'validation.json')
    assert validation['status']=='pass'
    reference=pd.read_csv(out/'grid_reference_AUC.csv');val=pd.read_csv(out/'selection_input_validation.csv')
    evals=[];wm=[];batches=[];hrows=[];cost=[];allstatus=[]
    for s in statuses:
        f=absolute(Path(s['folder']));basecols=dict(seed=s['seed'],response=s['response'],arm=s['arm'],kind=s['kind'],n=s['n'],phase=s['phase'],origin=s['origin'])
        allstatus.append(dict(**basecols,status=('cached_complete' if s['origin']=='cached' else 'new_complete') if s['status']=='complete' else s['status'],factual_steps=s['step'],path=str(f),new_interactions=s['new_interactions']))
        if s['phase']!='grid':
            e=pd.read_csv(f/'evaluation.csv');evals.append(e)
        if s['kind'] in ['Dyna','C','D','E','F']:
            z=pd.read_csv(f/'WM_metrics.csv');
            if s['origin']=='cached':z['stage']=z.stage.map({'target0':0,'midpoint':30000,'final':60000})
            for k,v in basecols.items():z[k]=v
            wm.append(z)
        if s['origin']=='new':
            z=pd.read_csv(f/'batch_diagnostics.csv')
            for k,v in basecols.items():z[k]=v
            batches.append(z)
            for h,count in s['horizon_histogram'].items():hrows.append(dict(**basecols,m=int(h),count=count,gamma_m=.99**int(h),gamma_n=.99**s['n'],coverage='all actual training batches'))
            cost.append(dict(**basecols,**s['counts'],model_planning_backward=s['counts']['planning_backward'] if s['kind']!='G' else 0,additional_factual_backward=s['counts']['planning_backward'] if s['kind']=='G' else 0,target_interactions=s['new_interactions'],sampled_factual_reward_terms=s['sampled_reward_terms'],additional_factual_rows=s['counts']['planning_backward']*64 if s['kind']=='G' else 0,WM_factual_fit_rows=s['counts']['WM_gradients']*128,extra_diagnostic_backwards=s['extra_diagnostic_backwards'],cell_wall_seconds=s['worker_wall_seconds']))
    pd.DataFrame(allstatus).to_csv(out/'cell_status.csv',index=False);evaluation=pd.concat(evals,ignore_index=True);evaluation.to_csv(out/'confirmation_holdout_evaluation.csv',index=False)
    results=metrics(evaluation);results.to_csv(out/'confirmation_seed_metrics.csv',index=False)
    summary=results.groupby(['response','arm'])[[k for k in results.columns if k not in ['response','arm','seed']]].agg(['mean','std']);summary.to_csv(out/'confirmation_summary.csv')
    contrasts=confirmation_contrasts(results);contrasts.to_csv(out/'confirmation_paired_seed.csv',index=False)
    csummary=summarize(contrasts,['metric','contrast'],'effect');csummary.to_csv(out/'confirmation_paired_summary.csv',index=False)
    grideffects=grid_contrasts(reference);grideffects.to_csv(out/'grid_reference_paired_seed.csv',index=False);summarize(grideffects,['n','contrast'],'effect').to_csv(out/'grid_reference_paired_summary.csv',index=False)
    gv=grid_contrasts(val);gv.to_csv(out/'grid_validation_paired_seed.csv',index=False);summarize(gv,['n','contrast'],'effect').to_csv(out/'grid_validation_paired_summary.csv',index=False)
    both=pd.concat([reference,val]);both.groupby(['evaluation','response','kind','n']).AUC.agg(['count','mean','std']).reset_index().to_csv(out/'grid_AUC_summary.csv',index=False)
    pd.DataFrame(selection['rows']).to_csv(out/'n_selection_table.csv',index=False)
    wmdf=pd.concat(wm,ignore_index=True);wmdf.to_csv(out/'WM_metrics_all.csv',index=False)
    batchdf=pd.concat(batches,ignore_index=True);cached=pd.read_csv(out/'cached_batch_diagnostics.csv');cached['phase']='grid';cached['origin']='cached';cached['arm']=cached.kind+'_n'+cached.n.astype(str)
    batchdf=pd.concat([batchdf,cached],ignore_index=True);batchdf.to_csv(out/'batch_diagnostics_all.csv',index=False)
    pd.DataFrame(hrows).to_csv(out/'actual_horizon_histograms.csv',index=False);pd.DataFrame(cost).to_csv(out/'new_cell_compute_costs.csv',index=False)
    rollout=pd.read_csv(out/'WM_rollout_diagnostics.csv');figures(out,reference,val,evaluation,results,contrasts,wmdf,batchdf,rollout,nstar)
    primary=csummary[csummary.metric=='dense_AUC'];paper=out/'paper';table=summary.reset_index();table.to_csv(paper/'table_confirmation.csv',index=False);primary.to_csv(paper/'table_paired_effects.csv',index=False);(paper/'table_paired_effects.md').write_text(md_table(primary))
    ab=results[(results.response=='long')&results.arm.isin(list('DEFG'))].groupby('arm').agg(n=('seed','count'),dense_AUC_mean=('dense_AUC','mean'),dense_AUC_SD=('dense_AUC','std'),final_reward=('final_reward_per_minute','mean'),band_fraction=('final_band_fraction','mean')).reset_index()
    ab.to_csv(paper/'table_long_ablation.csv',index=False);(paper/'table_long_ablation.md').write_text(md_table(ab))
    # Explicitly retain old third exploration seed and frozen n10 as references only.
    old=ROOT/'runs/thermal_response/20261017_064239';pd.read_csv(old/'results_seed.csv').to_csv(out/'old_n1_n10_all3seeds_reference_only.csv',index=False)
    completion=read(out/'worker_completion.json');diag=read(out/'diagnostics_provenance.json');fixtures=read(out/'pytest_result.json');related=read(out/'pytest_related_result.json');assert related['status']=='pass'
    train_cost=pd.DataFrame(cost);totals={k:int(train_cost[k].sum()) for k in ['Q_Adam','real_backward','planning_backward','model_planning_backward','additional_factual_backward','imagined_transitions','WM_gradients','target_interactions','sampled_factual_reward_terms','additional_factual_rows','WM_factual_fit_rows','extra_diagnostic_backwards']}
    full_counts=pytest_counts(out/'pytest.xml');related_counts=pytest_counts(out/'pytest_related.xml')
    prior_related=[dict(receipt=f.name,**read(f)) for f in sorted(out.glob('pytest_related_*_result.json'))]
    best1=[r['response']+'/'+r['kind'] for r in selection['rows'] if r['n_best']==1]
    ddqn_mismatch=[dict(response=r['response'],validation_best_n=r['n_best'],common_n=nstar) for r in selection['rows'] if r['kind']=='DDQN' and r['n_best']!=nstar]
    smoke=read(out/'actual_smoke_validation.json') if (out/'actual_smoke_validation.json').exists() else {}
    profile_counts={k:sum(s['counts'][k] for s in decision['results']) for k in decision['results'][0]['counts']}
    ledger=dict(prior_related_pytest=prior_related,selection_score_comparison='exact n decisions; atol1e-14/rtol1e-13 only for CSV-roundtrip score validation, observed max5.55e-17; selector unchanged',full_test_counts=full_counts,related_test_counts=related_counts,raw_planning_backward_field='combined_update additional branch: model_planning_backward and additional_factual_backward separate G factual from model-generated branches',full_repository_pytest=fixtures,related_pytest=related,full_repository_fixture_nonthermal_queries=None,full_repository_fixture_note='nonthermal framework fixture queries were not globally instrumented; not included in scientific query totals',profile_included_in_summed_worker=True,early_actual_smoke=smoke,new_worker_environment_queries=completion['environment_queries'],profile_environment_queries={'profile':8000},validator_environment_queries=validation['environment_queries'],diagnostic_environment_queries=diag['environment_queries'],fixture_thermal_environment_queries=fixtures['thermal_fixture_queries'],new_training_compute=totals,new_source_pretrain_gradients=6*3000,profile_compute=profile_counts,diagnostic_prediction_compute=diag['cost'],validator_manual_autograd=validation['manual_autograd'],validator_diagnostic_forward_rows=validation['diagnostic_forward_rows'],validator_manual_Q_forward_rows=validation['manual_Q_forward_rows'],validator_manual_Q_forward_calls=validation['manual_Q_forward_calls'],validator_WM_prediction_rows=validation['WM_prediction_rows'],validator_optimizer_steps=0,planning_environment_queries=0,imagined_chains=0,worker_seconds=completion['summed_worker_seconds'],worker_cap_seconds=21600,profile_seconds=sum(r['worker_wall_seconds'] for r in decision['results']),validator_seconds=validation['wall_seconds'],pytest_seconds=fixtures['seconds'],prediction_diagnostic_seconds=diag['wall_seconds'],report_seconds=time.perf_counter()-tick,preparation_seconds=(datetime.fromisoformat(read(out/'preflight.json')['created'])-datetime.strptime(out.name,'%Y%m%d_%H%M%S').replace(tzinfo=ZoneInfo('Asia/Seoul'))).total_seconds(),old_reused_cost='cached16 target960000 and original reference evaluation230400; reuse only, not new cost; selected old source4x20000 and pretrain4x3000',old_entire_experiment_ledger=read(old/'query_compute_ledger.json'),worker_receipts=read(out/'worker_receipts.json'))
    write(out/'query_compute_ledger.json',ledger)
    effects_dict={r['contrast']:dict(mean=r['mean'],sample_SD=r['sample_SD'],n=int(r['n']),positive=int(r['positive'])) for _,r in primary.iterrows()}
    brief=dict(validation_n_best_1=best1,DDQN_own_best_mismatch=ddqn_mismatch,full_test_counts=full_counts,related_test_counts=related_counts,n_candidates=NS,exploration_seeds=decision['exploration_seeds'],confirmation_seeds=cfg['confirmation_seeds'],n_star=nstar,selection=selection['rows'],grid_cells=32*len(decision["exploration_seeds"]),cached_cells=8*len(decision["exploration_seeds"]),new_training_cells=len(cost),confirmation_cells=24,ablation_cells=9,contrasts=effects_dict,WM_actual_adaptation=True,planning_horizon=1,planning_environment_queries=0,imagined_chains=0,limitations=['post-hoc sensitivity after original n1/n10 outcomes','only2 exploration and3 confirmation learning seeds; descriptive paired mean/SD','fresh learner seeds do not make overlapping reset episodes independent','fully observed stationary thermal lag; transient and pulse amplitude both change','uncorrected off-policy n-step; no energy/switch penalty','hybrid known phase/reward; no long-planning policy control','WM accuracy and control AUC are separate outcomes'],worker_seconds=completion['summed_worker_seconds'],validation='pass',protected_files=validation['protected_files'],changed_protected_files=0)
    write(out/'eli5_summary.json',brief)
    def effect_text(name):
        r=effects_dict[name];return f'{r["mean"]:+.6f} ± {r["sample_SD"]:.6f} (양수 {r["positive"]}/{r["n"]})'
    h1=effects_dict['H1_long_D-C'];h2=effects_dict['H2_response_interaction']
    h1_reading=('이번 새 seed에서는 long Dyna n*의 TD1 대비 평균 이득이 관측되지 않았다.' if h1['mean']<0 else '이번 새 seed에서 long Dyna n*의 TD1 대비 평균 차이는 양수였다.' if h1['mean']>0 else '이번 새 seed에서 long Dyna n*의 TD1 대비 평균 차이는0이었다.')
    h2_reading=('Long에서 이득이 더 크다는 interaction도 음수였다.' if h2['mean']<0 else 'Long에서 이득이 더 크다는 interaction 평균은 양수였다.' if h2['mean']>0 else 'Long−short interaction 평균은0이었다.')
    lines=[f'# Thermal n-sweep 후속 실험 — 공통 n*={nstar}',f'\n생성: {datetime.now(ZoneInfo("Asia/Seoul")).isoformat()}\n',
        '기존 n1/n10 결과를 본 뒤 추가한 사후 민감도 분석이다. 원래 사전 등록 실험이 아니다. 새 grid·선택·예산 규칙은 amendment_frozen.json에, timing-only 2-seed 선택은 timing_decision_frozen.json에 동결했다. 원본 manifest와 기존 27개 결과는 보존했다.',
        f'\nn 후보 {NS}, 탐색 seed {decision["exploration_seeds"]}, 새 확인 seed {cfg["confirmation_seeds"]}. Grid{32*len(decision["exploration_seeds"])}=캐시{8*len(decision["exploration_seeds"])}+신규{24*len(decision["exploration_seeds"])}, 확인24+ablation9, 총 신규{24*len(decision["exploration_seeds"])+33}개 모두60,000분. 20261027의 선택 포함 여부는 timing decision의 exploration_seeds를 따른다. 이번2seed fallback에서는 별도 참고표에만 남겼다. 누락/partial/failed0.',
        '\n## 선택과 분리된 평가\n',md_table(pd.DataFrame(selection['rows'])),
        f'\n공통 n*={nstar}는 long Dyna의 n_plus다. `selection_input_validation.csv`의 학습 seed 평균 coarse AUC만 사용했고 동률은 작은 n이다. 930001..930010 validation과 940001..940010 holdout은 실제 reset namespace와 초기 벡터 충돌0을 확인했다. Source train/val 및 threshold trajectory는 학습 seed의 연속 reset 규칙 때문에 일부 공유되며 독립 episode라고 세지 않는다. 새 확인 seed는 기존 target 학습 status에 없었다.',
        f'\n이번 validation에서 n_best=1인 조합은 {best1}다. 해당 조합에서는 n>1이 TD1을 이기지 못했다. DDQN own-best와 공통 n*가 다른 조합은 {ddqn_mismatch}다. n_plus는 그 경우에도 개선을 보장하지 않는 n>1 후보다. DDQN 자체 n_best와 공통 n*가 다르면 각자 튜닝한 pipeline 우위가 아닌 동일-n 통제다. Reference test72001..72010은 보고용이며 selector 입력이 아니다.',
        '\n선택 CSV 왕복 변환에서 short Dyna 평균의 마지막 자리가5.55e-17 달라졌다. 검증기는 n 결정/role/입력SHA를 정확히 검사하고 점수 재계산에만 atol1e-14/rtol1e-13을 허용한다. 실제 selector·frozen 선택파일·학습·n*는 바꾸지 않았다. 관련 회귀를 추가했다.',
        '\n## 새 seed의 주 결과\n',md_table(primary),
        f'\nH1 long D−C: {effect_text("H1_long_D-C")}. H2 long−short interaction: {effect_text("H2_response_interaction")}. Coupling long `(D−C)−(B−A)`: {effect_text("coupling_long")}. 서로 다른 질문이며 하나의 양수를 다른 효과의 증거로 대체하지 않는다.',
        f'\n{h1_reading} {h2_reading} 이는 동결한 공통 n*와 세 learner seed에서의 기술 결과이며 n-step 전체나 모든 물리적 응답시간의 효과를 확정하지 않는다.',
        '\n반복 단위는 학습 seed3개다. 표는 paired mean±sample SD, 실제 complete pair 수와 방향을 보여 준다. p-value/CI는 계산하지 않았다. 평가 episode/분/imagined row를 독립 반복으로 세지 않는다. Dense AUC는 11개 실제 checkpoint, coarse는 원래6개, early는0..15000의 실제 dense 지점이다. 최종60,000 checkpoint만 endpoint로 사용했다.',
        '\nDense/coarse/early/final은 서로 다른 관측 요약이다. 특히 초기500~4000분의 실제 평가를 포함한 dense AUC는6개 coarse 지점 사이의 급락을 반영한다. 최종 reward 차이를 학습곡선 AUC 차이와 혼동하지 않는다. 아래는 같은 seed의 H1/H2를 정의별로 다시 계산한 값이며 결과에 따라 주 지표를 바꾸지 않았다.',
        md_table(csummary[csummary.contrast.isin(['H1_long_D-C','H2_response_interaction'])]),
        '\n## Long ablation\n',md_table(ab),
        f'\nD−E: {effect_text("D-E_long")}; D−F: {effect_text("D-F_long")}; D−G: {effect_text("D-G_long")}. E는 pretrained WM/optimizer 동결, F는 source-train delta std를 공유하되 별도 RNG random 가중치에서 factual 적응, G는 WM 없는 추가 factual TD1 batch다. 모두 같은 Q0/빈 optimizer·replay/관련 RNG, beta1/K1/batch64/clip 뒤 단일 Adam이다. G는 WM 사전학습·적응의 wall time까지 맞춘 통제가 아니다. 효과는 long/선택된 n*에 조건부다.',
        '\n## 실제 작동·예측 진단\n',
        '`actual_horizon_histograms.csv`는 신규 학습의 모든 batch에서 m과 gamma^m을 집계한다. n=100도240분 TimeLimit 근처에서는 m<100이다. Pending suffix는 제외하며 실제 final observation으로 bootstrap한다. Natural terminal과 TimeLimit mask를 구분한다. 실제 factual reward term 사용량은 반복 사용량이며 새 독립 데이터가 아니다.',
        '\n`batch_diagnostics_all.csv`는 실제 첫 update512 및 고정 checkpoint 직후 update의 reward/bootstrap/target/TDerror, age/episode 위치, real/추가/합산 gradient norm·cosine·clip을 보존한다. 추가 backward0이며 RNG/optimizer/replay를 건드리지 않는 저장 trace 요약이다. 캐시는 원래 기록된512/30000/60000만 사용했고 다른 시각은 NA다. 진단에서 큰 gradient나 반대 cosine이 보여도 단일 원인으로 확정하거나 beta를 조절하지 않았다.',
        '\n`WM_metrics_all.csv`는 공통 source validation/target probe의 Ti/Tb native MAE와 action별 행 수다. 신규 WM parameter L2/optimizer step/factual fit rows는 각 cell `WM_diagnostics.csv`에 있다. E 변화0, adaptive 실제 변화>0, F 초기 가중치 차이를 validator로 확인했다. Probe는 fit·scale·n 선택에 쓰지 않았다. 같은-state 양 행동 정답이 없어 action-rank accuracy는 NA다.',
        '\n`WM_rollout_diagnostics.csv`는 첫 새 seed의 기존 연속 target probe에서 30분 정답이 모두 있는 동일 origin과 저장 action을 사용했다. H1/3/5/10/20/30의 teacher-forced1-step과 자신의 예측을 재입력하는 free-run을 trajectory/endpoint/reward MAE로 분리했다. 환경 query0, fit0이며 실제 planning은 끝까지1-step이다. 오차 양상으로 긴 model-planning 정책보다 제어가 우수하다고 주장하지 않는다.',
        '\n## 비용·검증·한계\n',
        f'신규 target interaction {totals["target_interactions"]:,}; source120,000/probe6,000; Q Adam {totals["Q_Adam"]:,}; 온라인 WM gradient {totals["WM_gradients"]:,}; source pretrain18,000; imagined rows {totals["imagined_transitions"]:,}. 비용별 환경 query/gradient/forward/시간과 재사용 과거 비용은 query_compute_ledger.json에 구분했다. Worker {completion["summed_worker_seconds"]:.1f}초/21,600초, validator {validation["wall_seconds"]:.1f}초, pytest {fixtures["seconds"]:.1f}초. Profile·설정 준비·보고/HTML·전체 elapsed는 worker와 구분한다.',
        f'\n관련 회귀 {related_counts}. 전체 저장소 회귀 {full_counts}. 이번 실행의10개 실패는 notebook·subprocess import7개, MC seed11 truncation1개, NumPy bool 변환2개다. 후자3개는 신규 실험 파일이 없는 HEAD archive에서도 재현했고 core/example119개 SHA가 같았다. 이번 범위 밖 기존 framework/PPO/notebook을 수정하지 않았다. 실패 로그와 baseline_failure_reproduction.json을 보존했다.',
        f'\n실제 validator {validation["conditions"]}/{validation["conditions"]} pass: 모든 후보 실제 target/endpoint lineage, 독립 gradient/수동 Adam, factual-only WM, frozen/random/G, selector 분리, n* 공통성, checkpoint별 평가 비간섭과 최종 action SHA/return 재현. 보호 파일 {validation["protected_files"]}개 SHA 변경0. 전체 pytest 결과는 pytest.xml/pytest_result.json을 따른다.',
        '\nFully observed TD1은 유효한 target이다. 이 환경은 pure dead-time 인과 실험이 아니고 Cb가 pulse 크기/형태도 바꾼다. Source→stationary target 이전 적응이며 학습 도중 환경변화 실험이 아니다. Reward에 energy/switching 비용이 없다. Off-policy 보정 없이 큰 n의 탐색 trajectory 영향도 포함한다. Known phase/reward hybrid WM이며 source/hyperparameter 비용을 숨긴 sample complexity 감소를 주장하지 않는다. 예측 MAE 감소가 제어 향상을 대신하지 않는다.',
        '\nWorker 합계에는 profile이 포함되며 profile_seconds는 그 부분집합이다. 별도 시간 항목을 중복 합산하지 않는다. 전체 회귀의 비thermal fixture 환경 질의는 전역 계측하지 않아 NA이며 scientific source/train/eval/query 비용과 구분한다.',
        '\n## 재현\n',
        '저장소 루트에서 기존 Python runtime 및 `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2`를 사용한다.\n\n```sh\npython -m experiments.thermal_sweep prepare\npython -m experiments.thermal_sweep profile --run NEW_RUN\npython -m experiments.thermal_sweep worker --run NEW_RUN\npython -m experiments.validate_thermal_sweep --tests-only --run NEW_RUN\npython -m experiments.validate_thermal_sweep --run NEW_RUN\npython -m experiments.thermal_sweep_diagnostics --run NEW_RUN\npython -m experiments.thermal_sweep_report --run NEW_RUN\npython notebooks/benchmarks/execute_thermal_sweep.py --run NEW_RUN\n```\n\n완료 cell은 재학습하지 않는다. Notebook/HTML/그림은 저장 CSV/JSON/PNG만 읽고 새 model load/inference/env step을 실행하지 않는다. PNG 시각 검수와 HTML 구조/실행 검증 범위는 delivery_validation.json에 기록한다. 논문 DOCX·API·장치·push 작업은0이다.',
        '\n## 문헌과 주장 범위\n',
        '[Sutton/Barto Ch7](https://www.incompleteideas.net/book/bookdraft2018mar21.pdf)의 n-step 정의를 따르되 on-policy 보장을 현재 off-policy DDQN에 적용하지 않는다. 지정 PDF는 이번 web 조회에서 timeout/502로 본문을 재확보하지 못했다. [Fedus et al.2020](https://proceedings.mlr.press/v119/fedus20a.html)의 replay capacity/ratio와 uncorrected n-step에 대한 실험 및 [Agarwal et al.2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html)의 few-run 평가 불확실성은 통제 설계의 참고이며 이 benchmark 성능·최적 n의 보장이 아니다.'
    ]
    (out/'report.md').write_text('\n'.join(lines))
    captions='\n'.join([f'01: All eight nominal n, {reference.seed.nunique()} exploration learning seeds, validation selector separated from reference test; error bars sample SD.','02: 3 fresh learner seeds, same common n* in both responses and algorithms; dense measured checkpoints, bands sample SD.','03: Paired differences, each dot one learning seed; mean/sample SD, no inferential p values.','04/table_long_ablation: Long only, common n*, 3 fresh seeds; G matches Q updates/additional batch, not WM wall compute.','All analyses follow a post-hoc amendment relative to the original n1/n10 experiment; no policy ranking of longer model rollout.'])
    (paper/'captions.md').write_text(captions)
    write(out/'report_generation.json',dict(status='pass',seconds=time.perf_counter()-tick,environment_steps=0,new_inference=0,new_fits=0,embedded_figures=6))
    print(dict(status='complete',n_star=nstar,contrasts=effects_dict),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();generate(a.run)
