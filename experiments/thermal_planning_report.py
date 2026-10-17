"""Saved-results-only factorial analysis and scientific plots: no model/env import."""
import argparse
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import time,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .thermal_sweep_report import metrics,md_table,pytest_counts

ROOT=Path(__file__).resolve().parents[1]
ARMS={'DDQN1':(1,0,'A'),'DDQN10':(10,0,'B'),'R1P1':(1,1,'C'),'R10P1':(10,1,'D'),'R1P10':(1,10,None),'R10P10':(10,10,None)}
COLORS={'DDQN1':'#9ca3af','DDQN10':'#a16207','R1P1':'#0284c7','R10P1':'#08916d','R1P10':'#db2777','R10P10':'#7c3aed'}
read=lambda p:json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x)))
def contrasts(data):
    rows=[]
    for evaluation in data.evaluation.unique():
        for metric in ['dense_AUC','coarse_AUC','early_AUC','final_reward_per_minute','final_band_fraction','final_Ti_MAE','final_ON_minutes','final_max_consecutive_ON']:
            for seed in sorted(data.seed.unique()):
                d=data[(data.seed==seed)&(data.evaluation==evaluation)].set_index(['response','arm'])[metric]
                effects={}
                for response in ['long','short']:
                    def diff(a,b,label):
                        if (response,a) in d and (response,b) in d:effects[label+'_'+response]=float(d[response,a]-d[response,b])
                    diff('R10P10','R10P1','Delta_P10');diff('R10P10','R1P10','real_effect_P10');diff('R1P10','R1P1','Delta_P10_real1');diff('R10P1','R1P1','real_effect_P1');diff('R10P10','DDQN10','R10P10_minus_DDQN10');diff('R10P10','R1P1','R10P10_minus_R1P1')
                    if all(k+'_'+response in effects for k in ['Delta_P10','Delta_P10_real1']):effects['interaction_2x2_'+response]=effects['Delta_P10_'+response]-effects['Delta_P10_real1_'+response]
                for hp in [1,10]:
                    if all('real_effect_P'+str(hp)+'_'+r in effects for r in ['long','short']):effects['real_effect_response_interaction_P'+str(hp)]=effects[f'real_effect_P{hp}_long']-effects[f'real_effect_P{hp}_short']
                for name,v in effects.items():rows.append(dict(evaluation=evaluation,seed=int(seed),metric=metric,contrast=name,effect=v))
    return pd.DataFrame(rows)


def summary(data):
    return data.groupby(['evaluation','metric','contrast']).effect.agg(n_seeds='count',mean='mean',sample_SD='std',positive=lambda v:int((v>0).sum())).reset_index()

def savefig(fig,folder,name):
    fig.tight_layout()
    for ext in ['png','pdf','svg']:fig.savefig(folder/(name+'.'+ext),dpi=155,bbox_inches='tight')
    plt.close(fig)

def figures(out,evaluation,effects,batches,costs,rollout):
    folder=out/'figures';folder.mkdir(exist_ok=True);plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    primary=evaluation[evaluation.evaluation=='new_evaluation']
    fig,axes=plt.subplots(1,2,figsize=(13,4.7),sharey=True)
    for ax,response in zip(axes,['short','long']):
        for arm in ARMS:
            g=primary[(primary.response==response)&(primary.arm==arm)].groupby(['seed','step']).reward_per_minute.mean().groupby('step').agg(['mean','std'])
            if not len(g):continue
            ax.plot(g.index,g['mean'],label=arm,color=COLORS[arm],linestyle='--' if arm.startswith('DDQN') else '-',marker='.',linewidth=1.5)
            ax.fill_between(g.index,g['mean']-g['std'],g['mean']+g['std'],alpha=.07,color=COLORS[arm])
        ax.set(title=response,xlabel='Factual target minutes',ylabel='New-list reward / minute');ax.grid(alpha=.15);ax.legend(fontsize=8,ncol=2)
    fig.suptitle('Post-hoc same learner seeds: real horizon × model planning horizon; mean ± SD')
    savefig(fig,folder,'01_factorial_learning')
    fig,axes=plt.subplots(1,2,figsize=(13,4.7),sharey=True)
    for ax,response in zip(axes,['short','long']):
        for arm in ['R1P1','R10P1','R1P10','R10P10']:
            g=primary[(primary.response==response)&(primary.arm==arm)&(primary.step<=6000)].groupby(['seed','step']).reward_per_minute.mean().groupby('step').agg(['mean','std'])
            if not len(g):continue
            ax.plot(g.index,g['mean'],marker='o',label=arm,color=COLORS[arm]);ax.fill_between(g.index,g['mean']-g['std'],g['mean']+g['std'],alpha=.09,color=COLORS[arm])
        ax.set(title=response,xlabel='First 6,000 factual minutes',ylabel='New-list reward / minute');ax.grid(alpha=.15);ax.legend(fontsize=8)
    fig.suptitle('Measured dense early checkpoints; no interpolation of old evaluations')
    savefig(fig,folder,'02_early_learning')
    names=['Delta_P10_long','Delta_P10_short','real_effect_P10_long','real_effect_P10_short','interaction_2x2_long','interaction_2x2_short','real_effect_response_interaction_P10']
    fig,ax=plt.subplots(figsize=(13,5));d=effects[(effects.evaluation=='new_evaluation')&(effects.metric=='dense_AUC')]
    for i,name in enumerate(names):
        g=d[d.contrast==name].sort_values('seed');ax.scatter(i+np.linspace(-.14,.14,len(g)),g.effect,color=['#2563eb','#d97706','#0f916d'][:len(g)],s=42,zorder=3)
        if len(g):ax.errorbar(i,g.effect.mean(),yerr=g.effect.std(ddof=1) if len(g)>1 else 0,fmt='_',color='black',capsize=5,markersize=15)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([0],[0],marker='o',linestyle='',color=c,label=str(s)) for c,s in zip(['#2563eb','#d97706','#0f916d'],sorted(d.seed.unique()))],title='Reused learner seed',fontsize=8,ncol=3)
    ax.axhline(0,color='grey');ax.set_xticks(range(len(names)),names,rotation=27,ha='right');ax.set_ylabel('Paired dense-AUC difference');ax.set_title('Same three learner seeds; each dot one seed, black mean ± sample SD');ax.grid(axis='y',alpha=.15)
    savefig(fig,folder,'03_paired_effects')
    fig,axes=plt.subplots(1,2,figsize=(12,4.7))
    for arm in ['R1P10','R10P10']:
        g=batches[batches.arm==arm];axes[0].scatter(g.gradient_cosine,g.extra_gradient_norm/(g.real_gradient_norm+1e-12),alpha=.5,label=arm,color=COLORS[arm],s=23)
    axes[0].axvline(0,color='grey',linewidth=.8);axes[0].set(yscale='log',xlabel='Cosine(real, planning)',ylabel='Planning / real gradient norm',title='Actual fixed diagnostic batches');axes[0].legend(fontsize=8)
    groups=costs.groupby('arm')[['rollout_origins','model_transitions','planning_targets']].sum();x=np.arange(len(groups))
    for i,name in enumerate(['rollout_origins','planning_targets','model_transitions']):axes[1].bar(x+(i-1)*.24,groups[name]/1e6,width=.24,label=name)
    axes[1].set_xticks(x,groups.index,rotation=12);axes[1].set(ylabel='Millions of rows (all cells)',title='Targets remain one per origin; model steps increase');axes[1].legend(fontsize=8)
    savefig(fig,folder,'04_gradients_and_cost')
    fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True)
    for i,response in enumerate(['short','long']):
        for j,target in enumerate(['Ti','Tb']):
            ax=axes[i,j]
            for arm in ['WM0','R10P1','R1P10','R10P10']:
                for mode,ls in [('teacher_forced','--'),('free_running','-')]:
                    g=rollout[(rollout.response==response)&(rollout.target==target)&(rollout.arm==arm)&(rollout['mode']==mode)&(rollout.checkpoint==(0 if arm=='WM0' else 60000))].sort_values('horizon')
                    if len(g):ax.plot(g.horizon,g.trajectory_MAE,marker='.',color='#9ca3af' if arm=='WM0' else COLORS[arm],linestyle=ls,label=f'{arm} {mode}')
            ax.set(yscale='log',title=f'{response} / {target}',xlabel='Prediction horizon',ylabel='Factual-action trajectory MAE (°C)',xticks=[1,3,5,10,20,30]);ax.grid(alpha=.15)
            if i==0 and j==0:legend_handles,legend_labels=ax.get_legend_handles_labels()
    fig.legend(legend_handles,legend_labels,loc='lower center',bbox_to_anchor=(.5,-.07),ncol=4,fontsize=7)
    fig.suptitle('Evaluation-only factual actions: greedy imagined paths have no true future labels')
    savefig(fig,folder,'05_factual_WM_rollouts')
    paper=out/'paper';paper.mkdir(exist_ok=True)
    import shutil
    for name in ['01_factorial_learning','02_early_learning','03_paired_effects','04_gradients_and_cost']:
        for ext in ['png','pdf','svg']:shutil.copy2(folder/(name+'.'+ext),paper/(name+'.'+ext))


def generate(out):
    out=Path(out).resolve();tick=time.perf_counter();m=read(out/'manifest_frozen.json');statuses=read(out/'run_status.json');v=read(out/'validation.json');assert v['status']=='pass'
    ev=[];batches=[];cost=[];horizons=[];cell=[];WM_metric_cost=[]
    for s in statuses:
        arm=s['arm'];n,hp,old=ARMS[arm];f=Path(s['folder']);cols=dict(seed=s['seed'],response=s['response'],arm=arm,real_n=n,planning_horizon=hp,origin=s['origin'])
        cell.append(dict(**cols,status=s['status'],step=s['step'],folder=str(f)))
        if s['origin']=='cached':
            d=pd.read_csv(f/'evaluation.csv');d['evaluation']='reference_evaluation';d['arm']=arm
            for k,val in cols.items():d[k]=val
            ev.append(d);d=pd.read_csv(Path(s['evaluation_dest'])/'new_evaluation.csv');ev.append(d)
        elif s['status']=='complete':
            ev.append(pd.read_csv(f/'evaluation.csv'))
        counts=s.get('counts',{});pc=s.get('planning_cost',{})
        if not counts:continue
        cost.append(dict(**cols,Q_Adam=counts['Q_Adam'],real_backward=counts['real_backward'],planning_backward=counts['planning_backward'],WM_gradients=counts['WM_gradients'],rollout_origins=pc.get('rollout_origins',counts['planning_backward']*64),planning_targets=pc.get('planning_targets',counts['planning_backward']*64),model_transitions=pc.get('model_transitions',counts['imagined_transitions']),online_greedy_rows=pc.get('online_greedy_rows',0),online_greedy_calls=pc.get('online_greedy_calls',0),WM_rollout_calls=pc.get('WM_rollout_calls',counts['planning_backward']),imagined_chain_origins=pc.get('imagined_chain_origins',0),imagined_chain_links=pc.get('imagined_chain_links',0),new_target_interactions=s['step'] if s['origin']=='new' else 0,new_cell_wall_seconds=s.get('worker_wall_seconds',0) if s['origin']=='new' else 0,historical_cell_wall_seconds=read(f/'status.json').get('worker_wall_seconds',0) if s['origin']=='cached' else 0))
        if s['origin']=='cached':
            historical=read(f/'status.json')
            for actual,count in historical['horizon_histogram'].items():horizons.append(dict(**cols,role='real',actual_horizon=int(actual),count=count,gamma_actual=.99**int(actual),basis='historically recorded all-batch horizon counter'))
            if hp==1:horizons.append(dict(**cols,role='planning',actual_horizon=1,count=counts['imagined_transitions'],gamma_actual=.99,basis='P1 fixed horizon and actual model-transition counter; no missing trace imputed'))
        if s['origin']=='new' and (f/'WM_metrics.csv').exists() and (f/'WM_metrics.csv').stat().st_size>1:
            wm_metrics=pd.read_csv(f/'WM_metrics.csv');wm_overall=wm_metrics[(wm_metrics.action==-1)&(wm_metrics.target=='Ti')]
            WM_metric_cost.append(dict(**cols,forward_calls=len(wm_overall),forward_rows=int(wm_overall.rows.sum())))
        if s['origin']=='new' and (f/'batch_diagnostics.csv').exists() and (f/'batch_diagnostics.csv').stat().st_size>1:
            d=pd.read_csv(f/'batch_diagnostics.csv');d=d.rename(columns={'n':'real_n'});d['arm']=arm;d['seed']=s['seed'];d['response']=s['response'];d['planning_horizon']=hp;batches.append(d)
            for role,key in [('real','horizon_histogram'),('planning','plan_horizon_histogram')]:
                for actual,count in s[key].items():horizons.append(dict(**cols,role=role,actual_horizon=int(actual),count=count,gamma_actual=.99**int(actual),basis='actual recorded new all-batch counter'))
    evaluation=pd.concat(ev,ignore_index=True).drop(columns=['n','kind'],errors='ignore');evaluation.to_csv(out/'all_evaluations.csv',index=False);pd.DataFrame(cell).to_csv(out/'cell_status.csv',index=False)
    records=[]
    for role,g in evaluation.groupby('evaluation'):
        z=metrics(g);z['evaluation']=role;z['real_n']=z.arm.map(lambda a:ARMS[a][0]);z['planning_horizon']=z.arm.map(lambda a:ARMS[a][1]);records.append(z)
    metric=pd.concat(records,ignore_index=True);metric.to_csv(out/'seed_metrics.csv',index=False)
    early=evaluation[(evaluation.evaluation=='new_evaluation')&evaluation.step.isin([1000,2000,4000,6000,10000,15000])]
    early_policy=early.groupby(['response','arm','step']).agg(n_seeds=('seed','nunique'),evaluation_episodes=('eval_seed','count'),mean_ON_minutes=('ON_minutes','mean'),all_OFF_episodes=('ON_minutes',lambda x:int((x==0).sum())),all_ON_episodes=('ON_minutes',lambda x:int((x==240).sum())),reward_per_minute=('reward_per_minute','mean')).reset_index()
    early_policy['real_n']=early_policy.arm.map(lambda a:ARMS[a][0]);early_policy['planning_horizon']=early_policy.arm.map(lambda a:ARMS[a][1])
    early_policy.to_csv(out/'early_policy_observations.csv',index=False)
    effects=contrasts(metric);effects.to_csv(out/'paired_seed_effects.csv',index=False);sums=summary(effects);sums.to_csv(out/'paired_summary.csv',index=False)
    table=metric.groupby(['evaluation','response','arm','real_n','planning_horizon']).agg(n_seeds=('seed','count'),dense_AUC_mean=('dense_AUC','mean'),dense_AUC_SD=('dense_AUC','std'),final_reward=('final_reward_per_minute','mean'),final_band_fraction=('final_band_fraction','mean'),final_Ti_MAE=('final_Ti_MAE','mean')).reset_index();table.to_csv(out/'condition_summary.csv',index=False)
    costs=pd.DataFrame(cost);costs.to_csv(out/'cell_compute_costs.csv',index=False);batch=pd.concat(batches,ignore_index=True) if batches else pd.DataFrame(columns=['arm','gradient_cosine','extra_gradient_norm','real_gradient_norm']);batch.to_csv(out/'actual_batch_diagnostics.csv',index=False);pd.DataFrame(horizons).to_csv(out/'actual_horizon_histograms.csv',index=False)
    early_batch=batch[batch.step.isin([1000,2000,4000,6000])]
    columns=['real_gradient_norm','extra_gradient_norm','combined_gradient_norm','gradient_cosine','clipping_ratio','reward_term_mean','bootstrap_term_mean','extra_target_mean']
    early_batch_summary=early_batch.groupby(['response','arm'])[columns].median().reset_index()
    early_batch_counts=early_batch.groupby(['response','arm']).agg(n_seeds=('seed','nunique'),n_recorded_batches=('step','count')).reset_index()
    early_batch_summary=early_batch_summary.merge(early_batch_counts,on=['response','arm'])
    early_batch_summary['real_n']=early_batch_summary.arm.map(lambda a:ARMS[a][0]);early_batch_summary['planning_horizon']=early_batch_summary.arm.map(lambda a:ARMS[a][1])
    early_batch_summary['basis']='median across recorded fixed1k/2k/4k/6k batches; not independent experimental repeats'
    early_batch_summary.to_csv(out/'early_recorded_batch_summary.csv',index=False)
    rollout=pd.read_csv(out/'factual_WM_rollout_diagnostics.csv');figures(out,evaluation,effects,batch,costs,rollout)
    common=sums[(sums.evaluation=='new_evaluation')&(sums.metric=='dense_AUC')];paper=out/'paper';common.to_csv(paper/'paired_effects.csv',index=False);(paper/'paired_effects.md').write_text(md_table(common));table.to_csv(paper/'condition_summary.csv',index=False)
    completion=read(out/'worker_completion.json');tests=read(out/'pytest_related_result.json');assert tests['status']=='pass';diag=read(out/'diagnostics_provenance.json');profile=read(out/'profile_timing.json');newcost=costs[costs.origin=='new'];oldcost=costs[costs.origin=='cached']
    sumsnew={name:int(newcost[name].sum()) for name in ['Q_Adam','real_backward','planning_backward','WM_gradients','rollout_origins','planning_targets','model_transitions','online_greedy_rows','online_greedy_calls','WM_rollout_calls','imagined_chain_origins','imagined_chain_links','new_target_interactions']}
    inference_counts=dict(behavior_Q_forward_rows=int(newcost.new_target_interactions.sum()),prequential_WM_forward_rows=int(newcost.new_target_interactions.sum()),WM_fit_forward_rows=int(newcost.WM_gradients.sum())*128,WM_fit_forward_calls=int(newcost.WM_gradients.sum()),Q_loss_forward_rows=int(newcost.Q_Adam.sum())*6*64,Q_loss_forward_calls=int(newcost.Q_Adam.sum())*6,planning_intermediate_online_Q_rows=int(newcost.online_greedy_rows.sum()),planning_intermediate_online_Q_calls=int(newcost.online_greedy_calls.sum()),model_rollout_forward_rows=int(newcost.model_transitions.sum()),model_rollout_forward_calls=int(newcost.WM_rollout_calls.sum()),actual_diagnostic_Q_gap_forward_rows=int(batch.batch_rows.sum()) if 'batch_rows' in batch else 0,common_WM_metric_forward_calls=sum(x['forward_calls'] for x in WM_metric_cost),common_WM_metric_forward_rows=sum(x['forward_rows'] for x in WM_metric_cost),basis='one behavior/prequential call per factual step; real and planning each Q current+online/target endpoint; model rollout/greedy actual counters; fixed saved diagnostics')
    ledger=dict(full_pytest_prior_attempts=[read(f) for f in sorted(out.glob('pytest_attempt*_result.json'))],spawn_harness_correction=read(out/'pytest_spawn_entry_result.json'),full_test_failure_relevance=read(out/'full_test_failure_relevance.json'),unit_fixture_initial_runs=dict(logs=['unit_initial.log','unit_final.log'],thermal_queries_inferred=3200,basis='two successful9-test invocations, each uninterrupted800 plus640+160 resumed profile steps; not globally instrumented'),early_actual_validation=read(out/'early_actual_validation.json') if (out/'early_actual_validation.json').exists() else None,smoke_validation=read(out/'smoke_validation.json'),new_training_inference=inference_counts,worker=completion,new_training=sumsnew,profile=profile,validator=dict(environment_queries=v['environment_queries'],wall_seconds=v['wall_seconds'],optimizer_steps=0,actual_snapshot_diagnostic_counts=[x.get('actual_trace_diagnostics',{}) for x in v['checks'] if 'actual_trace_diagnostics' in x],cached_snapshot_manual_Q_forward_rows=sum(x.get('manual_Q_forward_rows',0) for x in v['checks']),cached_snapshot_WM_prediction_rows=sum(x.get('WM_prediction_rows',0) for x in v['checks']),Hp1_cache_equivalence_WM_rows=sum(y['rows'] for x in v['Hp1_cache_equivalence'] for y in x['checks'])),prediction_diagnostics=diag,related_pytest=tests,source_pretrain_new_queries=0,source_pretrain_new_gradients=0,reused_source_past=dict(source_transitions=120000,source_pretrain_gradients=18000),reused_training_past=dict(target_transitions=1440000,original_reference_queries=633600,recorded_cell_wall_seconds=float(oldcost.historical_cell_wall_seconds.sum()),Q_Adam=int(oldcost.Q_Adam.sum()),WM_gradients=int(oldcost.WM_gradients.sum())),cached_control_model_transitions=int(oldcost.model_transitions.sum()),scope='cached computational counts are historical, added new-list evaluation is in worker; profile included in worker, not added twice',full_pytest=read(out/'pytest_result.json') if (out/'pytest_result.json').exists() else None,report_generation_seconds=time.perf_counter()-tick)
    write(out/'query_compute_ledger.json',ledger)
    eff={r.contrast:dict(mean=r['mean'],sample_SD=r.sample_SD,n_seeds=int(r.n_seeds),positive=int(r.positive)) for _,r in common.iterrows()}
    full_counts=pytest_counts(out/'pytest.xml') if (out/'pytest.xml').exists() else None
    brief=dict(full_test_counts=full_counts,status_counts=completion,n_seeds=3,reused_learner_seeds=True,primary='Delta_P10_long',effects=eff,planning_horizon_new=10,planning_intermediate_policy='current online greedy; logged first action',WM_factual_only=True,planning_environment_queries=0,new_training_compute=sumsnew,validation=v['status'],protected_files=v['protected_files'],related_test_counts=pytest_counts(out/'pytest_related.xml'),limits=['post-hoc follow-up, same3 learner seeds','new evaluation reset list does not make learner seeds new','horizon, intermediate policy, model error and compute change together','no causal single-source horizon mismatch claim','greedy imagined future accuracy is NA; factual-action diagnostics separate','stationary fully observed synthetic thermal, not field evidence'])
    write(out/'eli5_summary.json',brief)
    def effect(name):
        r=eff.get(name)
        return 'NA: complete pair unavailable' if r is None else f'{r["mean"]:+.6f} ± {r["sample_SD"]:.6f}; positive {r["positive"]}/{r["n_seeds"]}'
    primary=eff.get('Delta_P10_long',{});real=eff.get('real_effect_P10_long',{})
    interpretation=('NA: primary의 완전한 paired 지원이 없다.' if not primary else 'Planning10 variant의 평균 이득은 양수다.' if primary['mean']>0 else 'Planning10 variant의 평균 이득은 관측되지 않았다.')+' '+('NA: planning10의 real-horizon 비교 지원이 없다.' if not real else 'Planning10에서 real10−real1 평균도 양수다.' if real['mean']>0 else 'Planning10에서도 real n-step의 추가 평균 이득은 관측되지 않았다.')
    short_policy=early_policy[(early_policy.response=='short')&(early_policy.arm=='R10P10')&early_policy.step.isin([1000,2000,4000,6000,10000])]
    short_policy_text='; '.join(f"{int(r.step)}분 {int(r.all_ON_episodes)}/{int(r.evaluation_episodes)} all-ON episode" for _,r in short_policy.iterrows())
    def long_off(arm):
        x=early_policy[(early_policy.response=='long')&(early_policy.arm==arm)&early_policy.step.eq(1000)]
        return 'NA' if x.empty else f"{int(x.iloc[0].all_OFF_episodes)}/{int(x.iloc[0].evaluation_episodes)}"
    def cosine(response):
        x=early_batch_summary[(early_batch_summary.response==response)&(early_batch_summary.arm=='R10P10')]
        return 'NA' if x.empty else f"{x.iloc[0].gradient_cosine:+.4f}"
    early_description=f'초기 실제 관측은 early_policy_observations.csv와 early_recorded_batch_summary.csv에 보존했다. Short R10P10의 지정 지점: {short_policy_text}. Long1k의 전체OFF episode는 R10P1 {long_off("R10P1")}, R10P10 {long_off("R10P10")}다. 동일3learnerseed×공통10reset의 정책 관측이며30독립실험이 아니다. 강제action repeat를 넣은 결과가 아니며 이 패턴 하나로 horizon 불일치가 단일 원인이었다고 확정하지 않는다. 지정1k/2k/4k/6k 실제batch의 gradient cosine median은 long R10P10 {cosine("long")}, short {cosine("short")}였지만 인과 설명이나 beta 변경 근거로 쓰지 않았다.'
    lines=['# Real n-step × recursive model planning horizon: post-hoc 2×2',f'\n생성 {datetime.now(ZoneInfo("Asia/Seoul")).isoformat()}\n',interpretation,
        '\n같은 learner seed20261028/29/30의 paired 후속 비교이며 새 독립 learner seed 확인이 아니다. 기존 불리한 결과를 보존했다. 원래 독립1-step planning과 구분되는 variant다. 새 평가980001..980010은 reset namespace와 실제 초기벡터 충돌0을 확인했고 어떤 모델/seed/beta/n도 이 평가로 선택하지 않았다. 기존940001..940010 결과는 paired reference로 보존했다.',
        '\n## 완료와 주 결과\n',str(completion),md_table(common),
        f'\nPrimary long Delta_P10=R10P10−R10P1: {effect("Delta_P10_long")}. Planning10의 real10−real1: {effect("real_effect_P10_long")}. Long2×2 interaction: {effect("interaction_2x2_long")}. 양수라도 원래 P1 설계의 성공이나 horizon 불일치가 단일 원인이었다는 증거로 바꾸지 않는다.',
        '\nR10P10−DDQN10은 같은 real10에서 WM·source 사전정보·추가 계산을 포함한 비교다. R10P10−R1P1은 real/planning 두 길이가 함께 바뀐 전체 구성 비교다. DDQN1/10은 고정 맥락 기준선이며 각자 최적화한 pipeline 비교가 아니다.',
        f'\nShort Delta_P10: {effect("Delta_P10_short")}. Long의 R10P10−R1P1: {effect("R10P10_minus_R1P1_long")}. Long 평균이 양수여도 seed 방향이 혼합된 real n 추가 이득이나 전체 기준선 우위를 확증하지 않는다. Real 효과 long−short interaction은 양쪽 원값을 함께 읽어야 하며 short의 큰 악화를 long의 강한 추가 이득으로 대체 해석하지 않는다.',
        '\n값은 학습 seed 단위 paired mean±sample SD, 방향과 실제 complete pair 수다. n_seeds와 real_n/planning_horizon을 구분했다. P-value/CI는 계산하지 않았다. ON분·연속ON과 Ti MAE는 native 크기 차이이며 양수가 자동으로 좋은 성능이라는 뜻이 아니다.',
        '\n## 조건별 전체 지표\n',md_table(table[table.evaluation=='new_evaluation']),
        '\nDense11개 실제 checkpoint가 primary다. Coarse6개/early0..15000/final60000 결과는 paired_summary.csv와 seed_metrics.csv에 별도 보존했다. 최종값이나 좋은 checkpoint로 주 지표를 바꾸지 않았다.',
        '\n## 실제 target·chain·gradient\n',
        '첫 action은 실제 기록, 이후는 update 전 onlineQ greedy argmax다. 예측 next state를 다음WM 입력에 재사용하고 factual future를 읽지 않는다. 실제 real n은 behavior trajectory, imagined 중간 행동은 greedy라서 horizon이 같아도 정책이 동일하지 않다. Mp=min(Hp,240−minute), 마지막index239에서mp1이며 TimeLimit은 실제 마지막 predicted endpoint로 bootstrap한다. Origin당 단일 n-step target이며 intermediate10개 TD1loss가 아니다. K1/beta1/64origin/합산clip10/단일Adam, factual clock500 target sync를 유지했다.',
        '\nactual_horizon_histograms.csv는 real m/planning mp의 모든 batch집계다. actual_batch_diagnostics.csv, batch_action_diagnostics.csv 및 각 actual_batch_QA.joblib은 미리 고정한 실제 update의 origin/첫행동/전체predicted state/action/reward/greedy/endpoint, reward합/bootstrap/target/TDerror/Qgap, gradient norm/cosine/clip을 보존한다. Norm0 cosine은NA다. Raw source 범위 이탈은 depth별 기록하고 clip/새trustgate는 적용하지 않았다. Nonfinite는실패로 보존하며1-step으로 대체하지 않는다. Gradient나MAE 하나를 단일 원인으로 확정하지 않는다.',
        '\nWM은 같은 factualTD1 replay만fit하고 source-train scale은고정했다. 새 source수집/pretrain0이다. WM_diagnostics.csv의 parameterL2/optimizer/factual행과 실제fitID범위를 확인했다. Qloss 전후 WM SHA와 기존 WM gradient SHA가같고 rollout 동안Q/target도고정했다. 캐시누락trace는만들지않았다.',
        '\n'+early_description,
        '\n## 예측 진단과 비용\n',
        'factual_WM_rollout_diagnostics.csv는 첫 재사용seed의 같은30분지원origin과 저장된 factual action으로 WM0/고정checkpoint를 teacherforced/free-run 비교한 별도 진단이다. H1/3/5/10/20/30의 trajectory/endpoint/native rewardMAE를 구분한다. Model-greedy imagined경로에는 counterfactual 실제정답이없어 정확도NA다. 평가전용, fit0, 환경query0이다.',
        f'\n이번 신규계수: {sumsnew}. Worker{completion["summed_worker_seconds"]:.1f}/7200초(profile포함). Profile 예상종료{profile["expected_finish_KST"]}. Training/new-list/reference/profile/validator/fixture 환경query와 모델forward·target·origin·chain을 query_compute_ledger.json에 분리했다. Hp10은 Hp1보다모델/greedyQ forward가많고 같은wallcompute가아니다. Source120k/pretrain18k와 cachedtarget1.44M의 과거비용은 신규가아니다.',
        '\n## 검증과 기존 실패 관련성\n',str(v['prior_failure_relevance']),
        f'\n실제validator{v["conditions"]}조건pass, 보호{v["protected_files"]}개SHA변경0. 관련pytest {brief["related_test_counts"]}. Hp1의기존actualbatch target/loss/gradient/수동Adam동등성, Hp10실제chain/중간greedy/경계/detach/WM실측fit/단일Adam/checkpointaction-return재현을검사했다. Full pytest {full_counts}는pytest_result.json/pytest.xml에 별도 기록한다. 실패 목록의 이전 실행과의 대조는full_test_failure_relevance.json에 있다.',
        '\n기존 numpy.bool scalar Transition.to_batch 변환 실패 경로는 이번 direct-array replay에서호출되지 않는다. 단지기존실패라는이유가아니라 해당메서드를실패시키는patch하에서실제target/QA검증을수행했다. Replay/planningbooldtype와TimeLimitactualendpoint를검사했다. MC의terminated-only learner도이번DDQN경로에없고자연종료false/TimeLimitbootstrap을검증했다. Generalframeworkbug를교정했다는뜻은아니다. Notebook/import실패는수정하지않았다.',
        '\n## 재현\n','```sh\nexport PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2\npython -m experiments.thermal_planning prepare\npython -m experiments.thermal_planning profile --run NEW_RUN\npython -m experiments.validate_thermal_planning --smoke --run NEW_RUN\npython -m experiments.thermal_planning worker --run NEW_RUN\npython -m experiments.validate_thermal_planning --run NEW_RUN\npython -m experiments.thermal_planning_diagnostics --run NEW_RUN\npython -m experiments.thermal_planning_report --run NEW_RUN\npython notebooks/benchmarks/execute_thermal_planning.py --run NEW_RUN\n```',
        '\n기존paju venv를읽어사용했고패키지를설치하지않았다. 전체worker가비정상종료한경우active시간receipt를보존·정산한후재개한다. cell의Q/WM/optimizer/replay/environment/RNG/counter를저장하며완료cell은재학습하지않는다. Controlled실제800분학습의640분중단→재개가연속실행과같은지테스트했다.',
        '\nNotebook/HTML/figure는저장결과만읽고모델load/추론/학습/환경step을수행하지않는다. 실제시각검수범위는delivery_validation.json에있다. Paper그림/표는paper/에있고DOCX/기존보고서를수정하지않았다. Push/API/장치명령0이다.',
        '\n[Janner et al.2019, MBPO](https://proceedings.neurips.cc/paper_files/paper/2019/hash/5faf461eff3099671ad63c6f3f094f7f-Abstract.html)는 model 사용 길이와 bias의trade-off 및짧은branchedrollout의배경이다. 이thermal/DDQN에서Hp10의우위나purehorizon원인을보장하지않는다.'
    ]
    (out/'report.md').write_text('\n\n'.join(lines));(paper/'captions.md').write_text('Post-hoc same3 learner seeds; new-list evaluation paired across all6 arms. Error bars/bands sample SD, dots learner seeds. Targets remain one per origin; Hp10 model usage and greedy intermediate policy differ from Hp1. These results do not establish a unique causal source of the previous failure.')
    write(out/'report_generation.json',dict(status='pass',wall_seconds=time.perf_counter()-tick,new_fits=0,new_model_inference=0,new_environment_queries=0,figures=5))
    print(dict(status='pass',primary=eff.get('Delta_P10_long'),real_effect_P10=eff.get('real_effect_P10_long')),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();generate(a.run)
