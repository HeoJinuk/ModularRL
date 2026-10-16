"""Saved CSV/JSON-only analysis. Never loads models or performs inference/fit."""
import argparse
from pathlib import Path
import json
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
IDS=['A_DDQN_1','B_DDQN_n','C_Dyna_1_pretrained_adaptive','D_Dyna_n_pretrained_adaptive','E_Dyna_n_freeze_at_shift','F_Dyna_n_random_adaptive','G_DDQN_n_extra_TD1_replay']
LABELS=dict(zip(IDS,['A DDQN1','B DDQN3','C Dyna1 pretrained/adapt','D Dyna3 pretrained/adapt','E Dyna3 freeze at shift','F Dyna3 random/adapt','G DDQN3 + real TD1']))
COLORS=dict(zip(IDS,['#4C78A8','#72B7B2','#F2CF5B','#E45756','#B279A2','#F58518','#54A24B']))


def read(p):return json.loads(Path(p).read_text())
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2))
def table(f):
    def fmt(v):return 'NA' if pd.isna(v) else f'{v:.5g}' if isinstance(v,(float,np.floating)) else str(v)
    return '| '+' | '.join(map(str,f.columns))+' |\n| '+' | '.join(['---']*len(f.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(x) for x in row)+' |' for row in f.itertuples(index=False,name=None))
def savefig(fig,p):fig.tight_layout();fig.savefig(p,dpi=135,bbox_inches='tight');plt.close(fig)


def summarize(out):
    out=Path(out).resolve();cfg=read(out/'config.json');statuses=read(out/'run_status.json');ev=[];wm=[];cost=[];source=[];training=[]
    for seed in cfg['seeds']:
        folder=out/f'seed_{seed}'
        if (folder/'source_status.json').exists():source.append(dict(seed=seed,**read(folder/'source_status.json')))
        for arm in IDS:
            s=next((s for s in statuses if s['seed']==seed and s['arm']==arm),dict(status='not_run'));p=folder/arm
            row=dict(seed=seed,arm=arm,status=s['status'],new_target_interactions=s.get('new_interactions',0),shared_A_prefix=s.get('referenced_A_prefix',0),worker_seconds=s.get('worker_wall_seconds',0),evaluation_queries=s.get('evaluation_queries',0))
            row.update(s.get('local_counts',{}));cost.append(row)
            if (p/'evaluation.csv').exists():
                f=pd.read_csv(p/'evaluation.csv');f['arm']=arm;f['seed']=seed;ev.append(f)
            if (p/'WM_metrics.csv').exists() and (p/'WM_metrics.csv').stat().st_size>1:
                f=pd.read_csv(p/'WM_metrics.csv');f['arm']=arm;f['seed']=seed;wm.append(f)
            if (p/'interactions.csv.gz').exists():
                f=pd.read_csv(p/'interactions.csv.gz');row['target_A_queries']=int(f.phase.eq('A').sum());row['target_B_queries']=int(f.phase.eq('B').sum());f['bin']=((f.step-1)//6000+1)*6000
                g=f.groupby('bin').agg(transitions=('step','size'),training_goals=('terminated','sum'),prequential_position_error=('prequential_position_error','mean'),prequential_velocity_error=('prequential_velocity_error','mean')).reset_index();g['arm']=arm;g['seed']=seed;training.append(g)
    if not ev:raise RuntimeError('No actual control evaluation to report')
    e=pd.concat(ev,ignore_index=True);e.to_csv(out/'evaluation_all.csv',index=False)
    em=e.groupby(['seed','arm','phase','step'],dropna=False).agg(mean_return=('return_sum','mean'),success_rate=('goal_success','mean'),successful_length=('success_length','mean'),episodes=('eval_seed','size')).reset_index();em['B_steps']=np.where(em.phase.eq('B'),em.step-cfg['shift'],np.nan);em.to_csv(out/'evaluation_checkpoints.csv',index=False)
    records=[]
    for (seed,arm),g in em[em.phase.eq('B')].groupby(['seed','arm']):
        g=g.sort_values('B_steps');complete=len(g)==11 and g.B_steps.iloc[0]==0 and g.B_steps.iloc[-1]==cfg['actual_steps']-cfg['shift']
        auc=float(np.trapz(g.mean_return,g.B_steps)/(cfg['actual_steps']-cfg['shift'])) if complete else np.nan
        aucs=float(np.trapz(g.success_rate,g.B_steps)/(cfg['actual_steps']-cfg['shift'])) if complete else np.nan
        last=g.iloc[-1];pre=em[em.seed.eq(seed)&em.arm.eq(arm)&em.phase.eq('A')&em.step.eq(cfg['shift'])];A_pre=float(pre.mean_return.iloc[0]) if len(pre) else np.nan;records.append(dict(seed=seed,arm=arm,complete_B_curve=complete,A_pre_shift_return=A_pre,immediate_B_change=float(g.mean_return.iloc[0]-A_pre),return_AUC=auc,success_AUC=aucs,B0_return=float(g.mean_return.iloc[0]),B0_success=float(g.success_rate.iloc[0]),final_return=float(last.mean_return) if last.step==cfg['actual_steps'] else np.nan,final_success=float(last.success_rate) if last.step==cfg['actual_steps'] else np.nan,final_success_length=float(last.successful_length) if pd.notna(last.successful_length) and last.step==cfg['actual_steps'] else np.nan,recovery_return=float(last.mean_return-g.mean_return.iloc[0]) if complete else np.nan))
    results=pd.DataFrame(records);results.to_csv(out/'results_seed.csv',index=False)
    summary=results.groupby('arm').agg(seeds=('seed','size'),AUC_mean=('return_AUC','mean'),AUC_sd=('return_AUC','std'),final_return_mean=('final_return','mean'),final_return_sd=('final_return','std'),success_mean=('final_success','mean'),success_sd=('final_success','std'),successful_length_mean=('final_success_length','mean'),A_pre_shift_return_mean=('A_pre_shift_return','mean'),immediate_B_change_mean=('immediate_B_change','mean'),B0_return_mean=('B0_return','mean'),recovery_mean=('recovery_return','mean')).reindex(IDS).reset_index();summary.to_csv(out/'results_summary.csv',index=False)
    contrasts=[]
    for other,meaning in [('C_Dyna_1_pretrained_adaptive','real n-step'),('B_DDQN_n','planning plus WM with extra information/compute'),('E_Dyna_n_freeze_at_shift','post-shift online WM adaptation from same branch'),('F_Dyna_n_random_adaptive','pretraining weights with shared source transform'),('G_DDQN_n_extra_TD1_replay','model-generated vs additional real TD1')]:
        for seed in cfg['seeds']:
            d=results[(results.arm==IDS[3])&(results.seed==seed)];b=results[(results.arm==other)&(results.seed==seed)]
            if len(d) and len(b):contrasts.append(dict(seed=seed,contrast='D-'+other[0],meaning=meaning,return_AUC_delta=float(d.return_AUC.iloc[0]-b.return_AUC.iloc[0]),final_return_delta=float(d.final_return.iloc[0]-b.final_return.iloc[0]),success_delta=float(d.final_success.iloc[0]-b.final_success.iloc[0])))
    effects=pd.DataFrame(contrasts);effects.to_csv(out/'paired_effects_seed.csv',index=False)
    effects_summary=effects.groupby(['contrast','meaning']).agg(seeds=('seed','size'),AUC_delta_mean=('return_AUC_delta','mean'),AUC_delta_sd=('return_AUC_delta','std'),final_delta_mean=('final_return_delta','mean'),success_delta_mean=('success_delta','mean')).reset_index();effects_summary['positive_AUC_seeds']=effects_summary.contrast.map(effects.groupby('contrast').return_AUC_delta.apply(lambda v:int(v.gt(0).sum())))
    effects_summary['positive_final_seeds']=effects_summary.contrast.map(effects.groupby('contrast').final_return_delta.apply(lambda v:int(v.gt(0).sum())))
    effects_summary['direction']=effects_summary.AUC_delta_mean.map(lambda x:'D mean AUC higher (conditional)' if x>0 else 'D advantage not supported' if x<0 else 'equal')
    effects_summary.to_csv(out/'paired_effects_summary.csv',index=False)
    w=pd.concat(wm,ignore_index=True) if wm else pd.DataFrame();w.to_csv(out/'WM_metrics_all.csv',index=False)
    pd.concat(training,ignore_index=True).to_csv(out/'training_bins.csv',index=False)
    costs=pd.DataFrame(cost).fillna(0);costs.to_csv(out/'compute_costs.csv',index=False)
    src=pd.DataFrame(source);src.to_csv(out/'source_summary.csv',index=False)
    runtime=read(out/'runtime.json');profile=read(out/'profile_timing_budget_decision.json');validation=read(out/'validation.json') if (out/'validation.json').exists() else {}
    ledger=dict(source_A_queries=int(src.source_A_queries.sum()),source_train_rows=int(src.source_train_rows.sum()),source_validation_rows_included_in_source=int(src.source_validation_rows.sum()),B_probe_collection_queries=int(src.B_probe_queries.sum()),new_target_A_queries=int(costs.target_A_queries.sum()),new_target_B_queries=int(costs.target_B_queries.sum()),evaluation_queries=int(costs.evaluation_queries.sum()),profiling_environment_queries=int(sum(s['new_interactions'] for s in profile['profile_statuses'])),smoke_validator_environment_queries=read(out/'smoke_validation.json')['validator_environment_queries'],final_validator_environment_queries=int(validation.get('validation_environment_queries',0)),new_Q_Adam=int(costs.Q_Adam.sum()),new_real_backward=int(costs.real_backward.sum()),new_planning_or_extra_real_backward=int(costs.planning_backward.sum()),new_WM_online_gradients=int(costs.WM_gradients.sum()),WM_pretrain_gradients=sum(read(out/f'seed_{seed}'/'pretrain_status.json')['actual_gradients'] for seed in cfg['seeds'] if (out/f'seed_{seed}'/'pretrain_status.json').exists()),imagined_transitions=int(costs.imagined_transitions.sum()),additional_real_TD1_rows=int(costs.extra_real_TD1.sum()),raw_WM_out_of_bounds=int(costs.raw_prediction_out_of_bounds.sum()),planning_environment_queries=0,imagined_chains=0,worker_wall_seconds=runtime['worker_wall_charged'],worker_wall_limit_seconds=14400,profile_wall_seconds=runtime['profile_wall_seconds'],fixture_environment_queries=read(out/'fixture_validation.json').get('environment_queries',0) if (out/'fixture_validation.json').exists() else 0)
    ledger['new_model_planning_backward']=int(costs.loc[costs.arm.str[0].isin(list('CDEF')),'planning_backward'].sum())
    ledger['new_additional_real_TD1_backward']=int(costs.loc[costs.arm.str[0].eq('G'),'planning_backward'].sum())
    ledger['total_elapsed_seconds']=(datetime.now().astimezone()-datetime.fromisoformat(read(out/'preflight.json')['created'])).total_seconds()
    ledger['total_measured_environment_queries']=sum(v for k,v in ledger.items() if k.endswith('_queries') and k not in ['planning_environment_queries'])
    write(out/'query_compute_ledger.json',ledger)
    # Exactly five static scientific figures, all based on saved tables.
    plots=out/'figures';plots.mkdir(exist_ok=True)
    fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True)
    for arm in IDS:
        g=em[em.arm.eq(arm)].copy();g['plot_step']=g.step
        # Keep A-before and B0 at the same x, displaying the dynamics change.
        z=g.groupby(['plot_step','phase']).agg(ret=('mean_return','mean'),sd=('mean_return','std'),succ=('success_rate','mean')).reset_index().sort_values(['plot_step','phase'])
        axes[0].plot(z.plot_step,z.ret,'o-',color=COLORS[arm],label=LABELS[arm],ms=3);axes[1].plot(z.plot_step,z.succ,'o-',color=COLORS[arm],ms=3)
    for ax in axes:ax.axvline(cfg['shift'],ls='--',c='black',lw=1);ax.grid(alpha=.2)
    axes[0].set_ylabel('Greedy mean return');axes[1].set_ylabel('True-goal success fraction');axes[1].set_xlabel('Conceptual target interactions (E shares D A-prefix)');axes[0].legend(fontsize=8,ncol=2);fig.suptitle('MountainCar A to B: gravity +10%, no delay or action repeat');savefig(fig,plots/'01_learning_curve.png')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for arm in IDS:
        g=em[em.phase.eq('B')&em.arm.eq(arm)].groupby('B_steps').agg(ret=('mean_return','mean'),sd=('mean_return','std'),succ=('success_rate','mean')).sort_index()
        axes[0].plot(g.index,g.ret,'o-',c=COLORS[arm],label=arm[0],ms=3);axes[0].fill_between(g.index,g.ret-g.sd.fillna(0),g.ret+g.sd.fillna(0),color=COLORS[arm],alpha=.1);axes[1].plot(g.index,g.succ,'o-',c=COLORS[arm],label=arm[0],ms=3)
    for ax in axes:ax.set_xlabel('New B interactions');ax.grid(alpha=.2);ax.legend(ncol=4,fontsize=8)
    axes[0].set_ylabel('Return (shade: seed SD)');axes[1].set_ylabel('True goal success');fig.suptitle('B adaptation: B0 is before any B learning; all checkpoints fixed');savefig(fig,plots/'02_B_adaptation.png')
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,col,title in zip(axes,['return_AUC','final_return','final_success'],['B normalized return AUC','Final B mean return','Final true-goal success']):
        for j,arm in enumerate(IDS):
            z=results[results.arm.eq(arm)];offset=np.linspace(-.17,.17,len(z));ax.scatter(np.full(len(z),j)+offset,z[col],c=COLORS[arm],s=35)
        ax.set_xticks(range(7),[a[0] for a in IDS]);ax.set_title(title,fontsize=10);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Each dot is one training seed; evaluation episodes are not independent runs');savefig(fig,plots/'03_seed_comparison.png')
    fig,axes=plt.subplots(2,2,figsize=(11,6),sharex=True)
    stages=['pretrain_or_random_initial','pre_shift','post_shift_zero_B','final']
    for i,probe in enumerate(['source_validation','B_probe']):
        for j,target in enumerate(['position','velocity']):
            ax=axes[i,j]
            for arm in IDS[2:6]:
                z=w[w.arm.eq(arm)&w.probe.eq(probe)&w.target.eq(target)&w.action.eq(-1)].groupby('stage').MAE.mean().reindex(stages);ax.plot(range(4),z,'o-',label=arm[0],c=COLORS[arm])
            ax.set_title(f'{probe}: {target} MAE',fontsize=10);ax.set_xticks(range(4),['initial','pre-shift','B0 same WM','final'],rotation=15);ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=4)
    fig.suptitle('Fixed WM probes; no probe fitting; B0 duplicates unchanged pre-shift tensor');savefig(fig,plots/'04_WM_fixed_probes.png')
    fig,axes=plt.subplots(1,2,figsize=(11,4));costmean=costs.groupby('arm').mean(numeric_only=True).reindex(IDS)
    xx=np.arange(7);axes[0].bar(xx-.16,costmean.Q_Adam,width=.32,label='new Q Adam');axes[0].bar(xx+.16,costmean.WM_gradients,width=.32,label='new WM gradients');axes[0].set_xticks(xx,[a[0] for a in IDS]);axes[0].set_ylabel('Mean new updates / seed');axes[0].legend(fontsize=8)
    names=['source A','target A','target B','B probe','eval','profile','validator'];values=[ledger['source_A_queries'],ledger['new_target_A_queries'],ledger['new_target_B_queries'],ledger['B_probe_collection_queries'],ledger['evaluation_queries'],ledger['profiling_environment_queries'],ledger['final_validator_environment_queries']]
    axes[1].bar(range(7),values);axes[1].set_xticks(range(7),names,rotation=25);axes[1].set_ylabel('Actual environment queries');fig.suptitle('Additional knowledge/compute are reported separately; shared E prefix counted once');savefig(fig,plots/'05_costs.png')
    d_summary=summary.set_index('arm').loc[IDS[3]];f_summary=summary.set_index('arm').loc[IDS[5]];g_summary=summary.set_index('arm').loc[IDS[6]]
    d_rank=int(summary.AUC_mean.rank(ascending=False,method='min').loc[summary.arm.eq(IDS[3])].iloc[0]) if pd.notna(d_summary.AUC_mean) else None
    positive_comparisons=int(effects_summary.positive_AUC_seeds.eq(len(cfg['seeds'])).sum())
    de_final_by_seed='/'.join(f'{v:+.1f}' for v in effects.loc[effects.contrast.eq('D-E'),'final_return_delta'])
    def mae(arm,stage,target):
        z=w[w.arm.eq(arm)&w.stage.eq(stage)&w.target.eq(target)&w.probe.eq('B_probe')&w.action.eq(-1)]
        return float(z.MAE.mean())
    comparison_text='; '.join(str(r.contrast)+' mean AUC delta='+format(r.AUC_delta_mean,'.5g') for r in effects_summary.itertuples())
    complete=sum(s['status']=='complete' for s in statuses);failed=sum(s['status']=='failed' for s in statuses);partial=sum(s['status']=='partial' for s in statuses)
    report=f'''# MountainCar 사전학습·적응형 WM + real n-step / 독립1-step planning

전체 {complete}/21 조건 완료, failed={failed}, partial={partial}, 미실행={21-complete-failed-partial}. {comparison_text}. 표준 MountainCar dynamics의 중력 A→B(+10%) 변화에서 고정된 비교를 수행했다. 결과는 관수 실측 성능이나 물리적10분 지연 해결의 증거가 아니다.

## 사전 고정과 실제 실행

seed20261022/23/24, 조건당 {cfg['actual_steps']:,}개 interaction, A/B 각 {cfg['shift']:,}개. E의 A prefix는 같은 seed D에서 분기해 재학습하지 않았다. profile baseline/Dyna 각각4000step/188 Q event(1504 Adam), 실제 planning/WM update와 smoke를 확인했다. 속도만 사용한120000-step 예상8993.169초가14400초 이내여서 기본 예산을 유지했다. source와 평가 성능으로 예산/n/seed를 바꾸지 않았다.

설치 Gymnasium1.2.3의 `v += (action-1)*.001 - cos(3p)*gravity` 후 원래 속도/위치 clipping과 왼쪽 벽 규칙, reward=-1, goal p>=.5/v>=0, TimeLimit200을 유지했다. 관측2D/행동3개/시작분포도 동일하다. {cfg['shift']}번째 전이까지 A, 바로 다음 전이부터 B이며 상태·episode를 인위적으로reset하지 않았다. 이후reset도B를 유지한다.

사전 동결 기준0b97e45에는 로컬 참조 MountainCar 스크립트/MLPWorldModel/DynaLearner가 없었다. 실행 중 병행 commit8906c37이 framework MLPWorldModel을 추가했으나 본 실행의 모델/설정은 교체하지 않았고 새 기여는 보존했다. 현재 MLPRepresentation의 ReLU와 요청한256×256 DDQN 설정을 사용했다. Q는 관측 정규화 없이 위치·속도만 받는다. 현행 Model/DoubleDQNLearner의 DDQN bootstrap/TD0·n-step generators/update rule을 재사용했다. 실험 전용 packed real replay/delta WM/합산 Adam adapter만 추가했으며 core/PPO는 변경하지 않았다.

## 핵심 제어 결과 (마지막 checkpoint, seed가 반복 단위)

{table(summary)}

AUC = 고정 B0,10%,...,100% 지점의 평균 return에 대해 사다리꼴 적분 / B interaction 예산이다. 큰 값이 좋다. final은 마지막 checkpoint이며 중간 최고가 아니다. goal success는 실제 terminated flag이고 return>-200 같은 대용 판정을 쓰지 않았다. 성공한 episode가 없는 길이는NA다. 표의 SD는 seed3개 간 표본SD이며 episode30개를 학습30회로 세지 않았다.

{table(effects_summary)}

D의 B AUC 평균은 {d_summary.AUC_mean:.3f}, 평균 AUC 순위는 {d_rank}위다. 사전 정의한 {len(effects_summary)}개 비교 중 모든 seed의 AUC 차이가 양수인 비교는 {positive_comparisons}개다. 마지막 return은 D={d_summary.final_return_mean:.4f}, F={f_summary.final_return_mean:.4f}, G={g_summary.final_return_mean:.4f}이고 성공률은 각각 {d_summary.success_mean:.2%}/{f_summary.success_mean:.2%}/{g_summary.success_mean:.2%}다. D-E 최종 return 차이는 seed 순서대로 {de_final_by_seed}다. 적응곡선의 평균 성과와 마지막 시점의 성능을 분리하고, 어느 한 지표의 우위를 모든 지표/seed의 우위로 확대하지 않는다. 소표본에서 통계적 유의성이나 일반적 우월성을 주장하지 않는다.

D-C는 real n-step, D-E는 동일 분기 이후 WM 적응, D-F는 동일 source transform하의 사전학습 가중치, D-G는 추가 real TD1 대비 모델생성의 비교다. D-B는 사전정보/계산량까지 모두 통제한 비교가 아니다. D-G도 WM 사전학습 정보를 포함하므로 생성 데이터 종류만의 순수한 효과로 단정하지 않는다. 효과의 seed별 원자료는 `paired_effects_seed.csv`에 있다. 평균 양수/음수는 이 고정 설정의 조건부 관측이며 p-value나 보편적 우월성으로 확대하지 않는다. `results_seed.csv`에는 B0와 최종 회복량이 있어, 원래 B에서 잘하던 정책을 빠른 적응이라고 오해하지 않게 했다.

## WM/학습 의미와 정보 분리

{table(src[['seed','source_A_queries','source_goal_episodes','source_train_rows','source_validation_rows']])}

A source40000개/seed를 episode별 random/momentum 정책으로 교대 수집했다. source train/validation은 episode%5로 분리했고 두 정책이 양쪽에 있다. 원본2D/action/reward/next/terminated/truncated/episode/timestep/policy와 수집seed/환경설정, 마지막 partial 상태를 보존했다. A source query 안에 validation도 포함되며 별도 환경query로 중복 합산하지 않았다. Q는 source로학습하거나source를replay에넣지 않았다.

WM은 표준화 위치·속도와action one-hot에서 native delta2D를 예측하는64×64 Tanh 신경망이다. train만으로 입력과delta스케일을 정하고온라인/평가에서고정했다. 사전학습3000update,250마다 source validation standardized MSE로만 checkpoint를 선택했다. B probe2000개/seed는 별도 평가전용이며 fit/selection에 넣지 않았다. MAE는 clipping 전 raw delta 예측을 native 단위로 되돌려 계산했다. 초기/선택/action별native MAE와 고정 probe비교는 seed별 CSV 및 `WM_metrics_all.csv`다.

C/D/F는 실제1-step replay가128개 찬 뒤 매4interaction마다 WM gradient1회 수행했다. E는 D의 변경직전 Q/target/optimizer/replay/WM/env/RNG/counter를복원하고 이후WM gradient0/동일WM SHA를유지했다. F는 같은구조와 source transform을쓰므로 무사전정보 대조군이아니다. source train target과 priors의추가비용을 DDQN비교에서 숨기지 않았다.

real n=3은 실제연속행동의 uncorrected off-policy return이다. 종료에서bootstrap을끄되 TimeLimit에서는 마지막실제next로bootstrap하며 reset episode와이어붙이지않는다. WMfit replay와 n-step 준비조건을분리했다. Planning은 실제replay의독립origin/action128개에서 한 번씩예측한다. imagined chain=0, planning env query=0. task reward/goal만공통함수로계산한hybrid dynamics WM이며 trueBnext를조회하지않는다. raw비유한예측은실패로남기고, 유한범위밖은사전고정clip규칙과건수를기록했다.

Q는 real+planning(beta1,K1) gradient를 같은 parameter/target에서 합한 뒤 norm10 clipping과 Adam1회를 수행한다.16interaction마다8sub-update,600interaction마다targetsync를모든조건에서공유한다. G의추가realTD1도같은합산규칙이다. WMoptimizer는독립이며Qloss는WM을역전파하지않는다.

고정 B probe의 D 평균 MAE는 A 종료→B 최종에서 위치 {mae(IDS[3],'pre_shift','position'):.6g}→{mae(IDS[3],'final','position'):.6g}, 속도 {mae(IDS[3],'pre_shift','velocity'):.6g}→{mae(IDS[3],'final','velocity'):.6g}다. E 최종은 위치 {mae(IDS[4],'final','position'):.6g}, 속도 {mae(IDS[4],'final','velocity'):.6g}로 같은 WM tensor를 사용한다. 이는 고정 probe의 모델 정확도 변화이며 최종 제어 성능과 별도 지표다. 원단위/action별/seed별 수치는 WM_metrics_all.csv가 기준이다.

## 실제 비용과 검증

```json
{json.dumps(ledger,ensure_ascii=False,indent=2)}
```

중복된 E A-prefix의 interaction/optimizer/평가비용은 새 비용에 넣지 않았다. model 생성행 수는 독립실험 수도 추가 환경효율 증거도 아니다. source+target+probe+evaluation+profile+validator를 분리하고 total measured queries에 합산했다. fixture 장부는 별도이며 단순 mock tensor 연산은 환경query가 아니다. worker wall은 source/pretrain+main의실제합계, profile/검증/보고시간과총elapsed는별도다. 상세 비용은 `compute_costs.csv`, `worker_receipts.json`, `runtime.json`에 있다.

actual-run validator: {validation.get('status','pending')}. 기본 CLI의 smoke 호출 누락과 역사적 참조 metadata 이름은 완주 후 수정했고, validator가 동결 소스와 정확히 이 두 변경만 대조한다. 학습·데이터·평가 함수/설정은 그대로이며 재학습하지 않았다. 관련 pytest는 shared venv의 tests namespace 충돌을 실행기에서만 해결했으며 최초 수집 실패 로그를 보존했다. 관련 pytest와 실제 tensor/target/단일Adam/WMgradient·SHA/E분기/평가비간섭/최종checkpoint reload 검증을 구분했다. 기존 사용자 notebook·core SHA를 보존했다. 전체framework회귀나관수raw의거대한재해시는하지않았다. 모든실패/partial/미실행은 `run_status.json`에남겼다. 성공할때까지seed교체/재학습/최고checkpoint선택은없다.

## ELI5 그림

![전체학습](figures/01_learning_curve.png)
![B적응](figures/02_B_adaptation.png)
![seed별비교](figures/03_seed_comparison.png)
![고정WMprobe](figures/04_WM_fixed_probes.png)
![실제비용](figures/05_costs.png)

## 재현

```sh
# 환경: 기존 paju/preprocessing/irrigation_qc/.venv Python, CPU2, 새설치없음
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python -m experiments.mountaincar_adaptive --prepare-only
python -m experiments.mountaincar_adaptive --profile-only --run NEW_RUN
python -m experiments.validate_mountaincar_adaptive --smoke-only --run NEW_RUN
python -m experiments.mountaincar_adaptive --worker-only --run NEW_RUN
python -m experiments.validate_mountaincar_adaptive --tests-only --run {out.relative_to(ROOT)}
python -m experiments.validate_mountaincar_adaptive --run {out.relative_to(ROOT)}
python -m experiments.mountaincar_adaptive_report --run {out.relative_to(ROOT)}
```

기존 run을 덮어쓰지 말고 완료 worker를 다시 학습하지 않는다. notebook은 위 저장결과만 읽으며 새학습/추론은0이다. API/현장장치/push는0이다.
'''
    (out/'report.md').write_text(report);return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);summarize(p.parse_args().run)
