"""Read saved CSV/JSON only: no model import, loading, inference or fitting."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ARMS=['A_DDQN_1','B_DDQN_10','C_Dyna_1','D_Dyna_10','E_Dyna_10_frozen']
COLORS=dict(zip('ABCDE',['#477aa8','#e18b36','#46a293','#bb4d66','#85818d']))
LABELS={'A':'DDQN1','B':'DDQN10','C':'Dyna1 adaptive','D':'Dyna10 adaptive','E':'Dyna10 frozen'}

def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2))
def table(frame):
    d=frame.copy()
    for c in d:
        if pd.api.types.is_float_dtype(d[c]):d[c]=d[c].map(lambda x:'NA' if pd.isna(x) else f'{x:.5g}')
    return '| '+' | '.join(d.columns)+' |\n| '+' | '.join(['---']*len(d.columns))+' |\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in d.to_numpy())
def savefig(fig,folder,name,paper=False):
    fig.savefig(folder/(name+'.png'),dpi=180,bbox_inches='tight')
    if paper:
        fig.savefig(folder/(name+'.pdf'),bbox_inches='tight');fig.savefig(folder/(name+'.svg'),bbox_inches='tight')
    plt.close(fig)


def generate(out):
    out=Path(out).resolve();manifest=read(out/'manifest_frozen.json');cfg=manifest['config'];statuses=read(out/'run_status.json');runtime=read(out/'runtime.json')
    assert read(out/'validation.json')['status']=='pass'
    complete=[s for s in statuses if s['status']=='complete'];ev=[];wm=[];source=[];costs=[];training=[]
    for seed in cfg['seeds']:
        for response in ['short','long']:
            f=out/f'seed_{seed}'/response;meta=read(f/'source_status.json');pt=read(f/'pretrain_status.json')
            source.append(dict(seed=seed,response=response,source_queries=meta['source_queries'],train_rows=meta['train_rows'],validation_rows=meta['validation_rows'],probe_queries=meta['target_probe_queries'],selected_WM_step=pt['selected_step'],pretrain_gradients=pt['actual_gradients'],Q_pretrain=0))
            x=pd.read_csv(f/'pretrain_WM_metrics.csv');x['seed']=seed;x['response']=response;x['arm']='source_pretrain';wm.append(x)
    for s in complete:
        f=out/f'seed_{s["seed"]}'/s['response']/s['arm'];ev.append(pd.read_csv(f/'evaluation.csv'))
        p=f/'WM_metrics.csv'
        if p.stat().st_size>1:
            x=pd.read_csv(p);x['seed']=s['seed'];x['response']=s['response'];x['arm']=s['arm'];wm.append(x)
        costs.append(dict(seed=s['seed'],response=s['response'],arm=s['arm'],target_queries=s['new_interactions'],evaluation_queries=s['environment_queries'].get('evaluation',0),worker_seconds=s['worker_wall_seconds'],**s['counts']))
        x=pd.read_csv(f/'interactions.csv.gz');x['bin']=((x.step-1)//1000)*1000
        z=x.groupby('bin').agg(mean_reward=('reward','mean'),ON_fraction=('action','mean'),prequential_Ti_error=('prequential_Ti_error','mean'),prequential_Tb_error=('prequential_Tb_error','mean')).reset_index()
        z['seed']=s['seed'];z['response']=s['response'];z['arm']=s['arm'];training.append(z)
    ev=pd.concat(ev,ignore_index=True);wm=pd.concat(wm,ignore_index=True);source=pd.DataFrame(source);costs=pd.DataFrame(costs)
    ev.to_csv(out/'evaluation_all.csv',index=False);wm.to_csv(out/'WM_metrics_all.csv',index=False);source.to_csv(out/'source_summary.csv',index=False);costs.to_csv(out/'compute_costs.csv',index=False);pd.concat(training).to_csv(out/'training_bins.csv',index=False)
    means=ev.groupby(['seed','response','arm','step']).mean(numeric_only=True).reset_index();seed_rows=[]
    for (seed,response,arm),z in means.groupby(['seed','response','arm']):
        z=z.sort_values('step');last=z.iloc[-1]
        auc=float(np.trapz(z.reward_per_minute,z.step)/cfg['actual_steps'])
        seed_rows.append(dict(seed=seed,response=response,arm=arm,AUC=auc,final_reward_per_minute=float(last.reward_per_minute),final_band_fraction=float(last.band_fraction),final_Ti_MAE=float(last.Ti_MAE),final_below_fraction=float(last.below_fraction),final_above_fraction=float(last.above_fraction),final_ON_minutes=float(last.ON_minutes),final_max_consecutive_ON=float(last.max_consecutive_ON)))
    seeds=pd.DataFrame(seed_rows);seeds.to_csv(out/'results_seed.csv',index=False)
    keys=[c for c in seeds if c.startswith('final_') or c=='AUC']
    summary=seeds.groupby(['response','arm'])[keys].agg(['mean','std']).reset_index();summary.columns=['_'.join(x).strip('_') for x in summary.columns];summary.to_csv(out/'results_summary.csv',index=False)
    paired=[]
    for seed in cfg['seeds']:
        z=seeds[seeds.seed.eq(seed)].set_index(['response','arm'])
        def value(r,a):return float(z.loc[(r,ARMS[a]),'AUC'])
        for r in ['short','long']:
            paired.append(dict(seed=seed,contrast='D-C_'+r,effect=value(r,3)-value(r,2),meaning='real10 vs real1 inside adaptive Dyna'))
            paired.append(dict(seed=seed,contrast='B-A_'+r,effect=value(r,1)-value(r,0),meaning='model-free real10 vs real1'))
            paired.append(dict(seed=seed,contrast='D-B_'+r,effect=value(r,3)-value(r,1),meaning='planning plus pretrained/adaptive WM including extra source and compute'))
        paired.append(dict(seed=seed,contrast='response_interaction_Dyna',effect=(value('long',3)-value('long',2))-(value('short',3)-value('short',2)),meaning='D-C long minus D-C short'))
        paired.append(dict(seed=seed,contrast='response_interaction_DDQN',effect=(value('long',1)-value('long',0))-(value('short',1)-value('short',0)),meaning='B-A long minus B-A short'))
        if ('long',ARMS[4]) in z.index:paired.append(dict(seed=seed,contrast='D-E_long',effect=value('long',3)-float(z.loc[('long',ARMS[4]),'AUC']),meaning='online WM target adaptation versus frozen from same initial state'))
    paired=pd.DataFrame(paired);paired.to_csv(out/'paired_effects_seed.csv',index=False)
    ps=paired.groupby('contrast').agg(seeds=('seed','nunique'),effect_mean=('effect','mean'),effect_SD=('effect','std'),positive_seeds=('effect',lambda x:int((x>0).sum())),negative_seeds=('effect',lambda x:int((x<0).sum()))).reset_index();ps.to_csv(out/'paired_effects_summary.csv',index=False)
    on_runs=[]
    for status in complete:
        folder=out/f'seed_{status["seed"]}'/status['response']/status['arm']
        curves=pd.read_csv(folder/'final_evaluation_curves.csv')
        for es,z in curves.groupby('eval_seed'):
            actions=z.sort_values('minute').action.to_numpy();edges=np.diff(np.r_[0,actions,0]);starts=np.flatnonzero(edges==1);ends=np.flatnonzero(edges==-1)
            for start,end in zip(starts,ends):on_runs.append(dict(seed=status['seed'],response=status['response'],arm=status['arm'],eval_seed=int(es),start_minute=int(start),end_minute=int(end),duration_minutes=int(end-start),left_censored=bool(start==0),right_censored=bool(end==240)))
    pd.DataFrame(on_runs).to_csv(out/'final_ON_runs.csv',index=False)
    pd.DataFrame(read(out/'validation.json')['conditions']).to_csv(out/'actual_run_checks.csv',index=False)
    baseline=pd.read_csv(out/'context_baselines.csv');baseline_summary=baseline.groupby(['response','policy'])[['reward_per_minute','band_fraction','Ti_MAE','ON_minutes','max_consecutive_ON']].mean().reset_index();baseline_summary.to_csv(out/'context_baselines_summary.csv',index=False)
    # Complete environment and compute ledger; source validation is a subset.
    profile=read(out/'profile_timing_budget_decision.json');validation=read(out/'validation.json');fixture=read(out/'fixture_validation.json')
    queries=dict(source=int(source.source_queries.sum()),target_probe=int(source.probe_queries.sum()),target_training=int(costs.target_queries.sum()),target_evaluation=int(costs.evaluation_queries.sum()),context_baselines=len(baseline)*240,profile=sum(s['environment_queries'].get('profile',0) for s in profile['profile_statuses']),smoke_validation=sum(read(out/'smoke_validation.json')['environment_queries'].values()),final_validation=sum(validation['environment_queries'].values()),thermal_fixture=sum(fixture['environment_queries'].values())+fixture['prior_manual_API_smoke_thermal_queries'],MountainCar_related_fixture=fixture['MountainCar_fixture_queries'])
    ledger=dict(environment_queries=queries,total_environment_queries=sum(queries.values()),source_train_rows=int(source.train_rows.sum()),source_validation_rows_included_in_source=int(source.validation_rows.sum()),WM_pretrain_gradients=int(source.pretrain_gradients.sum()),WM_online_gradients=int(costs.WM_gradients.sum()),Q_Adam=int(costs.Q_Adam.sum()),real_backward=int(costs.real_backward.sum()),planning_backward=int(costs.planning_backward.sum()),imagined_rows=int(costs.imagined_transitions.sum()),raw_outside_source_range=int(costs.raw_outside_source_range.sum()),nonfinite=int(costs.nonfinite.sum()),planning_environment_queries=0,imagined_chains=0,worker_wall_seconds=runtime['worker_wall_charged'],worker_wall_limit=7200,worker_launch_elapsed_seconds=runtime['worker_launch_elapsed'],worker_elapsed_including_prepared_source_context_IO_seconds=runtime['worker_launch_elapsed']+sum(p['wall_seconds'] for p in read(out/'worker_receipts.json')['phases'] if p.get('prepared_before_profile')),profile_wall_seconds=runtime['profile_wall'],actual_validator_seconds=validation['wall_seconds'],total_elapsed_to_report_seconds=(datetime.now().astimezone()-datetime.fromisoformat(read(out/'preflight.json')['created'])).total_seconds(),profile_Q_Adam=sum(s['counts']['Q_Adam'] for s in profile['profile_statuses']),profile_WM_gradients=sum(s['counts']['WM_gradients'] for s in profile['profile_statuses']),profile_imagined_rows=sum(s['counts']['imagined_transitions'] for s in profile['profile_statuses']),source_profiles_reuse_collected_data=True,validator_autograd_evaluations=sum(c['manual_gradient_checks'] for c in validation['conditions']),validator_WM_forward_rows=sum(c['WM_forward_rows'] for c in validation['conditions']),validator_optimizer_steps=validation['optimizer_steps'],fixture_wall_seconds=fixture['wall_seconds'],gradient_count_scope='main training; profile separate; pytest gradient calls not exhaustively instrumented',raw_support_flag_scope='independent planning predictions; source-train temperature envelope; flags do not filter or clip',known_physics_diagnostic_discrete_updates=read(out/'physics_validation.json')['diagnostic_discrete_updates'],API_collection_requests=0,device_commands=0)
    write(out/'query_compute_ledger.json',ledger)
    figs=out/'figures';figs.mkdir(exist_ok=True);paper=out/'paper';paper.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120})
    physical=pd.read_csv(out/'response_physics.csv');phys=pd.DataFrame(read(out/'response_physics_summary.json'));phys.to_csv(out/'response_physics_summary.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(8,5.2),constrained_layout=True)
    for response,color in [('short','#388c9a'),('long','#bd624a')]:
        for h,style in [(1.,'--'),(1.2,'-')]:
            z=physical[(physical.response==response)&(physical.h==h)];label=f'{response}, h={h:g}'
            axes[0,0].plot(z.minute,z.step_Ti-15,color=color,ls=style,label=label)
            axes[0,1].plot(z.minute,z.step_normalized,color=color,ls=style,label=label)
            axes[1,0].plot(z.minute,z.pulse_Ti-15,color=color,ls=style,label=label)
            axes[1,1].plot(z.minute,z.pulse_normalized,color=color,ls=style,label=label)
    for ax in axes.flat:ax.set_xlabel('Physical minutes');ax.grid(alpha=.18)
    for ax in axes[0]:ax.set_xlim(0,120)
    for ax in axes[1]:ax.set_xlim(0,80)
    axes[0,0].set(ylabel='Ti rise (C)',title='Continuous ON: native response');axes[0,1].set(ylabel='Rise / steady-state gain',title='Continuous ON: normalized')
    axes[1,0].set(ylabel='Ti pulse minus OFF (C)',title='One minute ON, then OFF');axes[1,1].set(ylabel='Rise / own pulse peak',title='Pulse shape: normalized')
    axes[0,0].legend(fontsize=7);fig.suptitle('Synthetic thermal lag: steady gain unchanged by Cb; transient and pulse peak differ')
    savefig(fig,figs,'01_physical_response',True)
    fig,axes=plt.subplots(1,2,figsize=(8.2,3.5),sharey=True,constrained_layout=True)
    for response,ax in zip(['short','long'],axes):
        for arm in ARMS[:4]:
            z=means[(means.response==response)&(means.arm==arm)].groupby('step').reward_per_minute.agg(['mean','std']).reset_index();color=COLORS[arm[0]]
            ax.plot(z.step/1000,z['mean'],marker='o',ms=3,color=color,label=LABELS[arm[0]])
            ax.fill_between(z.step/1000,z['mean']-z['std'],z['mean']+z['std'],color=color,alpha=.12)
        ax.set(title=f'{response}: Cb={2 if response=="short" else 20}',xlabel='Target physical minutes / decisions (thousands)');ax.grid(alpha=.18)
    axes[0].set_ylabel('Evaluation mean reward / physical minute');axes[1].legend(fontsize=7)
    fig.suptitle('Stationary target h=1.2; fixed n=10; mean +/- training-seed SD (n=3)')
    savefig(fig,figs,'02_fast_slow_learning',True)
    order=['D-C_short','D-C_long','response_interaction_Dyna','response_interaction_DDQN','D-B_short','D-B_long','D-E_long']
    fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
    for i,name in enumerate(order):
        z=paired[paired.contrast==name].sort_values('seed');ax.scatter(i+np.linspace(-.1,.1,len(z)),z.effect,c=['#4e80a4','#c7883b','#6f9b6d'][:len(z)],s=30)
        if len(z):ax.plot([i-.18,i+.18],[z.effect.mean()]*2,color='black')
    for seed,color in zip(cfg['seeds'],['#4e80a4','#c7883b','#6f9b6d']):ax.scatter([],[],color=color,s=30,label=str(seed))
    ax.legend(title='Training seed',loc='lower right',fontsize=8)
    ax.axhline(0,color='gray',ls='--',lw=1);ax.set_xticks(range(len(order)),['D-C short','D-C long','Dyna\nlong - short','DDQN\nlong - short','D-B short','D-B long','D-E long']);ax.set_ylabel('Paired normalized AUC difference');ax.set_title('Each dot is one training seed; black line is mean; no episode pseudoreplication');ax.grid(axis='y',alpha=.18)
    savefig(fig,figs,'03_paired_effects')
    fig,axes=plt.subplots(2,2,figsize=(9,5),constrained_layout=True)
    for i,probe in enumerate(['source_validation','target_probe']):
        for j,target in enumerate(['Ti','Tb']):
            ax=axes[i,j]
            for response in ['short','long']:
                for arm in ARMS[2:4]+([ARMS[4]] if response=='long' else []):
                    z=wm[(wm.arm==arm)&(wm.response==response)&(wm.probe==probe)&(wm.target==target)&(wm.action==-1)].groupby('stage').MAE.mean()
                    stages=['target0','midpoint','final'];ax.plot(range(3),[z.get(s,np.nan) for s in stages],marker='o',ms=3,color=COLORS[arm[0]],ls='-' if response=='long' else '--',label=f'{response} {arm[0]}')
            ax.set_xticks(range(3),['pretrained / target0','midpoint','final']);ax.set(title=f'{probe}: {target}',ylabel='Native temperature MAE (C)',yscale='log');ax.grid(alpha=.18)
    axes[0,1].legend(fontsize=7);fig.suptitle('Fixed held-out probes; temperature errors exclude deterministic phase')
    savefig(fig,figs,'04_WM_fixed_probes')
    fig,axes=plt.subplots(2,2,figsize=(9,5),constrained_layout=True)
    firstseed=cfg['seeds'][0];firsteval=cfg['evaluation_seeds'][0]
    for j,response in enumerate(['short','long']):
        for lane,arm in enumerate(ARMS[2:4]):
            z=pd.read_csv(out/f'seed_{firstseed}'/response/arm/'final_evaluation_curves.csv');z=z[z.eval_seed.eq(firsteval)]
            axes[0,j].plot(z.minute+1,z.next_Ti,label=LABELS[arm[0]],color=COLORS[arm[0]])
            actions=z.action.to_numpy();edges=np.diff(np.r_[0,actions,0]);starts=np.flatnonzero(edges==1);ends=np.flatnonzero(edges==-1)
            axes[1,j].broken_barh([(int(a),int(b-a)) for a,b in zip(starts,ends)],(lane-.3,.6),facecolors=COLORS[arm[0]],edgecolors='none')
        axes[0,j].axhspan(21.5,22.5,color='gray',alpha=.15);axes[0,j].set(title=response,ylabel='Native Ti (C)');axes[1,j].set(xlabel='Physical minutes (colored = ON, white = OFF)',ylabel='Policy command',yticks=[0,1],yticklabels=['Dyna1','Dyna10'],ylim=(-.6,1.6),xlim=(0,240));axes[0,j].legend(fontsize=7)
    fig.suptitle(f'Fixed first training/evaluation seed ({firstseed}/{firsteval}); not chosen by performance')
    savefig(fig,figs,'05_fixed_initial_policy_curves')
    # ICONI export: exactly two core figures plus one compact descriptive table.
    for stem in ['01_physical_response','02_fast_slow_learning']:
        for ext in ['png','pdf','svg']:(paper/(stem+'.'+ext)).write_bytes((figs/(stem+'.'+ext)).read_bytes())
    rows=[]
    for _,r in summary.iterrows():
        rows.append(dict(response=r.response,arm=r.arm,AUC=f'{r.AUC_mean:.4f} +/- {r.AUC_std:.4f}',final_reward_per_minute=f'{r.final_reward_per_minute_mean:.4f} +/- {r.final_reward_per_minute_std:.4f}',final_band_percent=f'{100*r.final_band_fraction_mean:.1f} +/- {100*r.final_band_fraction_std:.1f}',final_Ti_MAE_C=f'{r.final_Ti_MAE_mean:.3f}',ON_minutes=f'{r.final_ON_minutes_mean:.1f}'))
    compact=pd.DataFrame(rows);compact.to_csv(paper/'table1_summary.csv',index=False);(paper/'table1_summary.md').write_text(table(compact)+'\n')
    (paper/'captions.md').write_text('Figure1. Prespecified synthetic two-node thermal response. Solid: target h=1.2; dashed: source h=1. Constant Tout=15C. Cb changes transient shape and pulse peak, while steady gain P/h remains unchanged within h. Pulse is one minute ON, then OFF. Normalized pulse uses its own peak; this does not remove the native-amplitude difference.\n\nFigure2. Stationary target control learning with identical one-minute decisions. Curves are mean and sample SD across three training seeds. The horizontal axis excludes separate source/pretraining/evaluation queries. No learned model is used recursively in planning.\n\nTable1. Three training seeds per cell; mean +/- sample SD. Final is the last fixed checkpoint. E is auxiliary, only long response. This is a synthetic benchmark, not calibrated irrigation or greenhouse field performance.\n')
    contrasts=ps.set_index('contrast');h1=contrasts.loc['D-C_long'];h2=contrasts.loc['response_interaction_Dyna']
    mf_short=contrasts.loc['B-A_short'];mf_long=contrasts.loc['B-A_long'];de=contrasts.loc['D-E_long']
    de_text='이 AUC 비교에서 target WM 적응의 이득은 관측되지 않았다.' if de.effect_mean<=0 else ('이 고정 설정의 AUC에서는 세 seed가 적응형 이득 방향으로 일치했다.' if de.positive_seeds==3 else 'AUC 차이의 평균은 양수지만 seed별 방향은 혼합됐다.')
    probe_long=wm[(wm.response=='long')&(wm.arm=='D_Dyna_10')&(wm.probe=='target_probe')&(wm.action==-1)&(wm.target=='Ti')].groupby('stage').MAE.mean()
    h1text='세 seed 모두 이득을 보였다' if h1.positive_seeds==3 else ('평균은 양수지만 seed별 방향이 혼합됐다' if h1.effect_mean>0 else '평균 이득이 관측되지 않았다')
    h2text='세 seed 모두 양수였다' if h2.positive_seeds==3 else ('평균은 양수지만 seed별 일관성은 없었다' if h2.effect_mean>0 else '느린 응답에서 이득이 더 크다는 방향은 지지되지 않았다')
    validation_result=read(out/'validation.json');xml=ET.parse(out/'pytest.xml').getroot();suite=xml if xml.tag=='testsuite' else xml.find('testsuite');tests=int(suite.attrib['tests']);skipped=int(suite.attrib.get('skipped',0));failures=int(suite.attrib.get('failures',0))+int(suite.attrib.get('errors',0))
    report=f'''# 물리적 응답시간과 real n-step / 독립 1-step planning

긴 물리적 응답에서 D(real10+독립1-step planning)−C(real1+동일 planning)의 AUC 차이는 **{h1.effect_mean:+.6f} ± {h1.effect_SD:.6f}**(seed SD)이며, {h1text}. Response interaction은 **{h2.effect_mean:+.6f}**이며, {h2text}.

## 실제 완료와 사전 동결

주 24개 중 **{runtime['main_complete']}개**, 보조 E까지 **{len(complete)}/27개** 완료했다. 실패 {sum(s['status']=='failed' for s in statuses)}, partial {sum(s['status']=='partial' for s in statuses)}, 미실행 {sum(s['status']=='not_run' for s in statuses)}개다. 각 주 조건은 {cfg['actual_steps']:,}회의 1분 target decision이다. Seed {cfg['seeds']}마다 short/long A/B/C/D를 마친 뒤 다음 seed로 갔고, 주 24개 후 E를 실행했다.

`design_manifest.json`은 물리 검사와 WM 학습 전에 환경·seed·n·평가·주 metric·예산 결정 규칙을 SHA로 등록했다. Baseline/Dyna 각 4,000-step에서 warmup 이후 실제 optimizer/planning/WM 속도를 측정했다. 제어 성능 평가는 하지 않았다. 속도만 사용한 27조건 60,000-step 예상은 {profile['estimate60000']:.2f}초여서 기본 예산을 유지했다. 최종 manifest는 주요 target Q 학습 전 **{manifest['frozen_at']}**에 동결했다. Seed, 상수, n, 평가 시점, 종료 기준을 결과에 맞춰 바꾸지 않았다.

기준 HEAD는 4610061이다. 기존 MountainCar 결과와 framework core/PPO, paju, 사용자 notebook을 보존했다. 현재 `MLPWorldModel`의 입력·검증·checkpoint 계약을 subclass로 재사용했다. 기본 ReLU/4D delta/보상·종료 head와 이번 요청의 차이는 새 실험 adapter에서 Tanh/2D 온도 delta/알려진 clock·reward로 처리했다. 현행 DDQN Model/bootstrap/TD0/NStep/update-rule과 factual replay 계약을 재사용했다.

## 물리적 응답

{table(phys[['response','h','steady_gain','t10','t50','t90','pulse_peak_minutes','pulse_peak_rise_C','pulse_first_minute_rise_C']])}

온도는 °C, 시간은 분이다. Ci=10 kJ/K, k=2 kJ/(min·K), P=12 kJ/min이며 Cb는 short=2, long=20 kJ/K다. Source h=1, stationary target h=1.2다. 매 1분 시작의 Tout=15+2sin(phi)를 그 분 동안 고정하고, scipy augmented `expm`으로 정확한 ZOH 전이를 계산했다. 네 조합의 Ad/Bd를 cache하며 원래 상태는 clip하지 않았다.

연속 고유값은 모두 음수이고 이산 spectral radius는 1 미만이다. 고정 입력 평형과 열수지를 대조했다. Tout=15에서 OFF 대비 1분 ON 후 OFF, 지속 ON을 분석했다. 같은 h에서 Cb가 달라도 정상상태 gain P/h는 같다. 다만 transient 모양과 pulse peak 크기도 달라진다. 첫 1분에도 반응이 있으므로 **thermal lag이며 순수 dead time은 아니다.** 다른 동적 특성이 모두 같은 순수 지연만의 효과로 해석하지 않는다.

Target의 Tout=13에서 full ON 평형 Ti=23°C는 목표 band를 넘을 수 있다. 이것은 물리적 가능성 검사이며 RL 성공으로 세지 않는다. command/reward/observation queue, action repeat, 응답시간만큼의 decision 확대는 없다. 상태는 두 온도와 causal sin/cos의 4D다. Cb/h/응답 label/source-target label은 네트워크에 주지 않았다.

## 제어 결과

{table(compact)}

표는 3개 학습 seed의 평균±sample SD다. ON 분과 MAE는 평균이며, 세부 SD·above/below·연속 ON 길이는 `results_summary.csv`에 있다. 마지막 checkpoint가 최종이다. Reward/minute는 native Ti_next가 band를 벗어난 크기의 음수이며, Ti MAE는 중심 22°C에 대한 오차다. 자연종료는 없고 모든 평가는 240분이다.

AUC는 고정 0/10/25/50/75/100% 지점의 평가 reward/minute를 사다리꼴 적분한 뒤 target budget으로 나눴다. 큰 값이 좋다. 별도 환경의 공통 10개 초기조건, epsilon=0, no-grad를 사용했고 학습 RNG/replay/optimizer/환경 fingerprint의 비간섭을 검사했다.

## 가설별 paired contrast

{table(ps)}

Model-free B−A는 short {mf_short.effect_mean:+.6f}(양수 {int(mf_short.positive_seeds)}/3), long {mf_long.effect_mean:+.6f}(양수 {int(mf_long.positive_seeds)}/3)다. n=10이 모든 구성에서 이득이라고 결론내리지 않는다. 보조 D−E는 {de.effect_mean:+.6f}(양수 {int(de.positive_seeds)}/3)다. {de_text} 마지막 성능과 학습곡선 평균을 구분한다.

긴 응답 D의 고정 target-probe Ti MAE는 {probe_long['target0']:.6f}→{probe_long['final']:.6f}°C다. 모델의 target 예측오차 감소가 제어 AUC 우위로 이어진다고 가정하지 않는다. Source/target h가 다른 상태에서 target 적응 뒤 source validation 오차도 함께 보고한다.

- H1: D−C long.
- H2: (D−C long)−(D−C short). 양쪽 응답에서 비슷하게 좋아지면 일반적인 n-step 이득일 수 있으며 느린 응답에 특이적인 이득의 증거는 아니다.
- Model-free interaction: (B−A long)−(B−A short).
- H3: 각 응답의 D−B. Planning뿐 아니라 source 사전정보·WM 적응·추가 계산을 포함한 구성 비교다.
- 보조 D−E long: 같은 Q0/WM0/빈 replay/빈 optimizer/RNG에서 시작한 target-adaptive 대 frozen WM이다.

Seed별 차이는 `paired_effects_seed.csv`, 원자료는 `results_seed.csv`에 있다. **반복 단위는 seed 3개다.** 평가 episode/분을 독립 학습으로 세지 않았고, p-value나 보편적 우월성을 주장하지 않는다. H1과 H2를 구분하며 반대·혼합 결과도 보존했다. 이번 열환경에 random-WM ablation은 없다. 기존 MountainCar 결과를 여기서 재입증했다고 확대하지 않는다.

고정 정책의 맥락은 다음과 같다. 같은 10개 초기조건에서 평가했으며 학습·checkpoint 선택에 사용하지 않았다. 최적 정답으로 취급하지 않는다.

{table(baseline_summary)}

## Source와 WM

{table(source)}

응답×seed마다 source h=1에서 20,000 transition을 수집했다. Episode별 random/threshold(Ti<22) 정책을 교대했다. Episode%5=4를 validation으로 고정했고 두 정책이 양쪽에 있다. 약 80/20 분할에서 실제 행수 차이는 episode 무결성 때문이다. 마지막 partial도 한 partition에만 남겼다. NPZ에 원래 trajectory, 정책, episode/minute, 4D 관측, 행동·보상·다음 관측과 종료 flag를 보존했다.

Target probe 1,000개/응답/seed는 평가 전용이며 fit·scale·checkpoint 선택에 쓰지 않았다. **Q 사전학습과 source의 Q replay 삽입은 0회다.** 입력 온도 transform은 모든 조건에 공통인 (T−22)/10, phase는 그대로다. Delta std와 진단 support 범위만 source train에서 정했다.

WM은 Tanh 64×64, 2D 온도 delta, Adam lr=.001, batch128, 최대 3,000 update다. 매 250 update의 source validation standardized delta MSE로만 checkpoint를 선택했다. Phase 회전, 예측 Ti_next로 계산하는 reward, 항상 false인 자연종료는 알려진 task 함수인 hybrid WM이다. Ad/Bd/Cb/h를 WM에 주입하지 않았다.

C/D는 같은 selected WM을 복사하고 별도의 빈 온라인 Adam에서 시작했다. Target의 실제 replay 128개 후 매 4분 한 번, batch128로 갱신했다. 생성 데이터를 WM fit에 넣지 않았다. E는 target0부터 WM과 optimizer를 동결했다. Raw 비유한은 실패이며, source train 온도 범위 이탈은 기록만 했다. 예측을 clip하거나 실제 다음 상태로 바꾸지 않았다.

`WM_metrics_all.csv`는 고정 source validation/target probe의 Ti/Tb 원단위 MAE와 action별 표본 수를 담는다. deterministic phase 오차와 섞지 않았다. `training_bins.csv`와 원래 interactions에는 update 전 factual 예측오차가 있다. 방문 분포가 달라지는 online 오차만으로 WM 정확도를 확정하지 않는다. 모델 정확도와 제어 성능은 별도 지표다.

## Q와 독립 1-step planning

Q는 Tanh64×64, Adam lr=.001/eps=1e−8, SmoothL1, batch64, clip norm10, gamma=.99다. Replay20,000, learning starts512, 매4분 Adam1회, target sync500 실제분을 썼다. 같은 seed의 모든 응답/arm은 동일 Q0와 고정 transform에서 시작했다. Epsilon1→.05를 처음20% 동안 선형 감소하고 이후 유지했다.

Real n=10은 실제 연속 trajectory의 reward와 마지막 bootstrap을 사용하는 **uncorrected off-policy n-step**이다. TimeLimit에서는 실제 마지막 next observation으로 bootstrap하되 reset trajectory를 이어 붙이지 않는다. WM의 TD1 replay 지원은 n-step readiness와 독립이다.

Planning K=1/beta=1/batch64는 실제 replay origin/action에서 딱 한 번 예측한다. Imagined chain과 planning 환경 query는 0이다. n=10이어도 planning target은 DDQN TD1이다. 같은 Q/target에서 real+planning gradient를 합산하고 clip 후 Adam을 한 번 수행했다. WM optimizer는 별도이며 Q loss를 WM에 역전파하지 않았다.

**1-step TD도 Markov 상태에서 정당하다.** n-step은 여러 실제 후속 결과를 target에 포함하는 방법이다. Action/보상 재정렬, 지연 제거, 부분관측 복원, 단일 action 효과 분리가 아니다. 긴 rollout 대조군이 없으므로 1-step planning의 multi-step 대비 우위도 주장하지 않는다.

## 비용과 실제 검증

```json
{json.dumps(ledger,ensure_ascii=False,indent=2)}
```

Source validation은 source query의 부분집합으로 중복 집계하지 않았다. Profile/fixture/validator/context 정책 query를 별도로 셌다. 알려진 행렬로 계산한 물리 진단 전이 수는 `physics_validation.json`에 있으며 학습 데이터나 정책 episode로 세지 않는다. 모델 생성행은 새 환경 query나 독립 실험이 아니다. Source·사전학습·추가 계산 비용을 숨긴 총 sample complexity 감소를 자동 주장하지 않는다.

학습 phase 합계, context/IO를 포함한 실제 worker 경과, profile, 최종 validator, 전체 elapsed를 구분했다. Worker phase receipt는 `worker_receipts.json`, 세부 비용은 `compute_costs.csv`다. 실패·partial·미실행과 제외 비용은 status/receipt에 보존한다.

관련 pytest **{tests-skipped-failures} passed / {skipped} skipped / {failures} failed**. 실제-run validator는 **{len(validation_result['conditions'])}개 완료 조건에서 통과**했다. 다음을 fixture와 실제 데이터에서 구분해 대조했다.

- exact ZOH 대 독립 ODE, 열수지·안정성·평형, full observation·causal phase·TimeLimit.
- 실제 batch의 n=10/TD1 target, 실제 replay origin, 합산 gradient와 독립 수동 Adam 수식, real target sync clock.
- Source SHA·episode split·train-only scale, selected WM/optimizer, 미학습 Q0.
- WM의 실제 parameter L2 변화·optimizer step, E tensor/optimizer 불변.
- 평가 비간섭과 최종 checkpoint의 동일 10episode action SHA·return 재현.

Validator optimizer step은 0이며 환경 query는 비용에 포함했다. `actual_run_checks.csv`에 실제 WM parameter 변화량과 optimizer count가 있다. `final_ON_runs.csv`에는 연속 ON 구간과 창 양끝의 censor 상태가 있다. 보호 파일 **{validation_result['protected_files']}개**의 변경은 `{validation_result['changed_protected_files']}`다. 이전 관수 원자료의 대규모 재해시는 하지 않았다.

## 그림과 ICONI 산출물

![물리 응답](figures/01_physical_response.png)
![학습곡선](figures/02_fast_slow_learning.png)
![Paired 효과](figures/03_paired_effects.png)
![고정 WM probe](figures/04_WM_fixed_probes.png)
![고정 초기조건의 정책 곡선](figures/05_fixed_initial_policy_curves.png)

`paper/`에는 핵심 그림2개 PNG/PDF/SVG, 요약표1개 CSV/Markdown, 캡션이 있다. 마지막 정책 곡선은 사전 목록의 첫 학습/평가 seed를 사용했으며 성능으로 고르지 않았다. ELI5 notebook은 저장 결과만 읽고 새 학습·추론·환경 step을 실행하지 않는다. 논문 DOCX나 기존 양식은 수정하지 않았다.

이것은 사전 고정된 synthetic physics benchmark다. 관수 현장 성공, 교정된 greenhouse digital twin, 물리적 10분 지연 해결로 확대하지 않는다. Target은 stationary이며 MountainCar 중도 A→B 적응 실험과 구분한다.

## 근거와 재현

RC network의 열전달·축열 표현은 [Bacher & Madsen2011 DTU 저자원고](https://backend.orbit.dtu.dk/ws/portalfiles/portal/126769045/modelselection09.pdf)와 [LBNL Modelica RC UsersGuide](https://simulationresearch.lbl.gov/modelica/releases/latest/help/Buildings_ThermalZones_ReducedOrder_RC_UsersGuide.html)를 확인했다. 이 benchmark의 회로·상수는 해당 문서의 실측 추정값이 아닌 사용자 지시의 사전 정의값이다. Modelica나 새 패키지는 설치하지 않았다.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python -m experiments.thermal_response_run --prepare-only
python -m experiments.thermal_response_run --profile-only --run NEW_RUN
python -m experiments.validate_thermal_response --smoke-only --run NEW_RUN
python -m experiments.thermal_response_run --worker-only --run NEW_RUN
python -m experiments.validate_thermal_response --run {out.relative_to(Path(__file__).resolve().parents[1])}
python -m experiments.thermal_response_report --run {out.relative_to(Path(__file__).resolve().parents[1])}
python notebooks/benchmarks/execute_thermal_response.py --run {out.relative_to(Path(__file__).resolve().parents[1])}
```

기존 paju venv를 읽어 사용했다. API 자료 수집/현장 장치 명령/push는 0회다. 기존 결과를 덮어쓰지 않고 완료 worker를 재학습하지 않는다. Status/checkpoint/optimizer/replay/RNG resume과 source provenance는 새 run에만 저장했다.
'''
    (out/'report.md').write_text(report)
    return ledger

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();print(generate(a.run))
