"""Saved tables only: report, four scientific figures, notebook and offline HTML.

This module does not import experiment models, torch, or environments.
"""
import argparse
import base64
from datetime import datetime
import html
import hashlib
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
read=lambda p:json.loads(Path(p).read_text())


def table(df):
    def fmt(x):
        return f'{x:.6g}' if isinstance(x,(float,np.floating)) else str(x).replace('|','/')
    return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(x) for x in row)+' |' for row in df.itertuples(index=False,name=None))


def savefig(fig,out,name):
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    for ext in ('png','svg'):
        fig.savefig(out/'figures'/(name+'.'+ext),dpi=165,bbox_inches='tight')
    plt.close(fig)


def draw(out,timeline,targets,gaps,pulses,checkpoints):
    (out/'figures').mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    arms=['R1P1','R10P1','R1P10','R10P10'];seeds=sorted(timeline.seed.unique())
    fig,axes=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    for ax,response in zip(axes,['long','short']):
        d=timeline[(timeline.response==response)&timeline.arm.isin(arms)]
        steps=sorted(d.step.unique());grid=[];labels=[];notes=[]
        for arm in arms:
            for seed in seeds:
                g=d[(d.arm==arm)&(d.seed==seed)].set_index('step').reindex(steps)
                grid.append(g.mean_ON.values);labels.append(f'{arm} / {str(seed)[-2:]}')
                notes.append([f"ON {int(x.all_ON)}/10" if x.all_ON==10 else 'OFF 10/10' if x.all_OFF==10 else '' for x in g.itertuples()])
        im=ax.imshow(grid,vmin=0,vmax=240,cmap='coolwarm',aspect='auto')
        for i,row in enumerate(notes):
            for j,note in enumerate(row):
                ax.text(j,i,note,ha='center',va='center',fontsize=7,color='black')
        ax.set_xticks(range(len(steps)),steps,rotation=35);ax.set_yticks(range(len(labels)),labels)
        ax.set(title=response,xlabel='Saved evaluation checkpoint (factual min)',ylabel='Arm / learner seed suffix')
    fig.colorbar(im,ax=axes,label='Mean ON minutes / 240 (10 fixed resets)',shrink=.75)
    fig.suptitle('Observed policy bias: each row is one learner seed; onset between checkpoints unknown')
    savefig(fig,out,'01_policy_timeline')

    fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True)
    names=['model','feedback','behavior'];colors=['#d07a16','#7873be','#168c83']
    for col,response in enumerate(['long','short']):
        g=targets[(targets.response==response)&(targets.arm=='R10P10')]
        for row,mode in enumerate(['signed','absolute']):
            ax=axes[row,col]
            for name,color in zip(names,colors):
                tmp=g.assign(value=g[name] if mode=='signed' else abs(g[name])).groupby(['seed','step']).value.mean().reset_index()
                m=tmp.groupby('step').value.agg(['mean','std'])
                ax.plot(m.index,m['mean'],label=name,color=color,marker='o')
                for seed,z in tmp.groupby('seed'):
                    ax.scatter(z.step,z.value,color=color,s=14,alpha=.45)
            ax.axhline(0,color='grey',lw=.7);ax.set(title=f'{response} R10P10 / {mode}',xlabel='Actual pre-update factual minute',ylabel='Same-origin target difference (reward units)')
            ax.legend(fontsize=9);ax.grid(alpha=.15)
    fig.suptitle('WM target - factual target = same-action model error + greedy feedback + behavior continuation\nDots: three learner-seed averages; absolute sizes are not shares or causal percentages')
    savefig(fig,out,'02_target_decomposition')

    fig,axes=plt.subplots(2,2,figsize=(13,8))
    branches=['A_combined','B_real_only','C_planning_only','D_real1','E_planning1','F_oracle_same_actions','A_fresh_Adam']
    for col,response in enumerate(['long','short']):
        ax=axes[0,col];d=checkpoints[(checkpoints.response==response)&(checkpoints.arm=='R10P10')]
        for seed,g in d.groupby('seed'):
            z=g.groupby('step').gap.mean();ax.plot(z.index,z.values,marker='o',label=str(seed))
        ax.axhline(0,color='grey',lw=.7);ax.set(title=f'{response} R10P10 / same 32 raw probes',xlabel='Saved post-update checkpoint (min)',ylabel='Mean Q(ON) - Q(OFF)');ax.legend(fontsize=8);ax.grid(alpha=.15)
        ax=axes[1,col];d=gaps[(gaps.response==response)&(gaps.arm=='R10P10')&(gaps.step==1000)]
        for i,name in enumerate(branches):
            g=d[d.branch==name].groupby('seed').gap_delta.mean().reindex(seeds)
            for offset,(seed,value),color in zip(np.linspace(-.12,.12,len(g)),g.items(),['#1f77b4','#ff7f0e','#2ca02c']):
                ax.scatter(i+offset,value,s=35,color=color)
            if len(g):ax.plot([i-.2,i+.2],[g.mean(),g.mean()],color='black')
        ax.set_xticks(range(len(branches)),['A','B real','C plan','D real1','E plan1','F oracle','fresh A'],rotation=28)
        ax.axhline(0,color='grey',lw=.7);ax.set(title=f'{response} / exact pre-update state at1000',ylabel='Single Adam step: mean probe gap change');ax.grid(axis='y',alpha=.15)
    fig.suptitle('Policy-level gap and local clone effects are different measurements\nEach branch starts from the same pre-update Q/Adam; F keeps the entire actual action sequence')
    savefig(fig,out,'03_probe_gap_interventions')

    fig,axes=plt.subplots(2,2,figsize=(13,7),sharex=True)
    for col,response in enumerate(['long','short']):
        d=pulses[pulses.response==response]
        for field,style in [('delta_Ti','-'),('delta_Tb','--')]:
            g=d.groupby('horizon')[field].mean();axes[0,col].plot(g.index,g.values,style,marker='o',label=field)
        for probe,g in d.groupby('probe'):
            axes[1,col].plot(g.horizon,g.discounted_reward_delta,alpha=.35,marker='.')
        axes[0,col].set(title=response,ylabel='ON pulse - OFF pulse (degrees C)');axes[0,col].legend()
        axes[1,col].set(xlabel='Prefix horizon (physical min)',ylabel='Discounted reward-prefix difference')
        for row in (0,1):axes[row,col].set_xscale('log');axes[row,col].axhline(0,color='grey',lw=.6);axes[row,col].grid(alpha=.15)
    fig.suptitle('First minute ON vs OFF, then identical OFF continuation for100min\nPhysics responds before a band-limited reward necessarily distinguishes actions; this is not Q* or a CAP test')
    savefig(fig,out,'04_physical_pulse')


def summarize(out):
    tick=time.perf_counter();out=Path(out).resolve()
    load=lambda name:pd.read_csv(out/(name+'.csv'))
    ledger=read(out/'query_compute_ledger.json');manifest=read(out/'manifest.json')
    timeline=load('policy_timeline');targets=load('same_origin_targets');clones=load('clone_interventions');gaps=load('probe_gap_changes');pulse=load('physical_pulse');checkpoints=load('checkpoint_probe_gaps')
    actual_horizons=load('oracle_factual_validation')[['response','arm','seed','step','origin_id','horizon']].rename(columns={'horizon':'actual_horizon'})
    targets=targets.merge(actual_horizons,on=['response','arm','seed','step','origin_id'],validate='one_to_one')
    targets.to_csv(out/'same_origin_targets_enriched.csv',index=False)
    behavior=load('behavior_continuation');samples=load('actual_sample_terms')
    components=['model','feedback','behavior','one_model','horizon']
    seed=targets.groupby(['response','arm','seed','step'])[components].mean().reset_index()
    seed.to_csv(out/'target_decomposition_seed.csv',index=False)
    detailed=targets.groupby(['response','arm','seed','step','action','band'])[components+[c+'_reward' for c in components]+[c+'_bootstrap' for c in components]].mean().reset_index()
    detailed.to_csv(out/'target_decomposition_action_state.csv',index=False)
    b=behavior.groupby(['response','arm','seed','step']).agg(windows=('origin_id','size'),mismatched_windows=('any_mismatch','sum'),nongreedy=('nongreedy','sum'),future_actions=('future_actions','sum'),random_branches=('logged_random_branches','sum'),mean_age=('age','mean')).reset_index()
    b['nongreedy_rate']=b.nongreedy/b.future_actions.replace(0,np.nan);b['mismatch_window_rate']=b.mismatched_windows/b.windows
    b.to_csv(out/'behavior_support_seed.csv',index=False)
    clip=clones[clones.branch=='A_combined']
    clone_seed=gaps.groupby(['response','arm','seed','step','branch']).gap_delta.mean().unstack('branch').reset_index()
    for branch in ['B_real_only','C_planning_only','D_real1','E_planning1','F_oracle_same_actions','A_fresh_Adam']:
        clone_seed[branch+'_minus_A']=clone_seed[branch]-clone_seed.A_combined
    clone_seed.to_csv(out/'clone_effects_seed.csv',index=False)
    gaps.groupby(['response','arm','seed','step','branch','band'])[['gap_before','gap_after','gap_delta','OFF_delta','ON_delta']].mean().reset_index().to_csv(out/'probe_gap_action_state.csv',index=False)
    samples.groupby(['response','arm','seed','step','branch','action','band']).agg(rows=('row','size'),reward_sum=('reward_sum','mean'),bootstrap=('bootstrap','mean'),target=('target','mean'),TD=('TD','mean'),linear_fraction=('linear_SmoothL1','mean'),age=('age','mean'),outside_range_fraction=('outside_source_range','mean')).reset_index().to_csv(out/'actual_action_state_support.csv',index=False)
    draw(out,timeline,targets,gaps,pulse,checkpoints)
    main=clone_seed[clone_seed.arm=='R10P10']
    at1=main[main.step==1000]
    action_shifts=gaps[(gaps.arm=='R10P10')&(gaps.step==1000)&(gaps.branch=='A_combined')].groupby(['response','seed'])[['OFF_delta','ON_delta','gap_delta']].mean().reset_index()
    action_shifts.to_csv(out/'actual1000_probe_action_shifts.csv',index=False)
    # All claims are seed-level descriptive summaries; probes are never replicates.
    target_sizes=targets[targets.arm=='R10P10'].groupby(['response','seed'])[components].agg(lambda x:float(abs(x).mean())).groupby('response').mean()
    local=at1.groupby('response')[['A_combined','B_real_only_minus_A','C_planning_only_minus_A','D_real1_minus_A','E_planning1_minus_A','F_oracle_same_actions_minus_A','A_fresh_Adam_minus_A']].mean()
    mismatch=b[(b.arm=='R10P10')&(b.step==1000)][['response','seed','nongreedy_rate','mismatch_window_rate','mean_age']]
    local_all=main.groupby(['response','seed'])[['D_real1_minus_A','E_planning1_minus_A','F_oracle_same_actions_minus_A']].agg(lambda x:float(abs(x.dropna()).mean())).groupby('response').mean()
    at1[['response','seed','A_combined','B_real_only','C_planning_only','D_real1','E_planning1','F_oracle_same_actions','A_fresh_Adam']].to_csv(out/'R10P10_actual1000_seed_effects.csv',index=False)
    hypotheses=[
        dict(hypothesis='H0',observation='independent actual origin/action/reward/DDQN/endpoint/boundary/unit checks pass; A reproduces saved weights and Adam',local_intervention='A same actual targets/gradient/clip/optimizer',weakened='tested input, boundary and target-computation bugs',unresolved='not proof all implementation errors absent; float64 native hidden state not saved',grade='no actual-path error found in tested scope'),
        dict(hypothesis='H1',observation='actual future nongreedy and recorded exploration branches; matched-origin behavior term',local_intervention='oracle greedy vs recorded behavior at same frozen Q and state',weakened='horizon alone implies same continuation policy',unresolved='policy drift plus exploration; Q bootstrap is not Q*; target difference alone not trajectory causality',grade='direct target mechanism; full bias cause not identified'),
        dict(hypothesis='H2',observation=f'actual A reproduced; {int((clip.gradient_norm>10).sum())}/{len(clip)} clips active',local_intervention='B/C/D/E/F/fresh A single steps with original moments; real1 and planning1 hold origin fixed',weakened='raw gradient cosine determines Adam gap direction',unresolved='moment history and nonlinear shared representation; single step does not recover long-run training counterfactual',grade='direct local action-gap mechanism'),
        dict(hypothesis='H3',observation='same-action WM-oracle reward/bootstrap discrepancies measured',local_intervention='F replaces all planning targets using identical full logged planning action sequences',weakened='WM transition error alone necessarily dominates local gap bias',unresolved='past WM errors could shape Adam and Q; no full-history oracle intervention; no claim of paired optimal action ranking',grade='local WM transition contribution quantified'),
        dict(hypothesis='H4',observation='replay ages, action/state support and pending suffix separately tabulated',local_intervention='fixed32raw probes and both-action Q changes under isolated clone branches',weakened='action target means without matched state explain policy direction',unresolved='distribution vs shared-network geometry vs optimizer history not fully isolated',grade='shared-network local effects observed; distribution causality unresolved'),
        dict(hypothesis='H5',observation='same-continuation pulse has physical effect; early band reward can remain equal',local_intervention='first1min ON/OFF then identical OFF; prefixes reused',weakened='no immediate reward difference means no action effect',unresolved='no experiment establishes TD credit propagation as dominant bottleneck or resolution of CAP',grade='physical lag separated from reward and learned Q')]
    pd.DataFrame(hypotheses).to_csv(out/'hypothesis_evidence.csv',index=False)
    mcroot=ROOT/'runs/mountaincar_adaptive/20261016_200713'
    mc=read(mcroot/'manifest_frozen.json');thermal=read(ROOT/'experiments/thermal_response_config.json')
    mcfg=mc.get('config',read(mcroot/'config.json'))
    # Extend the lineage table with files consumed by this saved-only phase.
    inventory=load('evidence_inventory')
    extra=[]
    for p in [mcroot/'manifest_frozen.json',mcroot/'config.json',mcroot/'report.md',ROOT/'experiments/mountaincar_adaptive.py']:
        extra.append(dict(path=str(p),role='saved MountainCar configuration/shift continuity; no new execution',grade='actual',reason='',sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size,modified_ns=p.stat().st_mtime_ns))
    for filename in ['original_frozen_manifest.json','amendment_frozen.json','selection_frozen.json','config.json']:
        prior_manifest=Path(manifest['prior_run'])/filename
        read(prior_manifest)
        extra.append(dict(path=str(prior_manifest),role='prior thermal_sweep preserved original design + sweep amendment + frozen selection/config',grade='actual',reason='',sha256=hashlib.sha256(prior_manifest.read_bytes()).hexdigest(),bytes=prior_manifest.stat().st_size,modified_ns=prior_manifest.stat().st_mtime_ns))
    old_alias=inventory.path==str(Path(manifest['prior_run'])/'manifest_frozen.json')
    inventory.loc[old_alias,'reason']='this generic filename absent; actual original_frozen_manifest.json linked separately; no missing scientific manifest imputed'
    prior_run=Path(manifest['run'])
    statuses=read(prior_run/'run_status.json')
    for s in statuses:
        if s['arm'] not in ['DDQN1','DDQN10']:continue
        for n in ['initialization.json','Q_updates.csv.gz','checkpoint_0.pt']:
            p=Path(s['folder'])/n
            extra.append(dict(path=str(p),role='DDQN saved initial-Q and log context; no clone inference',grade='actual',reason='',sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size,modified_ns=p.stat().st_mtime_ns))
    p=out/'common_probes.csv'
    extra.append(dict(path=str(p),role='new fixed common probe states, not a historical update batch',grade='representative',reason='deterministic stratified selection before inference',sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size,modified_ns=p.stat().st_mtime_ns))
    extra.append(dict(path='NA:historical_update_RNG',role='per-update original sampling RNG state',grade='unavailable',reason='not persisted in historical actual batch trace; fixed sampled IDs and full batches are available',sha256=None,bytes=None,modified_ns=None))
    pd.concat([inventory,pd.DataFrame(extra)],ignore_index=True).drop_duplicates('path').to_csv(out/'evidence_inventory.csv',index=False)
    comparison=pd.DataFrame([
        ('Q at evaluated target start','cold Q; source only initializes WM','warm Q from60000A interactions; same Q/Adam across gravity shift'),
        ('real n / planning horizon','1or10 / 1or10','3 / 1'),('epsilon at start/shift','1 at t1; .9209125 at t1000','.07 at B shift; global schedule not restarted'),
        ('reward','negative distance next native Ti to[21.5,22.5]','-1 each step until goal/time limit'),('gamma',str(thermal['gamma']),str(mcfg['gamma'])),
        ('Q architecture/lr','64x64 Tanh / .001','256x256 ReLU / .004'),('batch/replay','64 /20000','128 /10000'),
        ('Q updates/interaction','1 per4 after512','8 per16 after1000'),('target sync factual clock','500','600'),
        ('source cost','20000 per seed/response; pretrained WM cost historical','40000 per seed; pretrained WM cost historical'),
        ('comparison limit','cold target learning plus WM prior','warm-Q dynamics-shift adaptation; no one-factor cross-environment explanation')],columns=['item','thermal','MountainCar'])
    comparison.to_csv(out/'mountaincar_configuration_comparison.csv',index=False)
    facts=[]
    for response in ['long','short']:
        z=target_sizes.loc[response]
        facts.append(f"{response} R10P10의 같은-origin 평균 절대 target 성분(전체 지정 시점, seed별 집계 후 평균): 모델 {z['model']:.6g}, feedback {z['feedback']:.6g}, behavior continuation {z['behavior']:.6g}. 이 크기는 원인 기여율이 아니다.")
    strongest='검사한 실제 경로에서 H0 구현 오류를 발견하지 않았다. 실제 pre-update Q·Adam으로 A를 재현했다. Behavior와 현재 greedy continuation은 같은 시작점에서도 서로 다른 target을 만들었고, real/planning horizon·Adam 이력·공유 network의 국소 gap 효과가 함께 관측됐다. 초기 정책 쏠림의 단일 충분 원인은 미확정이다.'
    seed1000=at1[at1.response=='short'].sort_values('seed')
    local_diagnosis=('Short R10P10의1000분 실제 A는 세 seed 모두 gap을 ON 쪽으로 움직였다('+', '.join(f'{x:+.6f}' for x in seed1000.A_combined)+'). '
        'F의 동일 행동열 oracle 교체로 A 대비 바뀐 gap은 '+', '.join(f'{x:+.6g}' for x in seed1000.F_oracle_same_actions_minus_A)+'다. '
        'D의 real1 교체도 세 seed 모두 이 시점의 ON gap 증가를 제거하지 않았고 오히려 A보다 증가시켰다. E의 planning1 효과 방향은 혼합이다. '
        'Fresh Adam은 두 seed에서 증가 방향을 음수로 뒤집었으나 첫 seed에서는 더 크게 증가시켰다. 따라서 단순 real10 길이 오류나 현재 WM 전이 오차만의 설명은 약해지고, Adam 이력·공유 표현의 국소 전달을 함께 봐야 한다. '
        '검사한144개 실제 A에서 clip은 한 번도 활성화되지 않아 합산 clipping이 이144개 update의 원인이라는 설명은 약해진다.')
    validation=read(out/'validation.json') if (out/'validation.json').exists() else {'status':'pending'}
    report=f'''# Thermal 초기 정책 쏠림: 저장된 실제 update 감사

{strongest}

관측: short R10P10은 저장된1000/2000/4000/6000/10000분 평가에서 매 시점30/30 episode가 전부 ON이었다. 반복 단위는 학습 seed3개이며30reset을30학습으로 세지 않는다. 정확한 쏠림 발생 시점은 저장 지점 사이에서 알 수 없다. 단일 update 진단은 전체 학습곡선 원인 판정과 구분한다.

## 직접 확인한 경로와 국소 개입

실제 `thermal_planning.train_cell`/캐시 `thermal_sweep.train_cell` → `ThermalReplay.sample` → factual n-step / detached WM recursive planning → `combined_update` → SmoothL1 두 loss gradient 합 → norm10 clip → 단일 Adam이다. Target sync는 factual500분이며1000분 snapshot은 그 시점 sync 전, 평가 checkpoint는 Q update와 sync 후다. WM fit은 같은 분 Q update보다 먼저다. 500checkpoint를512pre-state로 사용하지 않았다.

{chr(10).join(facts)}

{local_diagnosis}

1000분 R10P10의 공통32probe 평균 gap 변화. 각 값은 seed별 평균 후3seed 평균이며, B~F/fresh 열은 A와의 국소 차이다. 각 branch는 같은 원본에서 한 번만 update했다.

{table(local.reset_index())}

평균이 seed별 방향을 숨길 수 있으므로1000분의 실제 branch gap 변화 원값도 제시한다:

{table(at1[['response','seed','A_combined','B_real_only','C_planning_only','D_real1','E_planning1','F_oracle_same_actions','A_fresh_Adam']])}

같은32probe에서 A가 양쪽 action 점수를 실제로 움직인 양:

{table(action_shifts)}

Short seed29/30에서는 두 Q가 모두 감소하면서 OFF Q가 더 크게 하락해 ON−OFF gap이 증가했다. Seed28에서는 OFF Q 감소와 ON Q 소폭 증가가 함께 나타났다. 이는 같은-state에서 실제 Adam 후 확인한 직접 경로다. Target action별 평균만으로 이런 공유 network·moment 전달을 설명할 수 없다.

전체 지정 시점에서 |branch−A|의 seed별 평균 후3seed 평균:

{table(local_all.reset_index())}

실제1000분 real10 후속 행동 불일치(첫 action 제외):

{table(mismatch)}

수집 시 random branch는 실제 로그에서 확인했다. Update 전 Q와의 nongreedy는 그 branch와 같지 않으며 policy drift도 포함한다. Binary epsilon/2 이론값으로 관측을 대신하지 않았다. 실제 epsilon은t−1 counter이므로1000분 .9209125다.

## H0와 재현 정확도

{ledger['completed_actual_snapshots']}/144 snapshot에서 실제 표본·독립 target·단일 update 경로를 검사했다. Actual A의 최대 parameter 오차 {clip.actual_A_parameter_max_error.max():.6g}, Adam state 오차 {clip.actual_A_optimizer_max_error.max():.6g}. 합산 gradient norm10 clip 활성은{int((clip.gradient_norm>10).sum())}/{len(clip)}회다. SmoothL1 선형 구간/누적 reward/bootstrap/양쪽 action Q 변화/층별 norm은 actual_sample_terms.csv와 clone_interventions.csv에 있다.

입력은 raw[Ti,Tb,sin,cos]이고 Q와 WM 입력에서 온도만(T−22)/10으로 한 번 변환한다. Delta std는 source-train native °C이며 예측 delta에 한 번 곱한다. Action0=OFF/1=ON이다. Reward는 integrated next native Ti의 band 음수 거리다. float32 관측으로 float64 native 상태를 복원하므로 oracle 사실 경로 검증은 명시적6e−6 관측 반올림 허용오차를 사용했다. 그 검증을 통과한 뒤에만 oracle target을 해석했다. 정밀도 한계를 관측값 조작으로 숨기지 않았다.

실제 마지막 next state, gamma^m, online argmax/target evaluation, TimeLimit bootstrap, boundary 단축, detached planning, greedy 재입력, origin당target1개를 검사했다. Pending suffix로 real n-window에서 빠지는 행과 planning TD1 pool 차이는 replay_support.csv에 있다. 일반 framework의 scalar numpy.bool→Transition.to_batch/MC terminated-only 경로는 direct tensor replay와 DDQN 경로에 호출되지 않는다. 기존 전체 회귀 실패를 고치거나 모든 버그 부재로 해석하지 않았다.

## 같은-origin 대수 분해

YM10−YF10=(YM10−YO10)+(YO10−YG10)+(YG10−YF10). 같은 행동열 WM 오차 / 예측 상태의 greedy feedback 차이 / behavior와 현재 greedy continuation 차이를 분리했다. YM1−YF10=(YM1−YO1)+(YO1−YG10)+(YG10−YF10)도 독립 확인했다. Reward합과 endpoint bootstrap을 각각 저장했다. Common-origin은 actual real batch의 완전한 factual10분 지원 origin을 action별 ID 오름차순 최대8개 선택한 새 진단이며 과거 독립 planning batch와 같다고 주장하지 않는다. F는 전체 실제 planning batch의 원래 행동열을 oracle에 open-loop 재생했으며 feedback greedy로 바꾸지 않았다. Oracle Y에는 부정확할 수 있는 같은 Q bootstrap이 있어 Q* 정답이 아니다.

## 가설별 판단

{table(pd.DataFrame(hypotheses)[['hypothesis','grade','unresolved']])}

H1/H2/H4의 결합이 현재 가장 강한 설명이다. [추측입니다] 높은 초기 탐색에서 수집한 behavior continuation의 reward/endpoint와 현재 greedy planning backup이 서로 다른 값을 가르치고, 공유 표현과 Adam 이력이 그 압력을 상태 전반의 action gap으로 옮겼을 수 있다. 다만 큰 target 성분이 자동으로 큰 gap 원인이라는 뜻은 아니다. D/E/F/B/C의 actual snapshot 단일-step 차이만 직접 국소 인과 근거다. WM 오차가 작게 보이는 국소 결과도 과거 WM 오류가 Q/Adam을 바꾼 가능성을 배제하지 않는다. Raw gradient cosine의 부호로 정책 개선/악화를 판정하지 않는다.

## 물리 반응과 신호, MountainCar 맥락

고정 probe8개/response에서 첫1분만ON/OFF, 이후100분 동일OFF를 적용하고 H1/3/10/30/100prefix를 재사용했다. 물리적 ΔTi/ΔTb와 discounted reward-prefix를 분리했다. Band에서 reward0이어서 물리 변화가 reward 차이로 즉시 보이지 않을 수 있다. 이는 current greedy나 최적 정책 평가가 아니며 TD credit propagation이 주된 병목이었거나 CAP를 해결했다는 증거가 아니다.

물리 pulse의 사전 고정 첫8probe는 두 response 모두 band 상태다. Cold/hot 물리 pulse는 이번에 실행하지 않았고 그 그룹은NA다. 전체32공통probe의 Q gap에는 cold/band/hot가 모두 포함돼 있다.

{table(comparison)}

MountainCar는 기존 manifest/config/report와 shift 코드만 읽었고 새 실행은0이다. B는 A60000분 학습한 Q/Adam으로 시작한다. Thermal cold Q와 비교해 물리 지연/reward 한 가지만으로 성공 차이를 설명하지 않는다.

## 자료 등급·보존·비용·검증

evidence_inventory.csv는 읽은 실제 파일SHA/역할을, snapshot_lineage.csv는 actual pre/post 시점을 기록한다. Snapshot의 Q/WM/target/Adam과 fixed batch가 충분해 실제 update 재현은actual이다. 과거 update RNG 전체 상태는 저장 trace에 없어unavailable이며 과거 행동 선택을 재실행하지 않았다. Historical replay는 factual prefix와 origin ID로 대조했고 원본 resume/replay/RNG를 로드하거나 진전시키지 않았다. Representative common-origin targets와 fresh Adam은 별도 표시했다. Synthetic fixture를 actual-run으로 보고하지 않는다.

연결된 thermal_sweep는 보존한 original_frozen_manifest.json과 sweep amendment_frozen.json, selection_frozen.json/config.json을 함께 연결했다. Generic manifest_frozen.json 경로는 존재하지 않는 별칭으로 기록하고 실제 파일의 SHA를 별도로 연결했다.

Worker 상태 {ledger['status']}, {ledger['worker_seconds']:.2f}/{ledger['worker_cap_seconds']}초. Oracle step query {ledger['diagnostic_oracle_step_queries']}/200000, clone Adam {ledger['diagnostic_clone_Adam_steps']}/1000, clone backward {ledger['diagnostic_clone_backward_calls']}. Production Q/WM gradient0, source/pretrain/새 trajectory/새seed/장기재학습/튜닝/API/장치/push0. Forward의 실제 call/row수는 query_compute_ledger.json에 있다. 입력SHA변경{len(ledger['changed_input_paths'])}, global RNG비간섭={ledger['original_global_RNG_unchanged']}이다. 준비·보고·전체 elapsed는 delivery_validation.json에 별도 기록한다.

Saved-only validator: {validation['status']}. 관련 pytest만 실행하며 전체 회귀의 기존 무관 실패는 반복하지 않는다(사용자 명시 범위). 실제 그림4개와 HTML 검수 범위는 delivery_validation.json을 따른다. Notebook/HTML은 저장된 표와 이미지만 읽으며 model load/추론/optimizer/oracle query0이다.

## 재현과 가장 작은 후속 개입

다음은 재현 명령 템플릿이다. 이번 실제 명령과 실행 결과, 초기 임시 폴더명에서 실제 KST 폴더명으로 정리한 내역은 execution_receipt.json에 기록한다. 새 output 경로가 필요하다.

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 /Users/labuser/Documents/ChatGPT/논문연구/paju/preprocessing/irrigation_qc/.venv/bin/python -m experiments.thermal_cause_audit --out runs/thermal_cause_audit/NEW_KST_TIMESTAMP
python -m experiments.thermal_cause_audit_terms --run {out.relative_to(ROOT)}
python -m experiments.validate_thermal_cause_audit --run {out.relative_to(ROOT)}
python -m experiments.thermal_cause_audit_report --run {out.relative_to(ROOT)}
```

첫 명령을 다시 실행하면 독립 진단 비용이 다시 발생한다. 기존 source/WM/Q는 갱신하지 않는다. Branch별 oracle target 상세 행은 별도 terms단계에서 기존 행동열을 재계산했으며 그 query비용도 누적 ledger에 포함했다. 추가 backward/Adam은0이다. 실제 runtime과 실행 명령은 delivery_validation.json에 기록한다.

단일 원인을 확정하려면 추가 분리가 필요하다. 가장 작은 다음 개입은 같은1000분 snapshot·원래 Adam을 고정한 채 behavior real10을 oracle current-greedy10으로만 교체한 단일 update를 동일 origin에서 비교하는 것이다. 이번에는 실행하지 않았다. D는 horizon1교체이므로 continuation만 바꾸는 그 개입과 다르다. 전체 정책 쏠림의 충분 원인을 검증하려면 그 다음에야 별도 학습 개입 승인이 필요하다.

배경: [Sutton & Barto Ch7](https://www.incompleteideas.net/book/bookdraft2018mar21.pdf)(이번 fetch timeout; 내용에 근거한 새 인용 없음), [Fedus et al.2020](https://proceedings.mlr.press/v119/fedus20a.html). 후자는 uncorrected n-step의 이득도 보고하므로 off-policy라는 말 자체가 thermal 실패 원인 증거는 아니다. 사후 진단에 확증적 p-value를 부여하지 않았다.
'''
    (out/'report.md').write_text(report)
    summary=dict(strongest=strongest,facts=facts,local_diagnosis=local_diagnosis,local_at1000=local.reset_index().to_dict('records'),ledger=ledger,final_cause='not uniquely identified',smallest_followup='same snapshot: replace only factual behavior continuation with current-Q oracle greedy continuation; not executed')
    (out/'eli5_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    names=['01_policy_timeline','02_target_decomposition','03_probe_gap_interventions','04_physical_pulse']
    captions=[
        '언제 쏠렸나: 저장된 평가 지점만 연결합니다. 한 행은 학습 seed 하나이고, 칸 속 ON/OFF는 같은 열 번의 평가 결과입니다. 빈 시간의 발생 시각은 모릅니다.',
        '왜 서로 다른 점수를 가르쳤나: 같은 시작점에서 모델의 물리 오차, 모델 상태로 고른 행동 차이, 실제 탐색 경로와 현재 greedy 경로 차이를 분리합니다. 크기가 곧 정책 실패의 원인 비율은 아닙니다.',
        '한 번의 계산이 선택을 바꿨나: gap은 ON 점수에서 OFF 점수를 뺀 값입니다. 아래 점은 같은1000분 원본을 복제해 한 번만 계산한 결과입니다. 원본 Adam의 이력도 그대로 복제했습니다.',
        '느린 반응과 보상은 다릅니다: 첫1분 행동만 바꾸고 이후는 똑같이 OFF로 둡니다. 온도가 움직여도 허용 구간 안에서는 보상이 같을 수 있습니다. 이것만으로 credit propagation 병목을 입증하지 않습니다.']
    fragments=[]
    for name,caption in zip(names,captions):
        encoded=base64.b64encode((out/'figures'/(name+'.png')).read_bytes()).decode()
        fragments.append(f'<figure><img alt="{html.escape(caption)}" src="data:image/png;base64,{encoded}"><figcaption>{html.escape(caption)}</figcaption></figure>')
    html_table=local.reset_index()[['response','A_combined','D_real1_minus_A','E_planning1_minus_A','F_oracle_same_actions_minus_A','A_fresh_Adam_minus_A']].rename(columns={
        'response':'응답','A_combined':'실제 A의 Δgap','D_real1_minus_A':'real1 교체 − A','E_planning1_minus_A':'planning1 교체 − A',
        'F_oracle_same_actions_minus_A':'oracle 교체 − A','A_fresh_Adam_minus_A':'fresh Adam − A'})
    html_table.columns.name=None
    local_html=html_table.to_html(index=False,float_format=lambda x:f'{x:.5g}')
    doc='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Thermal 초기 정책 쏠림 감사</title><style>body{max-width:1100px;margin:32px auto;padding:0 22px;font:16px/1.7 system-ui,sans-serif;color:#223246;background:#fff}h1{font-size:28px}h2{margin-top:40px}img{width:100%;height:auto}figure{margin:32px 0}figcaption{color:#40516a}table{border-collapse:collapse;font-size:13px;overflow-wrap:anywhere}td,th{padding:6px;border-bottom:1px solid #ccd4dd}.tablewrap{overflow:auto}strong{color:#713d19}a{color:#135f9d}</style>'''
    doc+='<h1>온도 제어: 왜 초기 선택이 한쪽으로 쏠렸나</h1><p><strong>관측:</strong> short R10P10은 지정1000~10000분의 다섯 평가 지점에서 매번30/30회 전부 ON을 선택했습니다.</p><p><strong>국소 개입:</strong> 실제144개 update와 Adam을 그대로 재현했습니다. 현재 WM의 물리 예측만 정확한 전이로 바꿔도1000분의 ON 점수 쏠림 변화는 작았습니다. Adam 이력과 horizon을 바꾼 효과는 seed에 따라 달랐습니다.</p><p><strong>아직 모름:</strong> 검사한 경로의 구현 오류는 발견하지 못했으며, 전체 정책 쏠림의 단일 원인은 확정하지 못했습니다. 아래는 저장 관측과 한 번의 계산을 바꾼 결과입니다.</p>'
    doc+=''.join(fragments)
    doc+='<details><summary>국소 개입의 수치 근거와 한계</summary><p>'+html.escape(' '.join(facts))+'</p><p>'+html.escape(local_diagnosis)+'</p><p>표는1000분의3seed 평균입니다. Seed별 방향은 세부 보고서를 보세요.</p><div class="tablewrap">'+local_html+'</div></details>'
    doc+='<h2>판단의 범위</h2><p>학습 seed3개가 반복 단위입니다. Oracle는 같은 Q를 bootstrap하는 진단이며 최적 Q*가 아닙니다. 새 학습은0이고 추가 후속 개입은 실행하지 않았습니다.</p><p><a href="report.md">상세 보고서</a> · <a href="hypothesis_evidence.csv">가설 근거표</a> · <a href="query_compute_ledger.json">비용과 비간섭 기록</a></p></html>'
    (out/'thermal_cause_audit_eli5.html').write_text(doc)
    (out/'report_generation.json').write_text(json.dumps(dict(status='pass',seconds=time.perf_counter()-tick,model_loads=0,inference=0,oracle_queries=0,figures=4,external_resources=0,generated_KST=datetime.now(ZoneInfo('Asia/Seoul')).isoformat()),indent=2))
    print(str(out/'report.md'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True,type=Path);summarize(p.parse_args().run)
