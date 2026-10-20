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
LABELS={'A':'A: real1 + plan1','B':'B: uncorrected10 + plan1','C':'C: Tree Backup10 + plan1','D':'D: sigma-CV10 + plan1'}
COLORS={'A':'#3178a6','B':'#c76b35','C':'#258577','D':'#9c4ca0'}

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
        seed.append(dict(seed=s,response=r,arm=a,final_step=int(last.step),**{'final_'+key:float(last[key]) for key in cols},AUC_reward_per_minute=float(np.trapezoid(g.reward_per_minute,g.step)/60000) if span else np.nan,AUC_begin=int(g.step.iloc[0]),AUC_end=int(g.step.iloc[-1]),AUC_denominator=60000,band90_first_step=int(g.step.iloc[pairs[0]]) if len(pairs) else np.nan,band90_confirmation_step=int(g.step.iloc[pairs[0]+1]) if len(pairs) else np.nan,band90_censored=not len(pairs)))
    seeds=pd.DataFrame(seed);seeds['band90_observed_or_censored_step']=seeds.band90_first_step.fillna(60000);seeds.to_csv(out/'seed_metrics.csv',index=False)
    paired=[]
    measure=['final_reward_per_minute','final_band_fraction','final_Ti_MAE','final_ON_fraction','AUC_reward_per_minute']
    complete=seeds[seeds.final_step.eq(60000)]
    for (s,r),g in complete.groupby(['seed','response']):
        g=g.set_index('arm')
        for baseline in ['C','A','B']:
            if 'D' not in g.index or baseline not in g.index:continue
            for key in measure:paired.append(dict(seed=s,response=r,contrast='D-'+baseline,metric=key,difference=float(g.loc['D',key]-g.loc[baseline,key])))
    differences=pd.DataFrame(paired);differences.to_csv(out/'paired_differences.csv',index=False)
    summary=differences.groupby(['response','contrast','metric']).difference.agg(['mean','std','count',lambda v:int((v>0).sum())]).reset_index().rename(columns={'std':'sample_SD','count':'learner_seeds','<lambda_0>':'positive_seeds'})
    summary.to_csv(out/'paired_summary.csv',index=False)
    interaction=differences.pivot(index=['seed','contrast','metric'],columns='response',values='difference').reindex(columns=['long','short']).dropna().reset_index()
    interaction['long_minus_short']=interaction['long']-interaction['short']
    interaction.to_csv(out/'response_interactions.csv',index=False)
    interaction_summary=interaction.groupby(['contrast','metric']).long_minus_short.agg(['mean','std','count']).reset_index().rename(columns={'std':'sample_SD','count':'learner_seeds'})
    interaction_summary.to_csv(out/'response_interaction_summary.csv',index=False)
    diag=pd.concat(diagnostics,ignore_index=True) if diagnostics else pd.DataFrame()
    if not diag.empty and (out/'collection_drift_diagnostics.csv').exists():diag=diag.merge(pd.read_csv(out/'collection_drift_diagnostics.csv'),on=['seed','response','step','origin_id','depth'],validate='one_to_one')
    diag.to_csv(out/'weighted_depth_diagnostics.csv',index=False)
    if not diag.empty:
        group=['seed','response','step','action','depth']
        def summarize(g):
            data={'rows':len(g)}
            for key in ['weight','TB_weight','c','rho','pi','mu','delta','contribution','TB_contribution','target_difference']:
                x=g[key].dropna();data.update({key+'_'+label:func(x) if len(x) else np.nan for label,func in [('mean',lambda v:v.mean()),('median',lambda v:v.median()),('q90',lambda v:v.quantile(.9)),('q99',lambda v:v.quantile(.99)),('max',lambda v:v.max()),('min',lambda v:v.min()),('zero_fraction',lambda v:v.eq(0).mean())]})
            data['finite_weights']=bool(np.isfinite(g.weight).all());return pd.Series(data)
        diag.groupby(group).apply(summarize,include_groups=False).reset_index().to_csv(out/'weighted_depth_summary.csv',index=False)
        origins=diag[diag.depth.eq(0)].copy()
        origins['cut']=origins.ell.lt(origins.m);origins['boundary_short']=origins.m.lt(10)
        origins.to_csv(out/'origin_diagnostics.csv',index=False)
        origins.groupby(['seed','response','step','action']).agg(rows=('ell','size'),mean_ell=('ell','mean'),mean_m=('m','mean'),cut_fraction=('cut','mean'),boundary_short=('boundary_short','mean'),mean_age=('age','mean'),mean_target_difference=('target_difference','mean'),median_target_difference=('target_difference','median'),max_target_difference=('target_difference','max'),real_gradient_norm=('real_gradient_norm','mean'),planning_gradient_norm=('planning_gradient_norm','mean'),cosine=('gradient_cosine','mean'),clip_fraction=('clip_active','mean')).reset_index().to_csv(out/'origin_summary.csv',index=False)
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
            for arm in ['A','B','C','D']:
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
        for i,contrast in enumerate(['D-C','D-A','D-B']):
            g=d[d.contrast==contrast].sort_values('seed');ax.scatter(i+np.linspace(-.12,.12,len(g)),g.difference,s=55,color=[COLORS['A'],COLORS['B'],COLORS['C']][:len(g)])
            if len(g):ax.errorbar(i,g.difference.mean(),yerr=g.difference.std(ddof=1),fmt='k_',capsize=5,ms=20)
            for x,r in zip(i+np.linspace(-.12,.12,len(g)),g.itertuples()):ax.annotate(str(r.seed)[-2:],(x,r.difference),xytext=(4,3),textcoords='offset points',fontsize=8)
        ax.axhline(0,color='#777777',ls='--',lw=1);ax.set_xticks([0,1,2],['D - C (primary)','D - A','D - B']);ax.set(title=response,ylabel='Final reward/minute difference (higher is better)');ax.grid(axis='y',alpha=.15)
    fig.suptitle('Paired learner seeds at exactly 60,000 interactions; black bars mean +/- sample SD')
    figure(fig,out,'02_final_paired')
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for col,response in enumerate(['short','long']):
        d=diag[diag.response.eq(response)];origins=d[d.depth.eq(0)];ax=axes[0,col]
        for label,dd in [('D sigma-CV',origins),('TB same frozen Q',origins)]:
            g=dd.groupby('step').ell.mean();ax.plot(g.index,g.values,marker='o' if label.startswith('D') else 'x',ls='-' if label.startswith('D') else '--',label=label)
        ax.set(title=response+': identical zero-cut positions',xlabel='Update interaction',ylabel='Mean surviving length',ylim=(.5,10.5));ax.legend(fontsize=8);ax.grid(alpha=.15)
        ax=axes[1,col]
        for step,color in [(512,'#5283a1'),(30000,'#c76b35'),(60000,'#9c4ca0')]:
            g=d[d.step.eq(step)].groupby('depth').weight
            med=g.median();q99=g.quantile(.99);mx=g.max()
            ax.plot(med.index,med.values,marker='o',color=color,label=f'{step}: median')
            ax.plot(q99.index,q99.values,ls='--',color=color,label=f'{step}: p99')
            ax.plot(mx.index,mx.values,ls=':',color=color,alpha=.7,label=f'{step}: max')
        tb=d[d.step.eq(60000)].groupby('depth').TB_weight.mean();ax.plot(tb.index,tb.values,color='#258577',lw=2,label='TB final mean')
        ax.set_yscale('symlog',linthresh=1e-3);ax.set(xlabel='TD residual depth k',ylabel='Raw propagation weight w_k',title=response+': zero / decay / amplification');ax.grid(alpha=.15);ax.legend(fontsize=7,ncol=2)
    fig.suptitle('Actual saved batch64/update/learner; no normalized weights or independent-sample claim')
    figure(fig,out,'03_weighted_depth')
    tr=pd.read_csv(out/'final_trajectories.csv.gz');seed=int(tr.seed.min());reset=int(tr.eval_seed.min())
    fig,axes=plt.subplots(2,2,figsize=(13,7),sharex=True,layout='constrained')
    for col,response in enumerate(['short','long']):
        for i,arm in enumerate(['A','B','C','D']):
            g=tr[(tr.response==response)&(tr.arm==arm)&tr.seed.eq(seed)&tr.eval_seed.eq(reset)].sort_values('minute')
            axes[0,col].plot(g.minute+1,g.next_Ti,label=LABELS[arm],color=COLORS[arm]);axes[1,col].step(g.minute,g.action+i*1.3,where='post',color=COLORS[arm],label=arm)
        axes[0,col].axhspan(21.5,22.5,color='#8ba88e',alpha=.2);axes[0,col].set(title=response,ylabel='Indoor temperature (C)');axes[0,col].legend(fontsize=8)
        axes[1,col].set(xlabel='Evaluation minute',ylabel='Action, offset by arm');axes[1,col].set_yticks([0,1,1.3,2.3,2.6,3.6,3.9,4.9],['A OFF','A ON','B OFF','B ON','C OFF','C ON','D OFF','D ON']);axes[1,col].grid(alpha=.15)
    fig.suptitle(f'Fixed example: learner {seed}, reset {reset}; frozen final policies (no representative selection)')
    figure(fig,out,'04_final_trajectories')

def costs(out):
    statuses=read(out/'run_status.json');profile=read(out/'profile_timing.json');completion=read(out/'worker_completion.json');valid=read(out/'validation.json');rows=[]
    for s in [profile['profile']]+[s for s in statuses if s['origin']=='new']:
        if s['status'] not in ['complete','partial']:continue
        nq=s['counts']['Q_Adam'];nw=s['counts']['WM_gradients'];ntrace=sum(t<=s['step'] for t in s['diagnostic_rule']);nprobe=1+sum(t<=s['step'] for t in [512,30000,60000]);ev=s['environment_queries'].get('new_evaluation',0);assess=ev//2400
        f=Path(s['folder']);source_rows=int(np.load(f.parent/'source_split.npz')['validation'].sum());probe_rows=len(np.load(f.parent/'target_probe.npz')['action'])
        row=dict(seed=s['seed'],response=s['response'],phase='profile' if s is profile['profile'] else 'fit',interactions=s['step'],full_invocation_seconds=s['full_invocation_seconds'],evaluation_seconds=s['cost_seconds'].get('evaluation',0.),assessment_seconds=s['cost_seconds'].get('assessment_including_evaluation',0.),evaluation_queries=ev,Q_Adam=nq,WM_Adam=nw,Q_training_backwards=2*nq,WM_training_backwards=nw,model_planning_transitions=nq*64,planning_environment_queries=0,imagined_chain_links=0,Q_behavior_rows=s['step'],Q_real_prediction_rows=nq*64,Q_real_online_pi_rows=nq*640,Q_real_target_rows=nq*640,Q_planning_prediction_rows=nq*64,Q_planning_online_bootstrap_rows=nq*64,Q_planning_target_bootstrap_rows=nq*64,Q_diagnostic_target_origin_rows=ntrace*64,Q_diagnostic_plan_gap_rows=ntrace*64,Q_sigma0_additional_forward_rows=0,Q_ratio_additional_forward_rows=0,Q_additional_next_rows_vs_B=nq*1152,Q_fixed_probe_online_rows=nprobe*896,Q_fixed_probe_target_rows=nprobe*704,Q_evaluation_rows=ev,WM_prequential_rows=s['step'],WM_factual_training_rows=nw*128,WM_fixed_probe_rows=nprobe*64,WM_assessment_rows=assess*(source_rows+probe_rows),fixed_probe_calls=nprobe)
        row['Q_total_forward_rows']=sum(v for k,v in row.items() if k.startswith('Q_') and k.endswith('_rows') and k!='Q_additional_next_rows_vs_B')
        row['WM_total_prediction_rows']=row['model_planning_transitions']+row['WM_prequential_rows']+row['WM_fixed_probe_rows']+row['WM_assessment_rows']
        rows.append(row)
    pd.DataFrame(rows).to_csv(out/'fit_costs.csv',index=False)
    tests=read(out/'pytest_result.json');related=read(out/'related_tests.json');prepare=read(out/'prepare_cost.json');fixtures=read(out/'fixture_costs.json')
    ledger=dict(profile_plus_fit_worker_seconds=completion['profile_plus_fit_worker_seconds'],worker_cap_seconds=7200,worker_outer_receipts=read(out/'worker_receipts.json'),prepare_seconds=prepare['seconds'],profile_validator_seconds=profile['validator_seconds'],full_regression_seconds=tests['seconds'],related_tests=related,earlier_fixtures=fixtures,validation_seconds=valid['seconds'],validation_evaluation_seconds_subset=valid['evaluation_seconds'],validation_queries=valid['queries'],validation_forward_counts=valid['forward_counts'],new_source_queries=0,new_WM_pretrain_updates=0,fit_target_interactions=sum(s['step'] for s in statuses if s['origin']=='new'),profile_interactions=profile['profile']['step'],fit_evaluation_queries=sum(r['evaluation_queries'] for r in rows if r['phase']=='fit'),planning_environment_queries=0,imagined_chain_links=0,new_fit_Q_Adam=sum(r['Q_Adam'] for r in rows if r['phase']=='fit'),new_fit_WM_Adam=sum(r['WM_Adam'] for r in rows if r['phase']=='fit'),model_planning_transitions=sum(r['model_planning_transitions'] for r in rows if r['phase']=='fit'),historical_source_information='source_information_budget.json; reused only, charged historical, not zero information',full_tests_thermal_queries=tests.get('thermal_fixture_queries',{}),known_regression=read(out/'full_test_failure_relevance.json'),optimizer_count_scope='Profile and six main fits exact; fixture optimizer/forward totals were not separately instrumented and are not claimed zero',notes=['Evaluation wall is already a subset of worker/validator; do not add twice.','Profile+fit outer worker includes full serialization; profile validator charged separately.','Analytic Q/WM rows count actually executed schedule, including padded next-state rows; pi/rho/c computed from required online/target forwards. Sigma0 diagnostic reuses arrays with0 additional forwards.','Real+planning two backwards share pre-update parameters and one Adam.','Initial source inspection/implementation/literature retrieval wall was not instrumented; it is unknown, not zero. Resource wall sum can overlap calendar elapsed.'])
    ledger['additional_cache_SHA_validation']=read(out/'additional_cache_SHA_validation.json')
    ledger['metrics_fixture_validation']=read(out/'metrics_fixture_validation.json')
    ledger['all_profile_and_fit_Q_forward_rows']=sum(r['Q_total_forward_rows'] for r in rows)
    ledger['all_profile_and_fit_WM_prediction_rows']=sum(r['WM_total_prediction_rows'] for r in rows)
    ledger['early_actual_target_validation']=read(out/'early_actual_target_validation.json')
    ledger['measured_resource_wall_before_report']=read(out/'additional_cache_SHA_validation.json')['seconds']+read(out/'metrics_fixture_validation.json')['seconds']+read(out/'early_actual_target_validation.json')['seconds']+completion['profile_plus_fit_worker_seconds']+prepare['seconds']+profile['validator_seconds']+tests['seconds']+related['seconds']+valid['seconds']+sum(f['seconds'] for f in fixtures)
    ledger['total_new_thermal_queries']=ledger['fit_target_interactions']+ledger['profile_interactions']+ledger['fit_evaluation_queries']+sum(valid['queries'].values())+sum(tests.get('thermal_fixture_queries',{}).values())+sum(related['queries'].values())+sum(sum(f.get('queries',{}).values()) for f in fixtures)
    (out/'cost_ledger.json').write_text(json.dumps(ledger,ensure_ascii=False,indent=2));return ledger


def report(out):
    out=Path(out);tick=time.perf_counter();cp,seeds,diff,summary,diag=metrics(out);plots(out,cp,diff,diag);ledger=costs(out);valid=read(out/'validation.json')
    final=cp[cp.step.eq(60000)].groupby(['response','arm']).agg(reward=('reward_per_minute','mean'),reward_sample_SD=('reward_per_minute','std'),band=('band_fraction','mean'),band_sample_SD=('band_fraction','std'),Ti_MAE=('Ti_MAE','mean'),Ti_MAE_sample_SD=('Ti_MAE','std'),ON=('ON_fraction','mean'),ON_sample_SD=('ON_fraction','std'),all_ON=('all_ON_fraction','mean'),all_ON_sample_SD=('all_ON_fraction','std'),all_OFF=('all_OFF_fraction','mean'),all_OFF_sample_SD=('all_OFF_fraction','std')).reset_index()
    final.to_csv(out/'final_summary.csv',index=False)
    lines=[]
    for response in ['short','long']:
        for metric,label in [('final_reward_per_minute','최종 reward/분'),('AUC_reward_per_minute','AUC')]:
            for contrast in ['D-C','D-A','D-B']:
                g=summary[summary.response.eq(response)&summary.metric.eq(metric)&summary.contrast.eq(contrast)]
                if g.empty:lines.append(f'{response} {contrast} {label}: blocked/partial');continue
                row=g.iloc[0];lines.append(f'{response} {contrast} {label}: {row["mean"]:+.9g} ± {row.sample_SD:.9g} (sample SD); 양수 {int(row.positive_seeds)}/{int(row.learner_seeds)} seed')
    origins=diag[diag.depth.eq(0)];orig_summary=origins.groupby('response').agg(origins=('ell','size'),mean_ell=('ell','mean'),target_difference=('target_difference','mean'),real_gradient_norm=('real_gradient_norm','mean'),planning_gradient_norm=('planning_gradient_norm','mean'),cosine=('gradient_cosine','mean'),clip_fraction=('clip_active','mean')).reset_index()
    weight_summary=diag.groupby(['response','step','depth']).agg(mean_weight=('weight','mean'),median_weight=('weight','median'),p99_weight=('weight',lambda x:x.quantile(.99)),max_weight=('weight','max'),zero_fraction=('weight',lambda x:x.eq(0).mean()),TB_mean_weight=('TB_weight','mean'),mean_signed_contribution=('contribution','mean'),min_signed_contribution=('contribution','min'),max_signed_contribution=('contribution','max')).reset_index()
    weight_summary.to_csv(out/'weighted_depth_time_summary.csv',index=False)
    examples=read(out/'actual_target_examples.json');example=next((x for x in examples if 1<x['ell']<x['m']),next(x for x in examples if x['ell']<x['m']));ex=pd.DataFrame(example['steps'])
    wm=pd.read_csv(out/'WM_probe_metrics.csv');wm=wm[wm.probe.eq('target_probe')&wm.action.eq(-1)&wm.stage.isin([0,60000])].groupby(['response','arm','stage','target']).MAE.agg(['mean','std']).reset_index()
    fixed=pd.read_csv(out/'fixed_probe_diagnostics.csv');tests=read(out/'pytest_result.json');relevance=read(out/'full_test_failure_relevance.json')
    consistent=diff[diff.metric.eq('final_reward_per_minute')&diff.contrast.eq('D-A')].difference.gt(0).all()
    text='\n'.join(['# Thermal Q(σ=0.5)-CV 결과','',*['- '+line for line in lines],'',
    '최종 성능과 AUC는 별도 판정이다. '+('기존 A 대비 모든 seed/response의 최종 차이가 양수다.' if consistent else '기존 A 대비 최종 성능의 일관된 추가 이득은 확인되지 않았다.'),'',
    '## 무엇을 바꿨나','',
    'σ=.5는 deterministic target에서 비-greedy 이후 경로를 살리지 않는다. 같은 frozen Q와 factual origin에서 D와 TB의 최초 zero 위치는 정확히 같다. 살아 있는 경로에서 c=.5/수집μ+.5로 가중치가 달라진다. π=0이면 ρ=c=0이다. 낮은 과거 μ에서는 c>1로 증폭할 수 있으며 ratio를 clip하거나 정규화하지 않았다. origin은 w0=1이고 별도 importance ratio를 곱하지 않는다. raw μ/π/ρ/c, w, 부호 있는 TD contribution은 weighted_depth_diagnostics.csv에 있다. 깊이0의 π/ρ/c는 적용하지 않으므로 NaN이다.','',
    table(orig_summary),'',table(weight_summary[weight_summary.step.isin([512,30000,60000])&weight_summary.depth.isin([0,1,3,5,9])]),'',
    '이 표는 사전 지정 실제 batch64/update/learner의 기술 통계다. seed/시간/행동/깊이를 분리한 mean·median·p90·p99·max·zero fraction은 weighted_depth_summary.csv에 있다. 이곳의 seed를 합친 표는 독립 반복 수를 늘리지 않는다. zero fraction과 크기를 함께 보고, 음수/양수 실제 기여를 보존했다.','',
    '## 최종 제어 성능','',table(final),'',
    '## learner seed별 결과와 paired 차이','',table(seeds[['seed','response','arm','final_reward_per_minute','AUC_reward_per_minute','band90_first_step','band90_confirmation_step','band90_censored','band90_observed_or_censored_step']]),'',table(diff[diff.metric.isin(['final_reward_per_minute','AUC_reward_per_minute'])]),'',table(summary),'',
    '각 checkpoint에서 공통 reset10개의 평균을 만든 뒤 learner3개를 짝지었다. 30개 episode를 독립 learner로 세지 않았다. AUC는 고정 checkpoint0..60000 사다리꼴 적분/60000이며 extrapolation하지 않는다. band90은 평균 band≥.9인 두 연속 checkpoint 중 첫 시점, 둘째 시점 확인, 미도달은60000 right-censored다. 중간 best로 최종 checkpoint를 대체하지 않았다.','',
    '## ELI5: 실제 한 창의 계산','',
    f"learner{example['seed']} / {example['response']} / update{example['update']} / origin{example['origin']}: m={example['m']}, 살아 있는 길이ℓ={example['ell']}. 같은 frozen Q의 σ=.5 target={example['sigma_target']:.9g}, TB={example['TB']:.9g}. G=Q_target(origin)+Σ(weight×TD residual); Q_target(origin)={example['Q_target_origin']:.9g}.",'',table(ex),'',
    '미래에서 가져오는 정보에 곱하는 손잡이가 c다. 목표 greedy와 다른 행동을 만나면 손잡이가0이 되어 그 이후의 기여는0이다. σ=.5도 이 지점을 건너뛰지 않는다. 그 행동 자체의 transition은 자신의 origin으로 학습하고 factual WM 데이터에도 남는다. random branch에서 greedy 행동을 뽑아도 μ는 epsilon/2가 아니라 실제 marginal이다.','',
    '## factual WM와 Q/gradient 진단','',table(wm),'',table(fixed),'',
    'WM 표는 동일한 저장 probe의 초기/최종 Ti/Tb MAE이며 std는 learner sample SD다. factual WM update와 실제 weight 변화는 actual_run_validation.csv에 있다. 초기 probe는 Adam에 적용하지 않았고 선택 기준으로 쓰지 않았다. 현재 Q/target disagreement·TD error·clip·gradient norm/cosine은 원본 진단과 origin_summary.csv, Q gap은 saved_batch_Q_diagnostics.csv에 있다. cosine 부호만으로 개선을 주장하지 않는다. 수집 정책이 달라지므로 D와 C의 최종 replay/WM이 같다는 주장은 하지 않는다.','',
    '## 실행·검증·비용','',
    '고정 설정: cold Q4→64Tanh→64Tanh→2, Adam lr.001, gamma.99, SmoothL1 평균 batch64, replay20000, Q update는512부터4-step마다, target sync500, 합산 gradient norm clip10. WM은 source checkpoint/transform을 그대로 가져와 factual batch128로128부터4-step마다 온라인 적응한다. 독립 model1 planning K=beta=1이며 실제 환경 조회나 model chain은0이다. 물리·보상·reset·240분 TimeLimit은 기존과 같으며 n=10은 고정 대조값이고 최적 n 주장이 아니다. 실제 framework 파일 경로는 implementation_paths.json에 있다.','',
    f"24조건 중 기존18 cached + 신규 D6 fit. D 실제 sampled target {valid['independent_actual_batch_targets']}행을 독립 float64 scalar/수동 Adam으로 확인했다. frozen checkpoint 평가{valid['frozen_checkpoint_evaluations']}회를 공통 cohort로 재현했다. 보호 파일{valid['protected_files']}개 SHA 변화0. sigma0_actual_C.json은 기존 C 실제 target3840개와 σ0의 일치를 확인한다. σ0는 μ와 무관하므로 이 캐시 검사만 positive dummy μ를 쓰며 과거 μ를 재구성했다고 주장하지 않는다. 실제 신규 D의 μ는 수집 당시 저장한 값이고 행동 RNG와 marginal도 독립 확인했다.",'',
    f"학습 전 전용 검사18개·관련 회귀84개 통과, 확률적 전이까지 정확 열거한 추가 검사를 포함한 전용19개도 통과. 전체 회귀 exit={tests['exitcode']}, 기존 무관 실패{len(relevance['current_failures'])}개 동일, 신규 실패{len(relevance['new_failures_vs_prior'])}개. 자세한 목록은 full_test_failure_relevance.json. 초기 테스트 보조 import 오류1회는 학습 전에 수정했고, 재실행 전용18/관련84를 통과했다. 학습 조건은 변경하지 않았다.",'',
    f"profile+6fit worker outer wall={ledger['profile_plus_fit_worker_seconds']:.3f}s /7200s. 신규 target interaction={ledger['fit_target_interactions']:,}, timing profile={ledger['profile_interactions']:,}, fit evaluation query={ledger['fit_evaluation_queries']:,}. Q Adam={ledger['new_fit_Q_Adam']:,}, WM Adam={ledger['new_fit_WM_Adam']:,}, model planning transition={ledger['model_planning_transitions']:,}. Planning 실제 환경 query/model chain link는0. 신규 source query/WM 사전학습 update는0.",'',
    f"독립 검증={valid['seconds']:.3f}s (평가 subset{valid['evaluation_seconds']:.3f}s), 준비 스크립트={ledger['prepare_seconds']:.3f}s. profile/tests/평가/validation/그림·notebook 비용은 cost_ledger.json/fit_costs.csv에 분리했다. 평가 시간은 worker/validator의 subset이므로 중복 합산하지 않는다. 초기 조사·구현·문헌 다운로드 시간은 계측하지 않아 unknown으로 남겼다. 기존 source 정보 예산은 source_information_budget.csv에 별도 표시한다.",'',table(pd.read_csv(out/'source_information_budget.csv')),'',
    '## 수식·판본과 한계','',
    'Sutton/Barto 공식 RLbook2020.pdf 2nd ed. copyright2018/2020, 실제 PDF metadata2022-04-26, printed155 식7.17 및156 algorithm을 시각 확인했다. 정오표와 SHA는 literature_provenance.json, 학습 전 원본 수식/구조적 사실은 protocol_before_fit.md에 동결했다. 내부 per-decision CV를 사용하며 expected DDQN endpoint로 끝내는 명시적 variant다. De Asis AAAI2018 arXiv1703.01327v2의 식13은 sampled/expected TD mixture, 식14는 return, 식15는 외부 correction product이며 Algorithm1에 합쳐진다. 이번 구현에 그 외부 product를 더하지 않는다. σ1도 uncorrected B가 아니다.','',
    '[공식 책](http://incompleteideas.net/book/the-book-2nd.html), [공식 PDF](http://incompleteideas.net/book/RLbook2020.pdf), [공식 정오표](http://incompleteideas.net/book/errata.html), [De Asis et al2018](https://arxiv.org/pdf/1703.01327), [Munos et al2016](https://arxiv.org/html/1606.02647).','',
    '기존 seed와 평가 reset을 재사용한 post-hoc exploratory 비교이며 독립 holdout/확증 검증이 아니다. learner3개 평균±sample SD와 seed별 방향을 제시하고 p-value/CI는 없다. D>C면 이 variant의 개선이며 단일 원인 확정이 아니다. D>A까지 일관되게 나아야 기존1-step 대비 추가 이득의 근거다. AUC만/최종만 개선된 경우를 구분한다. short/long은 pure deadtime이 아닌 RC 열응답도 바꾼다. 긴 지연을 해결했거나 neural Dyna 수렴을 입증했다는 주장은 하지 않는다. 추가 σ/n/softπ/seed/다른 환경 실험은 실행하지 않았다.','',
    '## 재현','',f'`python -m experiments.validate_thermal_q_sigma --run "{out}"`는 저장 batch 검증과 frozen 모델 평가를 실행한다. `python -m experiments.thermal_q_sigma_report --run RUN` 및 `python notebooks/benchmarks/execute_thermal_q_sigma.py --run RUN`는 저장 결과만 읽어 그림/보고서를 재생성하며 학습·환경 step·모델 추론은0이다.',''])
    (out/'report.md').write_text(text)
    import mistune
    render=mistune.create_markdown(plugins=['table']);body='<h1>Thermal Q(σ=.5)-CV</h1><p>'+html.escape(' / '.join(lines))+'</p>'
    for name in ['01_learning_curves','02_final_paired','03_weighted_depth','04_final_trajectories']:
        body+='<figure><img alt="'+name+'" src="data:image/png;base64,'+base64.b64encode((out/'figures'/(name+'.png')).read_bytes()).decode()+'"></figure>'
    body+=render(text)
    (out/'thermal_q_sigma.html').write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><title>Thermal Q sigma</title><style>body{max-width:1200px;margin:2rem auto;padding:0 1rem;font:16px/1.6 system-ui;color:#17313b}img{width:100%}table{display:block;max-width:100%;overflow-x:auto;border-collapse:collapse;font-size:12px}td,th{border:1px solid #ddd;padding:6px}pre{white-space:pre-wrap}figure{margin:2rem 0}</style>'+body+'</html>')
    (out/'report_generation.json').write_text(json.dumps(dict(seconds=time.perf_counter()-tick,environment_queries=0,model_forwards=0),indent=2));print('\n'.join(lines),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();report(a.run)
if __name__=='__main__':main()
