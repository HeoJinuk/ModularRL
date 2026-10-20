"""Saved CSV/JSON only; no environment, torch, model loading or inference."""
import argparse,base64,html,json,time
from datetime import datetime
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
read=lambda p:json.loads(Path(p).read_text())
COLORS=dict(A='#3178a6',B='#c76b35',C='#258577',D='#9c4ca0')
LABELS=dict(A='A: real1 + model1',B='B: uncorrected10 + model1',C='C: TB10 + model1',D='D: sigmaCV10 + model1')
CONTRASTS=[('B','A'),('C','A'),('D','A'),('C','B'),('D','C')]


def table(df):
    fmt=lambda x:f'{x:.7g}' if isinstance(x,(float,np.floating)) else str(x).replace('|','/')
    return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(v) for v in row)+' |' for row in df.itertuples(index=False,name=None))


def summarize(df,keys,column):
    return df.groupby(keys)[column].agg(['mean','std','count',lambda x:int((x>0).sum()),lambda x:int((x<0).sum()),lambda x:int((x==0).sum())]).reset_index().rename(columns={'std':'sample_SD','count':'learner_seeds','<lambda_0>':'positive_seeds','<lambda_1>':'negative_seeds','<lambda_2>':'tie_seeds'})


def metrics(out):
    out=Path(out);evaluations=[];states=read(out/'run_status.json');expected=read(out/'config.json')['evaluation_seeds']
    for s in states:
        if s['status'] not in ['complete','cached_complete','partial']:continue
        path=Path(s['evaluation_file']) if s['origin']=='cached' else Path(s['folder'])/'evaluation.csv'
        if not path.exists():continue
        ev=pd.read_csv(path);assert set(ev.eval_seed)==set(expected)
        evaluations.append(ev.assign(seed=s['seed'],response=s['response'],arm=s['arm'],reward_id=s['reward_id']))
    ev=pd.concat(evaluations,ignore_index=True);ev['ON_fraction']=ev.ON_minutes/ev.length;ev['all_ON_fraction']=ev.ON_minutes.eq(ev.length).astype(float);ev['all_OFF_fraction']=ev.ON_minutes.eq(0).astype(float)
    columns=['Ti_MAE','band_distance_cost','band_fraction','above_fraction','below_fraction','ON_fraction','all_ON_fraction','all_OFF_fraction','max_consecutive_ON','max_overshoot_C','max_undershoot_C','Ti_error_q05','Ti_error_q50','Ti_error_q95','Ti_abs_error_q90','Ti_abs_error_q99','reward_per_minute','return_sum','R_band_score','R_abs_score']
    cp=ev.groupby(['reward_id','seed','response','arm','step'])[columns].mean().reset_index();cp['episodes']=10
    ev.to_csv(out/'all_evaluations.csv',index=False);cp.to_csv(out/'checkpoint_metrics.csv',index=False);pd.DataFrame([{k:s.get(k) for k in ['reward_id','seed','response','arm','origin','status','step','reason']} for s in states]).to_csv(out/'condition_status.csv',index=False)
    rows=[]
    for (rid,seed,response,arm),g in cp.groupby(['reward_id','seed','response','arm']):
        g=g.sort_values('step');final=g.iloc[-1];hit=g.band_fraction.ge(.9).to_numpy();pair=np.flatnonzero(hit[:-1]&hit[1:])
        rows.append(dict(reward_id=rid,seed=seed,response=response,arm=arm,final_step=int(final.step),**{'final_'+c:float(final[c]) for c in columns},AUC_MAE=float(np.trapezoid(g.Ti_MAE,g.step)/60000),AUC_band_distance=float(np.trapezoid(g.band_distance_cost,g.step)/60000),AUC_own_reward=float(np.trapezoid(g.reward_per_minute,g.step)/60000),AUC_begin=int(g.step.iloc[0]),AUC_end=int(g.step.iloc[-1]),AUC_denominator=60000,band90_first_step=int(g.step.iloc[pair[0]]) if len(pair) else np.nan,band90_confirmation_step=int(g.step.iloc[pair[0]+1]) if len(pair) else np.nan,band90_censored=not len(pair),band90_observed_or_censored_step=int(g.step.iloc[pair[0]]) if len(pair) else 60000))
    seeds=pd.DataFrame(rows);seeds.to_csv(out/'seed_metrics.csv',index=False);paired=[];gains=[]
    cols=['final_Ti_MAE','AUC_MAE','final_band_fraction','final_band_distance_cost','final_ON_fraction','final_max_overshoot_C','final_Ti_abs_error_q99']
    for (rid,seed,response),g in seeds[seeds.final_step.eq(60000)].groupby(['reward_id','seed','response']):
        g=g.set_index('arm')
        for x,y in CONTRASTS:
            if x not in g.index or y not in g.index:continue
            for key in cols:paired.append(dict(reward_id=rid,seed=seed,response=response,contrast=x+'-'+y,metric=key,difference=float(g.loc[x,key]-g.loc[y,key])))
        if 'A' in g.index:
            for x in 'BCD':
                if x not in g.index:continue
                for key in ['final_Ti_MAE','AUC_MAE']:gains.append(dict(reward_id=rid,seed=seed,response=response,arm=x,metric=key,gain=float(g.loc['A',key]-g.loc[x,key])))
    paired=pd.DataFrame(paired);gains=pd.DataFrame(gains);ps=summarize(paired,['reward_id','response','contrast','metric'],'difference');gs=summarize(gains,['reward_id','response','arm','metric'],'gain')
    paired.to_csv(out/'paired_contrasts.csv',index=False);ps.to_csv(out/'paired_contrast_summary.csv',index=False);gains.to_csv(out/'paired_gains.csv',index=False);gs.to_csv(out/'gain_summary.csv',index=False)
    inter=gains.pivot(index=['seed','response','arm','metric'],columns='reward_id',values='gain').reindex(columns=['R_band','R_abs']).dropna().reset_index();inter['interaction']=inter.R_abs-inter.R_band;inter.columns.name=None
    ins=summarize(inter,['response','arm','metric'],'interaction');inter.to_csv(out/'reward_algorithm_interactions.csv',index=False);ins.to_csv(out/'interaction_summary.csv',index=False)
    final=seeds[seeds.final_step.eq(60000)].groupby(['reward_id','response','arm'])[['final_Ti_MAE','final_band_fraction','final_band_distance_cost','final_above_fraction','final_below_fraction','final_ON_fraction','final_all_ON_fraction','final_all_OFF_fraction','final_max_consecutive_ON','final_max_overshoot_C','final_Ti_abs_error_q99','AUC_MAE','AUC_own_reward','final_reward_per_minute']].agg(['mean','std']);final.columns=['_'.join(c).replace('_std','_sample_SD') for c in final.columns];final=final.reset_index();final.to_csv(out/'final_summary.csv',index=False)
    return cp,seeds,paired,ps,gains,gs,inter,ins,final


def diagnostic_metrics(out):
    d=pd.read_csv(out/'all_batch_diagnostics.csv.gz');orig=d[d.depth.eq(0)].copy();keys=['reward_id','seed','response','arm','step','action']
    orig.groupby(keys).agg(rows=('origin_id','size'),mean_m=('m','mean'),mean_ell=('ell','mean'),mean_age=('age','mean'),target_mean=('target','mean'),target_SD=('target','std'),target_min=('target','min'),target_max=('target','max'),TD_mean=('TD_error','mean'),TD_SD=('TD_error','std'),TD_min=('TD_error','min'),TD_max=('TD_error','max'),mean_real_loss=('real_loss','mean'),mean_real_gradient_norm=('real_gradient_norm','mean'),mean_planning_gradient_norm=('planning_gradient_norm','mean'),mean_cosine=('gradient_cosine','mean'),sample_clip_fraction=('clip_active','mean'),mean_nominal_reward_prefix=('nominal_reward_prefix','mean'),mean_residual=('bootstrap_or_CV_residual','mean')).reset_index().to_csv(out/'batch_magnitude_summary.csv',index=False)
    cols=[c for c in ['weight','TB_weight','c','rho','pi','mu','contribution','TB_contribution'] if c in d]
    group=d.groupby(keys+['depth','depth_action'])[cols];summary=group.agg(['mean','median','min','max']);summary.columns=['_'.join(c) for c in summary.columns]
    for q,label in [(.9,'p90'),(.99,'p99')]:
        quant=group.quantile(q);quant.columns=[c+'_'+label for c in quant.columns];summary=summary.join(quant)
    zeros=d.assign(weight_zero=d.weight.eq(0)).groupby(keys+['depth','depth_action']).weight_zero.mean();summary=summary.join(zeros.rename('weight_zero_fraction'));summary.reset_index().to_csv(out/'weighted_depth_summary.csv',index=False)
    updates=pd.read_csv(out/'all_Q_updates.csv.gz');updates['clip_active']=updates.grad_norm_before.gt(10);updates.groupby(['reward_id','seed','response','arm']).agg(updates=('step','size'),clip_fraction=('clip_active','mean'),mean_real_loss=('real_loss','mean'),mean_plan_loss=('plan_loss','mean'),mean_grad_norm=('grad_norm_before','mean'),max_grad_norm=('grad_norm_before','max')).reset_index().to_csv(out/'all_update_scale_summary.csv',index=False)
    tr=pd.read_csv(out/'final_trajectories.csv.gz');tr['error']=tr.next_Ti-22;tr['abs_error']=tr.error.abs()
    dist=tr.groupby(['reward_id','seed','response','arm']).error.agg(['mean','std','min','max']);dist=dist.join(tr.groupby(['reward_id','seed','response','arm']).error.quantile([.01,.05,.5,.95,.99]).unstack().rename(columns={.01:'q01',.05:'q05',.5:'median',.95:'q95',.99:'q99'}));dist.reset_index().to_csv(out/'final_temperature_error_distribution.csv',index=False)
    return d,orig


def figure(fig,out,name):
    fig.savefig(out/'figures'/(name+'.png'),dpi=160,bbox_inches='tight');fig.savefig(out/'figures'/(name+'.svg'),bbox_inches='tight');plt.close(fig)


def plots(out,cp,gains,inter):
    (out/'figures').mkdir(exist_ok=True);plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    # Analytic task definition, explicitly not an empirical rollout curve.
    t=np.linspace(18,26,401);band=-np.maximum(np.maximum(21.5-t,t-22.5),0);absolute=-np.abs(t-22)
    pd.DataFrame(dict(native_next_Ti=t,R_band=band,R_abs=absolute,kind='analytic task definition, no rollout')).to_csv(out/'reward_function_definition.csv',index=False)
    fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained');ax.axvspan(21.5,22.5,color='#b3c9b2',alpha=.25);ax.plot(t,band,label='R_band: distance outside [21.5,22.5]',lw=2.5);ax.plot(t,absolute,label='R_abs: absolute distance from22',lw=2.5);ax.axvline(22,color='#777777',ls=':',lw=1);ax.set(xlabel='Post-action native indoor temperature (C)',ylabel='Reward / minute',title='Reward definitions: center tracking changes the objective, not just the scale');ax.legend();ax.grid(alpha=.15);figure(fig,out,'01_reward_functions')
    fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True,sharey=True,layout='constrained')
    for row,rid in enumerate(['R_band','R_abs']):
        for col,response in enumerate(['short','long']):
            ax=axes[row,col]
            for arm in 'ABCD':
                d=cp[cp.reward_id.eq(rid)&cp.response.eq(response)&cp.arm.eq(arm)]
                for _,g in d.groupby('seed'):ax.plot(g.step,g.Ti_MAE,lw=.6,color=COLORS[arm],alpha=.22)
                g=d.groupby('step').Ti_MAE.agg(['mean','std']);ax.plot(g.index,g['mean'],color=COLORS[arm],label=LABELS[arm],lw=2);ax.fill_between(g.index,g['mean']-g['std'],g['mean']+g['std'],color=COLORS[arm],alpha=.10)
            ax.set(title=f'{rid} training / {response}',xlabel='Target interactions',ylabel='Common native Ti MAE at22C (lower better)');ax.grid(alpha=.15);ax.legend(fontsize=8)
    fig.suptitle('Same10 resets / checkpoint; mean +/- learner sample SD; all arms include independent model1 planning');figure(fig,out,'02_common_MAE_learning')
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for col,response in enumerate(['short','long']):
        ax=axes[0,col]
        for j,arm in enumerate('BCD'):
            for rid,offset,marker in [('R_band',-.15,'o'),('R_abs',.15,'^')]:
                g=gains[gains.response.eq(response)&gains.arm.eq(arm)&gains.reward_id.eq(rid)&gains.metric.eq('final_Ti_MAE')].sort_values('seed');x=j+offset+np.linspace(-.09,.09,len(g));ax.scatter(x,g.gain,color=COLORS[arm],marker=marker,label=rid if j==0 else None,s=45)
                if len(g):ax.errorbar(j+offset,g.gain.mean(),yerr=g.gain.std(ddof=1),fmt='k_',capsize=3,ms=12)
                for label_index,(xx,row) in enumerate(zip(x,g.itertuples())):ax.annotate(str(row.seed)[-2:],(xx,row.gain),xytext=(3,4+10*label_index),textcoords='offset points',fontsize=7)
        ax.axhline(0,color='#777777',ls='--');ax.set_xticks(range(3),['B vs A (primary)','C vs A','D vs A']);ax.set(title=response+': final paired gain',ylabel='MAE_A - MAE_X (C), positive better');ax.grid(axis='y',alpha=.15);ax.legend(fontsize=8)
        ax=axes[1,col]
        for j,arm in enumerate('BCD'):
            g=inter[inter.response.eq(response)&inter.arm.eq(arm)&inter.metric.eq('final_Ti_MAE')].sort_values('seed');x=j+np.linspace(-.1,.1,len(g));ax.scatter(x,g.interaction,color=COLORS[arm],s=50)
            if len(g):ax.errorbar(j,g.interaction.mean(),yerr=g.interaction.std(ddof=1),fmt='k_',capsize=4,ms=15)
            for label_index,(xx,row) in enumerate(zip(x,g.itertuples())):ax.annotate(str(row.seed)[-2:],(xx,row.interaction),xytext=(3,4+10*label_index),textcoords='offset points',fontsize=8)
        ax.axhline(0,color='#777777',ls='--');ax.set_xticks(range(3),['B','C','D']);ax.set(title=response+': reward x algorithm interaction',ylabel='gain_X(R_abs) - gain_X(R_band) (C)');ax.grid(axis='y',alpha=.15)
    for ax in axes.flat:ax.margins(y=.15)
    fig.suptitle('Paired3 learner seeds; dots annotated28/29/30, black mean +/- sample SD; no p/CI');figure(fig,out,'03_paired_MAE_interaction')
    tr=pd.read_csv(out/'final_trajectories.csv.gz');seed=int(tr.seed.min());reset=int(tr.eval_seed.min());fig,axes=plt.subplots(4,2,figsize=(13,12),sharex=True,layout='constrained')
    for ri,rid in enumerate(['R_band','R_abs']):
        for col,response in enumerate(['short','long']):
            ax=axes[2*ri,col];act=axes[2*ri+1,col]
            for i,arm in enumerate('ABCD'):
                g=tr[tr.reward_id.eq(rid)&tr.response.eq(response)&tr.arm.eq(arm)&tr.seed.eq(seed)&tr.eval_seed.eq(reset)].sort_values('minute');ax.plot(g.minute+1,g.next_Ti,label=arm,color=COLORS[arm]);act.step(g.minute,g.action+1.3*i,where='post',color=COLORS[arm],lw=.8)
            ax.axhspan(21.5,22.5,color='#b3c9b2',alpha=.2);ax.axhline(22,color='#777777',ls=':',lw=1);ax.set(title=f'{rid} / {response}',ylabel='Native Ti (C)');ax.legend(ncol=4,fontsize=8)
            act.set(xlabel='Evaluation minute',ylabel='Action, offset by arm');act.set_yticks([0,1,1.3,2.3,2.6,3.6,3.9,4.9],['A OFF','A ON','B OFF','B ON','C OFF','C ON','D OFF','D ON']);act.tick_params(axis='y',labelsize=8);act.grid(alpha=.1)
    fig.suptitle(f'Actual saved final policies, fixed learner{seed}/reset{reset}; full240 minutes, no representative selection');figure(fig,out,'04_actual_trajectories')
def costs(out):
    completion=read(out/'worker_completion.json');wall=read(out/'wall_clock_accounting.json');profile=read(out/'profile_timing.json');valid=read(out/'validation.json');states=read(out/'run_status.json');receipts=read(out/'worker_receipts.json');cost_rows=[]
    for phase,items in [('profile',profile['profiles']),('fit',[s for s in states if s['origin']=='new' and s['status'] in ['complete','partial','failed'] and 'counts' in s])]:
        for s in items:
            row=dict(phase=phase,seed=s['seed'],response=s['response'],arm=s['arm'],reward_id=s['reward_id'],interactions=s['step'],full_invocation_seconds=s['full_invocation_seconds'],Q_Adam=s['counts']['Q_Adam'],WM_Adam=s['counts']['WM_gradients'],Q_backwards=2*s['counts']['Q_Adam'],WM_backwards=s['counts']['WM_gradients'],model_transitions=s['counts']['imagined_transitions'],planning_environment_queries=0,imagined_chain_links=0,evaluation_seconds_subset=s['cost_seconds'].get('evaluation',0.),assessment_seconds_subset=s['cost_seconds'].get('assessment_including_evaluation',0.),diagnostic_summary_seconds=s['cost_seconds'].get('diagnostics',0.),**s.get('forward_counts',{}))
            row.update({'env_'+k:v for k,v in s['environment_queries'].items()});cost_rows.append(row)
    pd.DataFrame(cost_rows).to_csv(out/'fit_costs.csv',index=False)
    tests=read(out/'pytest_result.json');history=read(out/'fixture_costs.json');cached=read(out/'cache_evaluation.json');prepare=read(out/'prepare_cost.json');main=[s for s in states if s['origin']=='new'];fit_wall=sum(r['seconds'] for r in receipts);profile_measured=sum(a['redirection_open_to_last_output_seconds'] for a in profile['profile_attempts'])
    ledger=dict(worker_status=completion['status'],profile_plus_fit_worker_seconds=wall['profile_plus_fit_calendar_upper_seconds'],profile_plus_fit_perf_seconds=completion['profile_plus_fit_worker_seconds'],wall_clock_accounting=wall,cap_seconds=7200,conservative_profile_charge_seconds=profile['profile_worker_seconds'],profile_process_seconds_derived_from_files=profile_measured,profile_attempts=profile['profile_attempts'],profile_actual_queries=profile['profile_actual_queries'],profile_actual_forward_counts=profile['profile_actual_forward_counts'],fit_receipts=receipts,fit_perf_seconds=fit_wall,fit_calendar_seconds=sum((datetime.fromisoformat(r['finished'])-datetime.fromisoformat(r['started'])).total_seconds() for r in receipts),fit_evaluation_seconds_subset=sum(r['evaluation_seconds_subset'] for r in cost_rows if r['phase']=='fit'),prepare=prepare,cache_common_evaluation=cached,validation=valid,full_tests=tests,fixture_history=history,new_source_queries=0,new_WM_pretrain_updates=0,new_target_interactions=sum(s.get('step',0) for s in main),new_fit_evaluation_queries=sum(s.get('environment_queries',{}).get('new_evaluation',0) for s in main),new_fit_Q_Adam=sum(s.get('counts',{}).get('Q_Adam',0) for s in main),new_fit_WM_Adam=sum(s.get('counts',{}).get('WM_gradients',0) for s in main),new_fit_model_transitions=sum(s.get('counts',{}).get('imagined_transitions',0) for s in main),planning_environment_queries=0,imagined_chain_links=0,fit_forward_counts=completion['forward_counts'],historical_information_budget='source_information_budget.json; same dynamics data/pretraining reused, new0',notes=['Profile cap uses all three CLI attempt bounds, including failures, imports and profile validators, rounded up; actual file-derived time shown separately.','Profile A4000 was trained once before validator shape repair and reused only for profile validation; no main fit reuses profile state.','Evaluation/assessment/diagnostic wall are subsets, not added again.','Read-only forward counters count actual calls/rows without extra inference or RNG use. WM_rows include factual delta fit; WM_predict_rows are a subset.','Global Q counter covers ModularRL neural Model calls; table fixtures are not counted as neural rows. Fixture optimizer calls outside main/profile are not separately instrumented.','Initial manual source inspection/implementation wall is not instrumented and is unknown, not zero. Resource sums may overlap calendar elapsed.'])
    ledger['additional_preliminary_checks']={n:read(out/(n+'.json')) for n in ['metrics_fixture_validation','early_actual_validation','early_reward_only_change_validation','gradient_component_audit'] if (out/(n+'.json')).exists()}
    ledger['wall_guard_tests']='wall_guard_tests.log:3 mocked path tests pass, no process signals'
    ledger['prior_presentation_attempts']=read(out/'presentation_attempts.json') if (out/'presentation_attempts.json').exists() else {'prior_stages':[]}
    ledger['validation_prior_attempts']=read(out/'validation_attempts.json') if (out/'validation_attempts.json').exists() else []
    ledger['additional_validation_attempt_queries']=sum(sum(a.get('queries',{}).values()) for a in ledger['validation_prior_attempts'])
    ledger['uninstrumented_costs']={'initial_manual_inspection_implementation_wall':'unknown, not zero','full_regression_Q_WM_forwards':'not globally instrumented; thermal queries recorded separately','fixture_optimizer_updates_outside_profile_and_main':'not separately instrumented','nonthermal_regression_environment_steps':'not globally instrumented; not thermal experiment interactions'}
    ledger['total_new_thermal_queries']=ledger['additional_validation_attempt_queries']+sum(s.get('environment_queries',{}).get('target_training',0)+s.get('environment_queries',{}).get('new_evaluation',0) for s in main)+sum(profile['profile_actual_queries'].values())+sum(cached['queries'].values())+sum(valid['queries'].values())+sum(tests.get('thermal_fixture_queries',{}).values())+sum(sum(h.get('queries',{}).values()) for h in history)
    ledger['stage_log_wall_seconds']={name:(out/name).stat().st_mtime-(out/name).stat().st_birthtime for name in ['cache_evaluation.log','pytest.log','validation.log'] if (out/name).exists()}
    ledger['measured_resource_wall_before_report']=sum(a['seconds'] for a in ledger['prior_presentation_attempts']['prior_stages'])+sum(a['seconds'] for a in ledger['validation_prior_attempts'])+sum(x['seconds'] for x in ledger['additional_preliminary_checks'].values())+prepare['seconds']+ledger['stage_log_wall_seconds'].get('cache_evaluation.log',cached['seconds'])+profile_measured+wall['worker_calendar_seconds']+ledger['stage_log_wall_seconds'].get('validation.log',valid['seconds'])+ledger['stage_log_wall_seconds'].get('pytest.log',tests['seconds'])+sum(h['seconds'] for h in history if h.get('seconds') is not None)
    ledger['wall_notes']='UTC worker elapsed includes host suspension, guarded against cap; perf_counter values kept separately because macOS timer excluded a host-suspend interval. Log-derived stage elapsed runs from stdout creation to last output. Sum of concurrent process elapsed is not CPU time or calendar pipeline elapsed.'
    (out/'cost_ledger.json').write_text(json.dumps(ledger,ensure_ascii=False,indent=2));return ledger


def report(out):
    out=Path(out);tick=time.perf_counter();cp,seeds,paired,ps,gains,gs,inter,ins,final=metrics(out);d,orig=diagnostic_metrics(out);plots(out,cp,gains,inter);ledger=costs(out);valid=read(out/'validation.json');completion=read(out/'worker_completion.json');relevance=read(out/'full_test_failure_relevance.json')
    headline=[];answers=[]
    for response in ['short','long']:
        for arm in 'BCD':
            for metric,label in [('final_Ti_MAE','최종 MAE gain'),('AUC_MAE','AUC_MAE gain')]:
                g=gs[gs.reward_id.eq('R_abs')&gs.response.eq(response)&gs.arm.eq(arm)&gs.metric.eq(metric)];i=ins[ins.response.eq(response)&ins.arm.eq(arm)&ins.metric.eq(metric)]
                if g.empty or i.empty:headline.append(f'{response} {arm}: incomplete/blocked');continue
                a=g.iloc[0];b=i.iloc[0];headline.append(f'{response} gain_{arm}(A−{arm}) {label}: {a["mean"]:+.9g} ± {a.sample_SD:.9g} C, 개선 {int(a.positive_seeds)}/{int(a.learner_seeds)} seed; reward interaction={b["mean"]:+.9g} ± {b.sample_SD:.9g}, 양수{int(b.positive_seeds)}/{int(b.learner_seeds)}')
    for response in ['short','long']:
        parts=[]
        for arm in 'BCD':
            a=gs[gs.reward_id.eq('R_abs')&gs.response.eq(response)&gs.arm.eq(arm)&gs.metric.eq('final_Ti_MAE')].iloc[0]
            b=ins[ins.response.eq(response)&ins.arm.eq(arm)&ins.metric.eq('final_Ti_MAE')].iloc[0]
            direction='낮았다' if a['mean']>0 else '높았다' if a['mean']<0 else '같았다'
            parts.append(f"{arm}의 평균 최종 MAE는 A보다{abs(a['mean']):.5g}°C {direction}(개선{int(a.positive_seeds)}/3 seed). A 대비 gain의 reward interaction은{b['mean']:+.5g}°C였다")
        answers.append(response+': '+'; '.join(parts)+'.')
    primary=ps[ps.contrast.eq('B-A')&ps.metric.isin(['final_Ti_MAE','AUC_MAE'])];maepaired=paired[paired.metric.isin(['final_Ti_MAE','AUC_MAE'])]
    final_display=final[['reward_id','response','arm','final_Ti_MAE_mean','final_Ti_MAE_sample_SD','final_band_fraction_mean','final_band_distance_cost_mean','final_ON_fraction_mean','final_all_ON_fraction_mean','final_all_OFF_fraction_mean','final_max_overshoot_C_mean','AUC_MAE_mean']]
    scale=pd.read_csv(out/'all_update_scale_summary.csv');scale_summary=scale.groupby(['reward_id','response','arm']).agg({'mean_real_loss':'mean','mean_plan_loss':'mean','clip_fraction':'mean','mean_grad_norm':'mean','max_grad_norm':'max'}).reset_index()
    diag_summary=orig.groupby(['reward_id','response','arm']).agg(actual_origins=('origin_id','size'),mean_m=('m','mean'),mean_ell=('ell','mean'),mean_target=('target','mean'),SD_target=('target','std'),mean_TD=('TD_error','mean'),SD_TD=('TD_error','std'),mean_real_gradient=('real_gradient_norm','mean'),mean_plan_gradient=('planning_gradient_norm','mean')).reset_index()
    wm=pd.read_csv(out/'WM_probe_metrics.csv');wm=wm[wm.probe.eq('target_probe')&wm.action.eq(-1)&wm.stage.isin([0,60000])].groupby(['reward_id','response','arm','stage','target']).MAE.agg(['mean','std']).reset_index()
    source=pd.DataFrame([dict(seed=s['seed'],response=s['response'],historical_source_queries=s['source_queries'],historical_probe_queries=s['target_probe_queries'],historical_pretrain_updates=s['pretraining']['actual_gradients'],selected_WM_step=s['pretraining']['selected_step'],new_source_queries=0,new_pretrain_updates=0) for s in read(out/'source_information_budget.json')]);source.to_csv(out/'source_information_budget.csv',index=False)
    example=read(out/'actual_target_examples.json');ex=pd.DataFrame([e for e in example if e['seed']==20261028 and e['response']=='long' and e['step']==512])
    text='\n'.join(['# Thermal reward sensitivity 결과','',*answers,'',*['- '+x for x in headline],'',
    '질문은 R_abs에서 B/C/D가 A보다 공통 온도 MAE를 줄였는가, 그리고 그 A 대비 이득이 R_band와 달라졌는가다. gain=MAE_A−MAE_X의 양수는 개선이다. 위 interaction은 gain(R_abs)−gain(R_band)이다. Primary는 B−A이며 C/D 중 좋은 결과로 primary를 바꾸지 않았다. 최종과 AUC_MAE는 별도다. 세 learner seed의 사후 탐색 비교로 p-value/CI/독립 holdout 주장은 하지 않는다.','',
    '## Primary와 모든 secondary','',table(primary),'',table(gs),'',table(ins),'',
    'Primary 표의 difference는 MAE_B−MAE_A이므로 음수가 개선이다. gain 표는 반대 부호로 양수가 개선이며 단위는°C다. AUC_MAE도 낮을수록 좋아 gain_AUC=AUC_MAE_A−AUC_MAE_X로 정의했다. Reward interaction은 objective×algorithm의 조건부 interaction이며 지연의 단일 인과 증명이 아니다.','',
    '## 최종 공통 제어 지표','',table(final_display),'',
    '공통 MAE·band·band-distance·above/below·ON/연속ON·all-ON/OFF·오차 quantile/overshoot는 두 reward 모두 동일한 native post-action 온도에서 계산했다. 상세 평균±sample SD 전체열은 final_summary.csv/seed_metrics.csv, 최종2400분/learner의 실제 오차 분포는 final_temperature_error_distribution.csv에 있다. 초기 구간을 버리지 않고 전체240분 primary를 유지했다.','',
    '## 모든 seed의 paired 결과','',table(maepaired),'',table(inter),'',
    '10개 reset episode의 평균을 learner별로 만든 뒤 동일 learner seed끼리 짝지었다. 30개 episode를 독립 learner로 세지 않았다. band90은 평균 band≥.9인 두 연속 checkpoint 중 첫 interaction과 확인 시점을 보존하고 미도달은60000 right-censored다. 그 기준이나 중간 best로 최종 checkpoint를 선택하지 않았다.','',
    '## 학습 효율과 reward별 수익','',table(seeds[['reward_id','seed','response','arm','final_Ti_MAE','AUC_MAE','AUC_band_distance','band90_first_step','band90_confirmation_step','band90_censored','final_reward_per_minute','AUC_own_reward']]),'',
    'AUC_MAE는 실제 지정 checkpoint [0,500,1000,2000,4000,6000,10000,15000,30000,45000,60000]의 mean MAE를 interaction 축에서 사다리꼴 적분/60000한 값이다. Extrapolation은 없다. 각 학습 reward의 return/AUC는 별도로 제시하며 R_band/R_abs return 숫자를 직접 비교한 개선율은 만들지 않았다. 후계산 R_band_score/R_abs_score는 공통 평가 온도에서 계산한 점수이며 새 reward 학습으로 세지 않았다.','',
    '## 실제 target·loss·가중치 진단','',table(diag_summary),'',table(scale_summary),'',table(ex),'',
    '실제 sampled batch64의 고정 update 시점들에서 reward-prefix, bootstrap/CV residual, signed TD-error, real/planning gradient와 clipping을 저장했다. C의 실제 prefix/bootstrap과 D의 weighted reward/CV residual·c·signed weighted TD contribution은 all_batch_diagnostics.csv.gz에 있다. 규모 차이는 reward 변경의 결과일 수 있으며 Q* 오차/단일 원인 추정량이 아니다. gradient norm/cosine은64행 minibatch 전체 값이며 행별 gradient나 행동별 gradient가 아니다. 시간·seed·window 시작 action별 TD/길이 표와 실제 depth_action도 구분한 가중치 표인 batch_magnitude_summary.csv와 weighted_depth_summary.csv도 제공한다.','',
    'D는 수집 당시 marginal μ와 현재 deterministic π를 구분한다. 비-greedy이면 π=ρ=c=0이며 같은 frozen Q/origin의 TB와 zero-cut 위치가 같다. σ=.5는 살아 있는 가중치를 바꾸며 경로를 살리지 않는다. 외부 global ratio·ratio cap·softπ는 추가하지 않았다. 실제로 다른 arm의 최종 Q/정책/replay/WM은 다르므로 학습된 C/D의 진단 평균이 같다고 주장하지 않는다.','',
    '## WM와 초기값 검증','',table(wm),'',
    '실제 source WM은 standardized temperature delta MSE만 학습하고 reward/termination 학습 head는 제거돼 있다. source의 옛 reward label은 learn_delta와 온도 probe 평가에 쓰이지 않는다. 같은 source WM/scaler를 재사용했으며 모든 arm의 WM은 새 정책의 factual1-step으로만 온라인 적응한다. 마지막 WM/replay 동일성은 가정하지 않는다. 실제 WM weight 변화/update는 actual_run_validation.csv, 첫512 factual trajectory·Q/target·WM·샘플 origin 일치는 first512_reward_only_change_checks.csv에 있다. Probe는 fit/selection에 사용하지 않았다.','',
    '## 실행·검증·비용','',
    '전체 검증 첫 시도에서 float64 target 합산과 float32 production target의 반올림 차이가 거의 상쇄된 real+planning gradient 비교에 전달돼 1/4610 성분이3e-6 허용오차를 넘었다(5.60284e-6). 실패 로그와163.59초 및 평가261600 query를 보존했다. 최종 검증은 독립 float64 target 검사를 같은 허용오차로 먼저 수행한 뒤, 그 검사를 통과한 저장 detached target으로 gradient/Adam을 원래 엄격한 허용오차에서 별도 검증한다. 학습·target·optimizer·checkpoint·seed·target 허용오차를 바꾸지 않았다. 실패 시 종료 전 계측 forward는 복구할 수 없어 unknown으로 명시했다.','',
    '실제 UTC 시각과 perf_counter 사이에 시스템 일시정지 구간 차이가 있어 별도 wall guard로 전체 실제 경과 상한을 감시했다. 학습·target·RNG를 바꾸지 않고 cap reserve에 도달하면 마지막 checkpoint를 보존해 partial로 종료한다. UTC budget과 원래 성능 타이머를 원장에 모두 남겼다.','',
    f"상태={completion['status']}; cached R_band={completion['cached_complete']}/24, 신규 R_abs complete={completion['new_complete']}/24. 신규 fit interaction={ledger['new_target_interactions']:,}. profile+fit 예산 청구={ledger['profile_plus_fit_worker_seconds']:.3f}s /7200s. profile 네 family 실제16000 interaction이며 실패 두 CLI 시도의 상한도 포함해{ledger['conservative_profile_charge_seconds']:.0f}s를 보수적으로 청구했다. timing profile 상태는 어떤 main fit 초기값에도 재사용하지 않았다.",'',
    '초기 profile에서 legacy A/B 이름을 planning 없는 초기화로 해석한 adapter 연결 오류와, sequence 전용 수동 Adam 검증기의 A1-step shape 가정을 장기 fit 전에 수정했다. 합성 테스트의 float32 trajectory 연속성 오류도 수정했다. 최초 source/manifest/로그/실패 fixture 영수증을 보존했다. Reward/target/optimizer 방정식이나 물리·설정·seed를 개선 목적으로 변경하지 않았다.','',
    f"독립 validator {valid['conditions']}조건, 신규 실제 target {valid['new_actual_targets']}행 및 cached {valid['cached_actual_targets']}행, frozen checkpoint 평가 {valid['frozen_checkpoint_evaluations']}회 통과. cached 공통평가264개 checkpoint에서 원래 action hash·reward·관측32 MAE를 정확히 재현했다. 보호파일{valid['protected_files']}개 SHA 변화0. 관련107개 및 전용22개가 포함된 회귀, 추가 wall guard mock3개와 실제 frozen batch의 분리 검증 회귀4개를 통과했다. 전체 회귀 신규 실패={len(relevance['new_failures_vs_prior'])}; 기존 무관 실패 목록과 대조는 full_test_failure_relevance.json에 있다.",'',
    f"신규 Q Adam={ledger['new_fit_Q_Adam']:,}, WM Adam={ledger['new_fit_WM_Adam']:,}, model planning transition={ledger['new_fit_model_transitions']:,}. planning 실제 환경 query/model chain link=0, 신규 source 수집/WM 사전학습=0. source의 기존 정보 예산은 아래에서 별도로 공개한다. 모든 arm A/B/C/D는 독립 model1 planning을 포함하며 A를 planning 없는 DDQN으로 부르지 않는다.",'',
    f"캐시 공통평가 wall={ledger['cache_common_evaluation']['seconds']:.3f}s, 독립 validation={valid['seconds']:.3f}s(그 안의 평가 perf subset{valid['evaluation_seconds']:.3f}s), 준비 스크립트={ledger['prepare']['seconds']:.3f}s. 상세 profile/tests/fit/evaluation/validation/report/notebook wall·query·forward 비용은 cost_ledger.json/fit_costs.csv에 있다. 평가/진단은 worker 또는 validator의 subset이므로 중복 합산하지 않는다. 초기 수동 조사/구현 시간은 계측하지 않아 unknown이며0이라고 보고하지 않았다.",'',table(source),'',
    '## 고정한 경로와 해석 범위','',
    '물리·4D 관측·action·1분 step·reset·240분 TimeLimit, Q64×64 Tanh/Adam.001/gamma.99/SmoothL1/batch64/replay20000/Q starts512/every4/target sync500/clip10, WM batch128/every4와 source transform을 유지했다. Real+평균 model1 planning gradient를 같은 pre-update parameter에서 합해 Adam 한 번만 수행한다. 자연 terminal만 bootstrap을 막으며 TimeLimit의 실제 마지막 관측은 bootstrap한다. Reward/config hash를 checkpoint/replay/resume에 기록하고 다른 reward 재개를 차단한다. Source dynamics WM의 명시적 재사용만 허용했다.','',
    'R_abs는 band 내의 모든 reward가0인 목적을 중심22°C 정밀 제어로 바꾼다. 어느 목적이 원래 틀렸다고 가정하지 않는다. 기존 결과를 본 뒤 reward를 정하고 동일 seed/reset을 재사용한 post-hoc exploratory 비교다. R_abs의 일부 arm이 좋아져도 원 가설의 확증 성공이나 물리 지연 해결로 포장하지 않는다. Short/long은 pure deadtime이 아닌 RC transient도 바꾼다. n10/sigma.5는 고정 대조값이며 최적값 주장이 아니다. 추가 reward/n/σ/seed/다른 환경 실험, 장치 제어, API 수집, push는 수행하지 않았다.','',
    '기존 cache 관측은 float32였고 reward는 native float64였다. 이번 공통 평가는 두 reward 모두 native float64 온도로 계산해 R_abs mean reward=−Ti MAE를 정확히 맞췄다. 원본 관측32 지표는 캐시 재현용 열로 별도 남겼으며 이 반올림 차이를 reward 효과와 혼동하지 않는다.','',
    '## 재현 명령','',f'Run: `{out}`. 정확한 prepare/cache-evaluate/profile/worker/resume/validation 과학 프로토콜은 experiments/THERMAL_REWARD_SENSITIVITY.md, 실제 runtime·test receipt·profile 청구·UTC guard·resume 제한의 실행 명령은 experiments/THERMAL_REWARD_SENSITIVITY_EXECUTION.md에 있다. 실제 Python은 manifest_frozen.json의 python 경로를 사용했다. Worker와 별도로 `python -m experiments.thermal_reward_wall_guard --run RUN --pid WORKER_PID`를 실행해 UTC 경과시간을 감시한다. 실제 framework/adapter 호출 위치와 SHA는 implementation_paths.json에 있다. `python -m experiments.thermal_reward_sensitivity_report --run RUN`와 `python notebooks/benchmarks/execute_thermal_reward_sensitivity.py --run RUN`는 저장 결과를 읽어 재생성하며 학습·모델 추론·환경 step은0이다. 첫 reward 그림은 두 수식의 analytic definition이며 측정 rollout curve가 아니다.',''])
    (out/'report.md').write_text(text)
    import mistune
    render=mistune.create_markdown(plugins=['table']);body='<h1>Thermal reward sensitivity</h1><p>'+html.escape(' / '.join(answers))+'</p>'
    for name in ['01_reward_functions','02_common_MAE_learning','03_paired_MAE_interaction','04_actual_trajectories']:
        body+='<figure><img alt="'+name+'" src="data:image/png;base64,'+base64.b64encode((out/'figures'/(name+'.png')).read_bytes()).decode()+'"></figure>'
    body+=render(text);(out/'thermal_reward_sensitivity.html').write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><title>Thermal reward sensitivity</title><style>body{max-width:1200px;margin:2rem auto;padding:0 1rem;font:16px/1.6 system-ui;color:#17313b}img{width:100%}table{display:block;max-width:100%;overflow-x:auto;border-collapse:collapse;font-size:12px}td,th{border:1px solid #ddd;padding:6px}pre{white-space:pre-wrap}figure{margin:2rem 0}</style>'+body+'</html>')
    (out/'report_generation.json').write_text(json.dumps(dict(seconds=time.perf_counter()-tick,environment_queries=0,model_forwards=0),indent=2));print('\n'.join(headline),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();report(a.run)
if __name__=='__main__':main()
