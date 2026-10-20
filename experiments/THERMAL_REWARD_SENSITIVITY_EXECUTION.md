# Local execution and audit commands

These are local synthetic experiments. Every arm includes independent model1 planning. The frozen scientific protocol is `THERMAL_REWARD_SENSITIVITY.md`; this companion explains launch receipts and the UTC guard added during execution. No framework or thermal dynamics changes are required.

## Runtime and completed run

```sh
cd '/Users/labuser/Documents/ChatGPT/Modular RL'
export THERMAL_PY='/Users/labuser/Documents/ChatGPT/논문연구/paju/preprocessing/irrigation_qc/.venv/bin/python'
export THERMAL_RUN='/Users/labuser/Documents/ChatGPT/Modular RL/runs/thermal_reward_sensitivity/20261020_143206'
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MPLBACKEND=Agg
```

The completed run is an immutable result record. Do not relaunch its worker/profile or overwrite its timing/validation receipts. Report/notebook regeneration below only reads saved measurements but writes presentation artifacts. Independent validation below performs real inference/environment evaluation and must be charged as a new audit invocation if repeated.

```sh
"$THERMAL_PY" -m experiments.thermal_reward_sensitivity_report --run "$THERMAL_RUN"
"$THERMAL_PY" notebooks/benchmarks/execute_thermal_reward_sensitivity.py --run "$THERMAL_RUN"
# Optional independent re-audit; preserve the original receipt first:
# "$THERMAL_PY" -m experiments.validate_thermal_reward_sensitivity --run "$THERMAL_RUN"
```

## Fresh fixed run

This describes reproduction, not an additional run performed for the delivered comparison. `prepare` allocates a new timestamped directory, verifies the existing band caches, and copies only initial source artifacts. It never uses profile/final Q as main initialization.

```sh
export THERMAL_RUN="$("$THERMAL_PY" -m experiments.thermal_reward_sensitivity prepare)"
"$THERMAL_PY" -m experiments.thermal_reward_sensitivity cache-evaluate --run "$THERMAL_RUN" > "$THERMAL_RUN/cache_evaluation.log" 2>&1
```

The worker requires a passing test receipt for that run. The following records actual fixture queries/forwards and test elapsed time; it runs existing thermal unit/smoke tests, not additional long fits.

```sh
"$THERMAL_PY" - <<'PY' > "$THERMAL_RUN/related_tests.log" 2>&1
import os,sys,time
from pathlib import Path
import pytest
from experiments import thermal_reward_sensitivity as rs
root=Path.cwd();out=Path(os.environ['THERMAL_RUN'])
sys.path.insert(0,str(root/'tests'));rs.configure();tick=time.perf_counter();q0=rs.QUERY_COUNTS.copy();f0=rs.FORWARDS.copy()
with rs.count_forwards():
    code=pytest.main(['-q','-p','no:cacheprovider',*[str(root/'tests'/f'test_thermal_{n}.py') for n in ['response','sweep','cause_audit','planning','tree_backup','q_sigma','reward_sensitivity']]])
rs.write(out/'related_tests.json',dict(exitcode=code,seconds=time.perf_counter()-tick,queries=dict(rs.QUERY_COUNTS-q0),forward_counts=dict(rs.FORWARDS-f0)))
raise SystemExit(code)
PY
```

The clean four-family profile uses 4000 steps each. This wrapper also charges process imports/validation/serialization and UTC elapsed, rather than only the inner trainer timer. A failed profile is retained and must be charged before any repaired invocation; never silently replace its time or reuse its state as a main initialization. The delivered run retains its two pre-fit failure receipts and conservatively charges all attempts, 56 seconds.

```sh
"$THERMAL_PY" - <<'PY'
import os,sys,time,subprocess,math,json
from pathlib import Path
out=Path(os.environ['THERMAL_RUN']);start=time.time()
with (out/'profile.log').open('w') as log:
    p=subprocess.run([sys.executable,'-m','experiments.thermal_reward_sensitivity','profile','--run',str(out)],stdout=log,stderr=subprocess.STDOUT)
elapsed=time.time()-start
(out/'profile_process_receipt.json').write_text(json.dumps(dict(seconds=elapsed,exitcode=p.returncode)))
if p.returncode:raise SystemExit(p.returncode)
f=out/'profile_timing.json';a=json.loads(f.read_text());a['successful_phase_worker_seconds_original']=a['profile_worker_seconds'];a['profile_worker_seconds']=math.ceil(elapsed)+1
a['profile_actual_queries']=a['queries'];a['profile_actual_forward_counts']=a['forward_counts']
a['profile_attempts']=[dict(log='profile.log',redirection_open_to_last_output_seconds=elapsed,charged_upper_seconds=a['profile_worker_seconds'])]
a['estimated_profile_plus_fit']=a['profile_worker_seconds']+a['estimated_fit_seconds'];a['status']='pass' if a['estimated_profile_plus_fit']<7200 else 'blocked';f.write_text(json.dumps(a,indent=2))
assert a['status']=='pass','Budget insufficient; do not change the fixed table or launch extra fits'
PY
```

Launch only after passing tests, cache equivalence and profile. The worker saves checkpoints/resume state and runs seed→long/short→A/B/C/D. The guard uses UTC time including host suspension, and signals only this worker at the remaining cap reserve. Keep both logs.

```sh
"$THERMAL_PY" -u -m experiments.thermal_reward_sensitivity worker --run "$THERMAL_RUN" > "$THERMAL_RUN/worker.log" 2>&1 &
THERMAL_WORKER_PID=$!
"$THERMAL_PY" -u -m experiments.thermal_reward_wall_guard --run "$THERMAL_RUN" --pid "$THERMAL_WORKER_PID" > "$THERMAL_RUN/wall_guard.log" 2>&1 &
THERMAL_GUARD_PID=$!
wait "$THERMAL_WORKER_PID"
wait "$THERMAL_GUARD_PID"
"$THERMAL_PY" -m experiments.validate_thermal_reward_sensitivity --run "$THERMAL_RUN" > "$THERMAL_RUN/validation.log" 2>&1
```

## Resume and accounting limits

The worker command above resumes reward/config-matched partial contexts and skips complete/failed cells. Cross-reward/config resume is rejected. A controlled split/whole smoke test verifies identical learned state and training RNG. The delivered 24 main fits required no resume.

After an external interruption, an `active` worker receipt deliberately blocks automatic restart. Reconcile its actual UTC interval, checkpoint step, unexported partial records and consumed queries/forward costs before clearing that gate. The checkpoint preserves training state; in-flight process counters are not a complete resource receipt. Preserve the original log creation time and cumulative wall budget when restarting the UTC guard. Do not truncate `worker.log`, reset the cap, discard an interrupted attempt, mark partial as complete, or relaunch a failed cell as an extra fit. If these costs cannot be recovered or the cap cannot cover the remainder, retain partial status. There is no automatic resume command that grants a fresh 7200-second budget.

## Delivered audit metadata

The current run contains the full test history, two preflight amendments, historical source budget, UTC/performance timers, actual forward counts, original/frozen SHA lists and all 48 condition states. `implementation_paths.json` records exact source symbols/lines/SHA. `postprocessing_receipts.json` records the actual Python commands and stage costs. Full pytest was run as `python -m pytest -q`; the nine failures match the preceding experiment and are enumerated in `full_test_failure_relevance.json`. Presentation regeneration requires the saved audit/cost receipts; it is not a substitute for running/charging those stages in a fresh run.
