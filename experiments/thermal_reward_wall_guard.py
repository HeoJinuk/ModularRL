"""UTC elapsed guard for macOS sleep, with no model/environment access.

Run alongside worker: python -m experiments.thermal_reward_wall_guard
--run RUN --pid WORKER_PID. Main algorithm/training streams are untouched.
"""
import argparse,json,os,signal,time
from pathlib import Path
from datetime import datetime


def guard(out,pid):
    out=Path(out);profile=json.loads((out/'profile_timing.json').read_text());charge=profile['profile_worker_seconds'];start=(out/'worker.log').stat().st_birthtime
    cap=7200.;reserve=10.;deadline=start+cap-charge-reserve
    config=dict(worker_pid=pid,worker_stdout_created_unix=start,profile_charge_seconds=charge,cap_seconds=cap,shutdown_reserve_seconds=reserve,UTC_deadline_unix=deadline,clock='time.time UTC includes host sleep; worker perf_counter retained separately',new_environment_queries=0,new_model_forwards=0)
    (out/'wall_clock_guard_config.json').write_text(json.dumps(config,indent=2))
    while True:
        completion=out/'worker_completion.json'
        if completion.exists():
            try:result=json.loads(completion.read_text())
            except json.JSONDecodeError:time.sleep(.1);continue
            end=datetime.fromisoformat(result['finished']).timestamp();wall=max(0.,end-start);upper=charge+wall+1.
            receipt=dict(**config,status='complete' if result['status']=='complete' else 'partial',worker_calendar_seconds=wall,profile_plus_fit_calendar_upper_seconds=upper,worker_perf_counter_profile_plus_fit_seconds=result['profile_plus_fit_worker_seconds'],difference_calendar_minus_perf_seconds=upper-result['profile_plus_fit_worker_seconds'],within_cap=upper<=cap,guard_terminated=False)
            (out/'wall_clock_accounting.json').write_text(json.dumps(receipt,indent=2));return receipt
        try:os.kill(pid,0)
        except ProcessLookupError:
            receipt=dict(**config,status='interrupted',finished_unix=time.time(),guard_terminated=False)
            (out/'wall_clock_accounting.json').write_text(json.dumps(receipt,indent=2));return receipt
        if time.time()>=deadline:
            os.kill(pid,signal.SIGTERM)
            receipt=dict(**config,status='partial',reason='UTC wall cap reserve; preserve latest saved resume/checkpoint; reconcile active receipt before any resume',finished_unix=time.time(),guard_terminated=True)
            (out/'wall_clock_accounting.json').write_text(json.dumps(receipt,indent=2));return receipt
        time.sleep(1.)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--pid',type=int,required=True);a=p.parse_args();print(guard(a.run,a.pid),flush=True)
