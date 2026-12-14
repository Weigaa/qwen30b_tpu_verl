#!/usr/bin/env python3
"""Inspect this ablation's retained logs/processes without starting NPU work."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import subprocess


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();r=a.root
    print('UTC',datetime.now(timezone.utc).isoformat())
    print('completed_seeds',[s for s in (0,2,3) if (r/f'seed_{s}/planned_f4/ARM_PASS.json').exists()])
    print('failures',[str(x.relative_to(r)) for x in r.glob('seed_*/**/FAILED.json')])
    logs=list(r.glob('seed_*/planned_f4/fig6/epoch_*/logs/*.txt'))
    if logs:
        latest=max(logs,key=lambda x:x.stat().st_mtime)
        text=re.sub(r'\x1b\[[0-9;]*[mK]','',latest.read_text(errors='replace')).replace('\r','\n')
        metrics=[]
        for line in text.splitlines():
            if re.search(r'(?:^|\s)step:\d+\s+-',line):
                values=dict(re.findall(r'([A-Za-z0-9_./-]+):([^ ]+)',line))
                metrics.append({k:values.get(k) for k in ('step','rollout/rollout_output_time_s',
                    'critic/score/mean','response_length/mean','actor/grad_norm','response/aborted_ratio')})
        print('latest_log',latest)
        print('log_mtime_utc',datetime.fromtimestamp(latest.stat().st_mtime,timezone.utc).isoformat())
        print('completed_step_metrics',json.dumps(metrics))
        sizes=re.findall(r'Applied epoch-planned ACLGraph buckets: step=(\d+)',text)
        print('current_step',sizes[-1] if sizes else None)
        caps=re.findall(r'TAILGUARD_CAP_AUDIT (\{[^\n]+)',text)
        decoded=[json.JSONDecoder().raw_decode(x)[0] for x in caps]
        print('actual_sampling_caps_seen',sorted({x['max_tokens'] for x in decoded}))
        progress=[l for l in text.splitlines() if 'rollout_forward_begin' in l and 'graph_mode=FULL' in l]
        print('last_full_progress',progress[-1][:500] if progress else None)
        print('runtime_failure',bool(re.search(r'RayTaskError|OutOfMemoryError|Memory_Allocation_Failure|RuntimeError:',text)))
    processes=subprocess.check_output(['ps','-eo','pid,stat,etime,args'],text=True)
    for line in processes.splitlines():
        if 'python3 -u analysis_eval/mlsys_tailguard_ablation/run_p4_no_tailguard.py run' in line and str(r) in line:
            print('live_controller',line.strip())


if __name__=='__main__':main()
