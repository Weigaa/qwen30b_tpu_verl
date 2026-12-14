#!/usr/bin/env python3
"""CPU bootstrap plus non-additive planner and rank-parallel stage summaries."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from run_correctness import REPO,ROOT,HERE,save


def bootstrap(repetitions=3):
    code='''import json,runpy,sys,time
sys.path.insert(0,sys.argv[1])
t=time.perf_counter()
runpy.run_path(sys.argv[2],run_name="planner_import_probe")
print(json.dumps({"module_import_s":time.perf_counter()-t}))
'''
    rows=[]
    for repeat in range(repetitions):
        start=time.perf_counter()
        child=subprocess.run([sys.executable,'-c',code,str(REPO/'tools'),
            str(REPO/'tools/build_mode1_length_sorted_e2e_plan.py')],
            cwd=REPO,capture_output=True,text=True,check=True)
        wall=time.perf_counter()-start
        row=json.loads(child.stdout.splitlines()[-1])
        row.update(repeat=repeat+1,child_lifetime_s=wall,
            startup_transport_and_teardown_residual_s=max(0.,wall-row['module_import_s']))
        rows.append(row)
    return dict(repetitions=rows,
        scope='Fresh Python interpreters with warm filesystem caches, not cold-host measurements. Residual combines interpreter startup, transport and process teardown. No NPU initialization or planner solve.')


def summarize_stages(log):
    text=re.sub(r'\x1b\[[0-9;]*[mK]','',log.read_text(errors='replace'))
    stages=defaultdict(lambda:defaultdict(list))
    capture=defaultdict(list);elastic_events=[]
    for line in text.splitlines():
        rank=re.search(r'\[Rank (\d+) \|',line)
        match=re.search(r'rollout_stage_timing stage=(\S+) duration_s=([\d.]+)',line)
        if match and rank:stages[match[1]][int(rank[1])].append(float(match[2]))
        elastic=re.search(r'Elastic parallel (shrink|restore) done: rank=(\d+) (.*)',line)
        if elastic:
            timings={key:float(value)/1000 for key,value in
                re.findall(r'(rebuild_ms|refresh_ms|warmup_ms|aclgraph_invalidate_ms|aclgraph_recapture_ms|total_ms)=([\d.]+)',elastic[3])}
            active=re.search(r'active_ranks=\[([^]]*)\]',elastic[3])
            elastic_events.append(dict(event=elastic[1],rank=int(elastic[2]),
                active_ranks=list(map(int,re.findall(r'\d+',active[1]))) if active else list(range(16)),
                seconds=timings))
        if 'NPU_MEMORY_OWNERSHIP ' in line:
            row=json.JSONDecoder().raw_decode(line.split('NPU_MEMORY_OWNERSHIP ',1)[1])[0]
            if row['stage'] in ('before_graph_capture','after_graph_capture'):
                capture[row['rank']].append(row)
    result={}
    for name,ranks in stages.items():
        counts={r:len(v) for r,v in ranks.items()}
        aligned=set(ranks)==set(range(16)) and len(set(counts.values()))==1
        result[name]=dict(rank_occurrences=counts,
            parallel_occurrence_max_s=[max(v[i] for v in ranks.values())
                for i in range(next(iter(counts.values())))] if aligned else None,
            rank_sum_diagnostic_s=sum(map(sum,ranks.values())),
            alignment='All16 ranks have equal occurrence counts' if aligned else 'Unaligned rank counts. No critical-path estimate is supplied.')
    durations=[]
    for rank,rows in capture.items():
        pending=None
        for row in rows:
            if row['stage']=='before_graph_capture':pending=row
            elif pending is not None:
                durations.append(dict(rank=rank,seconds=row['time']-pending['time'],
                    before_free=pending['physical_free'],after_free=row['physical_free']))
                pending=None
    return dict(path=str(log),sha256=hashlib.sha256(log.read_bytes()).hexdigest(),
        rank_stages=result,capture_boundary_intervals=durations,
        elastic_rank_events=elastic_events,
        scope='Rank sums are not rollout latency. Occurrence maxima are parallel-stage estimates, not measured end-to-end critical paths. Nested timers must not be added. Synchronized memory snapshot time is included in capture-boundary intervals.')


def analyze(root):
    planning={}
    for path in sorted((root/'prediction_inputs').glob('*/planner_timing.json')):
        payload=json.loads(path.read_text())
        planning[path.parent.name]=dict(path=str(path),**payload)
    online={}
    for kind in ('correctness','memory'):
        for out in sorted((root/kind).glob('*')):
            if not (out/'exit.json').exists():continue
            if json.loads((out/'exit.json').read_text())['exit_code']!=0:continue
            logs=list((out/'epoch_001/logs').glob('*.txt'))
            if len(logs)==1:online[f'{kind}/{out.name}']=summarize_stages(logs[0])
    result=dict(planner=planning,online=online,
        scope='Instrumented diagnostics, not replacement production throughput. Planner phases partition main time, while component timers subdivide phases. Never sum both views.')
    boot=HERE/'overhead_bootstrap.json'
    if boot.exists():result['bootstrap']=json.loads(boot.read_text())
    save(HERE/'overhead_summary.json',result)
    lines=['# Diagnostic overhead observations','',
        'These CPU preparations ran alongside hardware validation. The timings are observations, not an isolated CPU performance comparison.','',
        '| Forecast | History | Dataset mapping | Pair graph and candidates | MILP | Repair | Planner main |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for mode,row in planning.items():
        component=row['component_seconds'];phase=row['phase_seconds']
        values=[component['history_update'],phase['dataset_mapping'],component['graph_construction'],
            component['milp_solving'],component['repair'],row['planner_main_seconds']]
        lines.append('| '+mode+' | '+' | '.join(f'{value:.4f}' for value in values)+' |')
    lines+=['','All values are seconds. Graph construction includes candidate and constraint construction. MILP and graph timers subdivide plan construction, so they must not be added to that phase again.','',
        'Bootstrap measurements use three fresh interpreters with warm filesystem caches. The residual combines interpreter startup, output transport and teardown.','',
        'Online records retain per-rank reload, group rebuild, expert-state refresh, capture, shrink and restore timings. Rank sums are not rollout latency. Capture intervals include synchronized diagnostic snapshots. Stable decode and uninstrumented throughput remain separate production measurements.','',
        'Completed online arms '+', '.join(online)]
    (HERE/'OVERHEAD_RESULTS.md').write_text('\n'.join(lines)+'\n')
    from report_results import write
    write(root)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bootstrap',action='store_true')
    parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args()
    if args.bootstrap:save(HERE/'overhead_bootstrap.json',bootstrap())
    result=analyze(args.root)
    print(json.dumps(dict(planner_modes=list(result['planner']),completed_online_arms=list(result['online'])),indent=2))


if __name__=='__main__':main()
