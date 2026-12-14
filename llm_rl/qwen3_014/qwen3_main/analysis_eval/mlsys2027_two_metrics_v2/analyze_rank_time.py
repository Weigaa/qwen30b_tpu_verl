#!/usr/bin/env python3
"""Account for primary rank occupancy, including reoccupation for restore.

Offline only. A released interval starts after native sleep and ends when
restore or wake resumes. Retained ranks are charged for the full rollout.
"""
import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
ANSI = re.compile(r'\x1b\[[0-9;?]*[ -/]*[@-~]')
PID = re.compile(r'\(WorkerDict pid=(\d+)\)')
STAMP = re.compile(r'(?:(2026)-)?(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)(?:,(\d{3}))?')
DETACH = re.compile(r'Elastic parallel shrink rpc done: global_rank=(\d+) active_ranks=\[([^]]*)\]')
RESTORE = re.compile(r'Elastic parallel groups restored: global_rank=(\d+) total_ms=([0-9.]+)')
REQUEST = re.compile(r'Elastic parallel restore requested after rollout: rank=(\d+)')
ELAPSED = re.compile(r'It took ([0-9.]+) seconds to wake up')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def timestamp(line):
    m = STAMP.search(line)
    if not m:
        return None
    year, month, day, hour, minute, second, ms = m.groups()
    t = datetime(int(year or 2026), int(month), int(day), int(hour), int(minute), int(second), int(ms or 0)*1000).timestamp()
    return t, t + (.001 if ms is not None else 1.)


def occupied_bounds(start,end,ready=None,resume=None):
    """Charge both sides of a free interval, clipping uncertainty to the window."""
    duration=end-start
    assert duration>0
    if ready is None:
        return [duration,duration],[0.,0.]
    ready_lo,ready_hi=(max(start,min(end,t)) for t in ready)
    close_lo,close_hi=(max(start,min(end,t)) for t in (resume or (end,end)))
    assert ready_lo<=ready_hi and close_lo<=close_hi
    free_lo=max(0,close_lo-ready_hi)
    free_hi=max(0,close_hi-ready_lo)
    assert 0<=free_lo<=free_hi<=duration
    return [duration-free_hi,duration-free_lo],[free_lo,free_hi]


def parse_epoch(epoch, quality_rows, responses_per_step=512):
    path = Path(epoch['epoch_dir'])
    logs = list((path/'logs').glob('*.txt'))
    assert len(logs) == 1
    log = logs[0]
    audits, pid_rank, ends = {}, {}, []
    sleeps, detached, resumes, progress = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    requests = []
    for line in ANSI.sub('', log.read_text()).splitlines():
        for chunk in re.split(r'(?=\([^()\n]*pid=\d+\))', line):
            tm = timestamp(chunk)
            if tm is None:
                continue
            m_pid = PID.match(chunk)
            pid = int(m_pid.group(1)) if m_pid else None
            if 'MODE1_STEP_RUNTIME_AUDIT ' in chunk:
                a = json.JSONDecoder().raw_decode(chunk.split('MODE1_STEP_RUNTIME_AUDIT ',1)[1])[0]
                assert pid is not None and a['complete']
                assert pid_rank.setdefault(pid,a['rank']) == a['rank']
                assert (a['step'],a['rank']) not in audits
                audits[(a['step'],a['rank'])] = {'data':a,'time':tm}
            if pid is not None and 'seconds to fall asleep.' in chunk:
                sleeps[pid].append(tm)
            m = DETACH.search(chunk)
            if m:
                rank = int(m.group(1))
                if rank not in list(map(int,re.findall(r'\d+',m.group(2)))):
                    detached[rank].append(tm)
            m = RESTORE.search(chunk)
            if m:
                elapsed = float(m.group(2))/1000
                resumes[int(m.group(1))].append({'kind':'restore_rpc',
                    'start':[tm[0]-elapsed-.000005,tm[1]-elapsed+.000005],
                    'end':tm,'elapsed_s':elapsed})
            m = REQUEST.search(chunk)
            if m:
                requests.append((int(m.group(1)),tm))
            m = ELAPSED.search(chunk)
            if m and pid is not None:
                elapsed = float(m.group(1))
                resumes[('pid',pid)].append({'kind':'wake',
                    'start':[tm[0]-elapsed-.0000005,tm[1]-elapsed+.0000005],
                    'end':tm,'elapsed_s':elapsed})
            if pid is not None and 'rollout_forward_begin ' in chunk:
                progress[pid].append(tm)
            if 'rollout_output_time_s:' in chunk:
                duration = float(chunk.split('rollout_output_time_s:',1)[1].split()[0])
                ends.append((tm[0],duration))
    assert len(pid_rank)==16 and len(audits)==80 and len(ends)==5, (path,len(pid_rank),len(audits),len(ends))
    rank_pid = {v:k for k,v in pid_rank.items()}
    for rank,tm in requests:
        resumes[rank].append({'kind':'restore_request','start':list(tm),'end':tm})
    for rank,pid in rank_pid.items():
        resumes[rank].extend(resumes[('pid',pid)])
    ends.sort()
    steps=[]
    for step,(end,duration) in enumerate(ends,1):
        assert abs(duration-epoch['step_seconds'][step-1])<1e-5
        start=end-duration
        q=quality_rows[step]
        assert q['responses']==responses_per_step and q['no_nonfull_decode_verified']
        ranks=[]
        for rank in range(16):
            audit=audits[(step,rank)]
            assert start <= audit['time'][0] <= end
            exits=[v for v in detached[rank] if start<=v[0]<=end]
            assert len(exits)<=1, (path,step,rank)
            if exits:
                ready=[v for v in sleeps[rank_pid[rank]] if audit['time'][0]<=v[0]<=end]
                assert len(ready)==1, (path,step,rank,ready)
                ready_lo,ready_hi=ready[0]
                assert ready_lo>=exits[0][0]
                candidates=[v for v in resumes[rank]
                            if start<=v['end'][0]<=end and v['start'][1]>=ready_lo]
                close_lo=min([v['start'][0] for v in candidates]+[end])
                close_hi=min([v['start'][1] for v in candidates]+[end])
                close_lo=max(start,min(end,close_lo))
                close_hi=max(start,min(end,close_hi))
                occupied,free=occupied_bounds(start,end,[ready_lo,ready_hi],[close_lo,close_hi])
                release_lo,release_hi=free
                assert not any(ready_hi < t[0] < close_lo for t in progress[rank_pid[rank]]), (path,step,rank)
                occupied_lo,occupied_hi=occupied
                intervals_lo=[[start,ready_lo]]
                intervals_hi=[[start,min(end,ready_hi)]]
                if candidates:
                    intervals_lo.append([close_hi,end])
                    intervals_hi.append([close_lo,end])
                ranks.append({'rank':rank,'detached':True,'ready_bounds':[ready_lo,ready_hi],
                    'reoccupation_bounds':[close_lo,close_hi],'reoccupation_observed':bool(candidates),
                    'reoccupation_events':candidates,'reusable_interval_s_bounds':[release_lo,release_hi],
                    'occupied_rank_s_bounds':[occupied_lo,occupied_hi],
                    'occupied_intervals_for_lower_bound':intervals_lo,
                    'occupied_intervals_for_upper_bound':intervals_hi,
                    'omitted_restore_tail_in_previous_estimate_s_bounds':
                        [max(0,end-close_hi),max(0,end-close_lo)]})
            else:
                ranks.append({'rank':rank,'detached':False,'occupied_rank_s_bounds':[duration,duration],
                    'occupied_intervals_for_lower_bound':[[start,end]],
                    'occupied_intervals_for_upper_bound':[[start,end]],
                    'reusable_interval_s_bounds':[0.,0.],
                    'omitted_restore_tail_in_previous_estimate_s_bounds':[0.,0.]})
        held=[sum(r['occupied_rank_s_bounds'][j] for r in ranks) for j in range(2)]
        steps.append({'step':step,'rollout_start_wall_s':start,'rollout_end_wall_s':end,
            'rollout_s':duration,'response_tokens':q['response_tokens'],
            'occupied_rank_s_bounds':held,'preemptions':q['preemptions'],'ranks':ranks})
    assert sum(s['response_tokens'] for s in steps)==epoch['response_tokens']
    return {'epoch_dir':str(path),'steps':steps,'log':{'path':str(log),'sha256':sha(log),'bytes':log.stat().st_size}}


def summarize(runs):
    summaries=[]
    for run in runs:
        T=sum(s['rollout_s'] for e in run['epochs'] for s in e['steps'])
        W=sum(s['response_tokens'] for e in run['epochs'] for s in e['steps'])
        H=[sum(s['occupied_rank_s_bounds'][j] for e in run['epochs'] for s in e['steps']) for j in range(2)]
        restore=[sum(r['omitted_restore_tail_in_previous_estimate_s_bounds'][j]
                     for e in run['epochs'] for s in e['steps'] for r in s['ranks']) for j in range(2)]
        summaries.append({'seed':run['seed'],'policy':run['policy'],'rollout_s_epoch':T/2,
            'response_tokens_epoch':W/2,'throughput_tokens_s':W/T,
            'occupied_rank_s_epoch_bounds':[v/2 for v in H],
            'efficiency_tokens_per_rank_s_bounds':[W/H[1],W/H[0]],
            'occupied_cost_rank_s_per_million_tokens_bounds':[v/W*1e6 for v in H],
            'added_restore_rank_s_epoch_bounds':[v/2 for v in restore]})
    aggregate={}
    for policy in dict.fromkeys(s['policy'] for s in summaries):
        rows=sorted([s for s in summaries if s['policy']==policy],key=lambda s:s['seed'])
        assert [s['seed'] for s in rows]==[0,2,3]
        agg={'throughput_tokens_s':mean(s['throughput_tokens_s'] for s in rows),
             'throughput_tokens_s_sample_sd':stdev(s['throughput_tokens_s'] for s in rows),
             'efficiency_midpoint_sample_sd':stdev(mean(s['efficiency_tokens_per_rank_s_bounds']) for s in rows)}
        for field in ['occupied_rank_s_epoch_bounds','efficiency_tokens_per_rank_s_bounds',
                      'occupied_cost_rank_s_per_million_tokens_bounds','added_restore_rank_s_epoch_bounds']:
            agg[field]=[mean(s[field][j] for s in rows) for j in range(2)]
        aggregate[policy]=agg
    base=aggregate['vanilla']
    for policy,agg in aggregate.items():
        agg['throughput_gain_percent']=100*(agg['throughput_tokens_s']/base['throughput_tokens_s']-1)
        a=agg['efficiency_tokens_per_rank_s_bounds'];b=base['efficiency_tokens_per_rank_s_bounds']
        agg['efficiency_gain_percent_bounds']=[100*(a[0]/b[1]-1),100*(a[1]/b[0]-1)]
        a=agg['occupied_cost_rank_s_per_million_tokens_bounds'];b=base['occupied_cost_rank_s_per_million_tokens_bounds']
        agg['cost_reduction_percent_bounds']=[100*(1-a[1]/b[0]),100*(1-a[0]/b[1])]
    return summaries,aggregate


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-bundle',action='store_true')
    args=parser.parse_args()
    target=HERE/'evidence/rank_time_accounting.json'
    if args.from_bundle:
        result=json.loads(target.read_text())
        runs=result['runs']
    else:
        p=json.loads((HERE/'evidence/primary_summary.json').read_text())
        a=json.loads((HERE/'evidence/tailguard_summary.json').read_text())
        qs=json.loads((HERE/'evidence/source_snapshots/primary/INCREMENTAL_OUTPUT_QUALITY.json').read_text())['steps']
        aq=json.loads((HERE/'evidence/source_snapshots/tailguard/INCREMENTAL_OUTPUT_QUALITY.json').read_text())['steps']
        items=[(t,qs,t['policy']) for t in p['trials']]+[(t['without_tailguard'],aq,'planned_f4_no_tg') for t in a['paired']]
        runs=[]
        for t,quality,policy in items:
            print('Accounting',t['seed'],policy,flush=True)
            epochs=[]
            for e in t['epochs']:
                rows={q['step']:q for q in quality if q['seed']==t['seed'] and q['policy']==t['policy'] and q['epoch']==Path(e['epoch_dir']).name}
                assert len(rows)==5
                epochs.append(parse_epoch(e,rows))
            runs.append({'seed':t['seed'],'policy':policy,'epochs':epochs})
        result={'scope':'Primary rollout occupancy, native-sleep release, restore/wake reoccupation included',
                'runs':runs,'not_hardware_busy_or_billing':True,'new_npu_experiments':0,
                'uncertainty':'Recorded-clock resolution, not statistical confidence intervals',
                'aggregation':'Pool two epochs within seed, mean seed metrics, relative gains are ratios of those means'}
    trials,aggregate=summarize(runs)
    result['trials']=trials
    result['aggregate']=aggregate
    target.write_text(json.dumps(result,indent=2)+'\n')
    detached=[r for run in runs for e in run['epochs'] for s in e['steps'] for r in s['ranks'] if r['detached']]
    review={'status':'PASS','trajectories':len(runs),'epochs':sum(len(r['epochs']) for r in runs),
            'steps':sum(len(e['steps']) for r in runs for e in r['epochs']),
            'rank_step_intervals':sum(len(s['ranks']) for r in runs for e in r['epochs'] for s in e['steps']),
            'detached_rank_windows':len(detached),
            'reoccupied_rank_windows':sum(r['reoccupation_observed'] for r in detached),
            'accounting_sha256':sha(target),'analyzer_sha256':sha(Path(__file__)),
            'restoration_charged_to_primary':True,'new_npu_experiments':0}
    (HERE/'evidence/rank_time_review.json').write_text(json.dumps(review,indent=2)+'\n')
    print(json.dumps(aggregate,indent=2),flush=True)


if __name__=='__main__':
    main()
