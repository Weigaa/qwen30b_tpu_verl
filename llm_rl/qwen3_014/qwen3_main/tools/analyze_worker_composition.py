#!/usr/bin/env python3
"""Decompose physically confirmed reuse into disjoint inter/intra-worker time.

For each 8-rank worker w, B_w is when its last rank completes resource
cleanup. G=max_w B_w ends the worker-composition observation. Worker-level
reuse is 8 sum_w(G-B_w). Only ranks actually detached by AdaFloor receive
intra-worker credit sum_r(B_w-release_ready_r). Non-detached ranks receive
no intra-worker credit for small cleanup/return timing differences. Restore
and any later shared handoff gap are not included in either reuse component.
"""
import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import re

ANSI=re.compile(r'\x1b\[[0-9;?]*[ -/]*[@-~]')
STAMP=re.compile(r'(?:(2026)-)?(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)(?:,(\d{3}))?')
TZ=timezone(timedelta(hours=8))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wall(line):
    m=STAMP.search(line)
    if not m:return None
    y,mo,d,h,mi,s,ms=m.groups()
    return datetime(int(y or 2026),int(mo),int(d),int(h),int(mi),int(s),int(ms or 0)*1000,tzinfo=TZ).timestamp()


def classify_tracebacks(text):
    """Retain the specific TBE daemon shutdown race, reject runtime failures."""
    blocks=re.findall(r'Traceback \(most recent call last\):.*?\n[^\n]*?(?:Error|Exception):[^\n]*',text,re.S)
    if len(blocks)!=text.count('Traceback (most recent call last):'):
        raise RuntimeError('Unclassified or incomplete traceback')
    for block in blocks:
        if not all(s in block for s in ('tbe/common/repository_manager/utils/common.py',
                'daemon_process','ProcessLookupError: [Errno 3] No such process')):
            raise RuntimeError('Runtime failure outside the known TBE shutdown race')
    return [{'kind':'TBE repository daemon shutdown ProcessLookupError',
             'phase':'process teardown','discarded_from_log':False} for _ in blocks]


def decompose(ready, detached):
    if set(ready)!=set(range(16)) or not set(detached)<=set(ready):
        raise ValueError('Require all16 release-ready observations and valid detached ranks')
    ends=[max(ready[r] for r in range(w*8,w*8+8)) for w in range(2)]
    G=max(ends)
    inter=8*sum(G-t for t in ends)
    intra=sum(ends[r//8]-ready[r] for r in detached)
    union=sum(G-(ready[r] if r in detached else ends[r//8]) for r in range(16))
    if min(inter,intra)<0 or abs(inter+intra-union)>1e-5:
        raise ValueError('Invalid or overlapping composition intervals')
    return dict(worker_release_complete_wall_s=ends,observation_end_wall_s=G,
        inter_worker_rank_s=inter,intra_worker_rank_s=intra,total_reusable_rank_s=union,
        multiplier_over_worker_only=(union/inter if inter>0 else None))


def analyze(root):
    root=Path(root).resolve()
    exit_info=json.loads((root/'exit.json').read_text())
    if exit_info['exit_code']!=0:raise RuntimeError('Incomplete run retained, not publication evidence')
    launch=json.loads((root/'launch.json').read_text())
    logs=list((root/'epoch_001/logs').glob('*.txt'))
    if len(logs)!=1:raise RuntimeError('Expected one immutable successful log')
    log=logs[0];text=ANSI.sub('',log.read_text(errors='replace'))
    if set(re.findall(r'Initializing a V1 LLM engine \(v([^)]*)\)',text))!={'0.14.1'}:
        raise RuntimeError('Missing runtime vLLM0.14.1 verification')
    engine_records=[line for line in text.splitlines() if 'Initializing a V1 LLM engine ' in line]
    if len(engine_records)<2 or any('data_parallel_size=8,' not in line for line in engine_records):
        raise RuntimeError('Expected two independent EP8 engine configurations')
    if re.search(r'NPU out of memory|collective.*timed out',text,re.I):
        raise RuntimeError('Runtime error in composition log')
    shutdown_diagnostics=classify_tracebacks(text)
    skipped_updates=text.count('skip reward/logprob/update after rollout generation for this step.')
    if skipped_updates!=5:raise RuntimeError('Require five explicitly frozen rollout-only steps')
    audits={};release={};exits=[];restores=[];durations=[];restore_done=[]
    for line in text.splitlines():
        # Ray can concatenate independently timestamped process records.
        for chunk in re.split(r'(?=\([^()\n]*pid=\d+\))',line):
            tm=wall(chunk)
            for marker,target in [('MODE1_STEP_RUNTIME_AUDIT ',audits),
                                  ('COMPOSITION_RANK_RELEASE_READY ',release)]:
                if marker in chunk:
                    row=json.JSONDecoder().raw_decode(chunk.split(marker,1)[1])[0]
                    key=(int(row['step']),int(row['rank']))
                    if key in target:raise RuntimeError(f'Duplicate {marker}{key}')
                    target[key]=dict(row,log_wall_s=tm)
            m=re.search(r'Elastic parallel shrink rpc done: global_rank=(\d+) active_ranks=\[([^]]*)\]',chunk)
            if m:
                rank=int(m[1]);active=list(map(int,re.findall(r'\d+',m[2])))
                if any(r//8!=rank//8 for r in active):raise RuntimeError('Cross-worker shrink detected')
                if rank not in active:exits.append((tm,rank,active))
            m=re.search(r'driver_restore_rpc_start_time=([0-9.]+)',chunk)
            if m:restores.append(float(m[1]))
            m=re.search(r'Elastic parallel restore done: rank=(\d+) dp_size=(\d+) ep_size=(\d+)',chunk)
            if m:
                if (int(m[2]),int(m[3]))!=(8,8):raise RuntimeError('Restore mixed independent EP workers')
                restore_done.append((tm,int(m[1])))
            if '=> rollout_output_time_s:' in chunk:
                durations.append(float(chunk.split('rollout_output_time_s:',1)[1].split()[0]))
    expected={(s,r) for s in range(1,6) for r in range(16)}
    if set(audits)!=expected or set(release)!=expected:
        raise RuntimeError(f'Incomplete audits/releases {len(audits)}/{len(release)}')
    if len(restores)!=5 or len(durations)!=5:raise RuntimeError('Missing five timing/restoration windows')
    for a in audits.values():
        if not a['complete'] or a['full_iterations']<=0:
            raise RuntimeError('Unverified FULL decode')
        if a['eager_iterations']!=a['global_prefill_iterations'] and not a['preemptions']:
            raise RuntimeError('Unexpected eager decode without preemption')
    scorer_file=Path(__file__).resolve().parents[1]/'deepscaler.py'
    spec=importlib.util.spec_from_file_location('composition_reward',scorer_file)
    grader=importlib.util.module_from_spec(spec);spec.loader.exec_module(grader)
    steps=[];responses=0;tokens=0;empty=0;prompt_counts=Counter();quality=[]
    previous=-float('inf')
    for step in range(1,6):
        ready={r:release[(step,r)]['time'] for r in range(16)}
        if not all(release[(step,r)]['native_release_complete'] for r in range(16)):
            raise RuntimeError('Physical release not acknowledged')
        end=max(ready.values())
        detached={r for tm,r,active in exits if previous<tm<=end}
        next_restore=restores[step] if step<5 else float('inf')
        restored_ranks=[r for tm,r in restore_done if restores[step-1]-1<=tm<next_restore-1]
        if detached and Counter(restored_ranks)!=Counter(range(16)):
            raise RuntimeError('A shrunk step did not restore every original EP8 worker')
        if not detached and restored_ranks and Counter(restored_ranks)!=Counter(range(16)):
            raise RuntimeError('Partial topology restore on an unshrunk step')
        item=decompose(ready,detached)
        if item['observation_end_wall_s']>restores[step-1]:
            raise RuntimeError('Restore overlaps an unconfirmed worker release')
        rawpath=root/f'epoch_001/rollout_data/{step}.jsonl'
        rows=[json.loads(line) for line in rawpath.read_text().splitlines() if line.strip()]
        lengths=list(map(int,(root/f'epoch_001/rollout_length/length_{step}.txt').read_text().split()))
        if len(rows)!=512 or len(lengths)!=512:raise RuntimeError('Missing512 actual responses')
        ranks=Counter(int(row['rollout_rank']) for row in rows)
        if ranks!=Counter({r:32 for r in range(16)}):raise RuntimeError('Incorrect real prompt/rank coverage')
        step_tokens=0;step_scores=[];eos_count=0
        for row,masklen in zip(rows,lengths):
            prompt_counts[row['input']]+=1
            n=int(row['vllm_raw_response_len'])
            if int(row['response_mask_length'])!=masklen or masklen not in (n,n+1):
                raise RuntimeError('Mask/raw length mismatch')
            if not row['output'].strip() or n<=0:empty+=1
            if len(row['response_token_ids'])!=masklen:raise RuntimeError('Missing exact output tokens')
            step_scores.append(grader.compute_score('deepscaler',row['output'],row['gts']))
            eos_count+=int(bool(row['vllm_has_eos']))
            step_tokens+=n
        tokens+=step_tokens;responses+=len(rows);quality.extend(step_scores)
        steps.append(dict(step=step,**item,detached_ranks=sorted(detached),
            topology_restored_ranks=sorted(restored_ranks),
            release_ready_by_rank=ready,restore_start_wall_s=restores[step-1],
            excluded_common_handoff_rank_s=16*(restores[step-1]-end),
            rollout_s=durations[step-1],response_tokens=step_tokens,
            offline_rollout_reward=sum(step_scores)/len(step_scores),eos_responses=eos_count,
            preemptions=sum(audits[(step,r)]['preemptions'] for r in range(16)),
            saved_response_sha256=sha(rawpath)))
        previous=restores[step-1]
    if empty or len(prompt_counts)!=160 or set(prompt_counts.values())!={16}:
        raise RuntimeError('Invalid generation coverage or empty responses')
    inter=sum(s['inter_worker_rank_s'] for s in steps)
    intra=sum(s['intra_worker_rank_s'] for s in steps)
    return dict(status='V014_GRAPH_WORKER_COMPOSITION_AUDITED',seed=0,steps=5,
        source=dict(run_root=str(root),log=str(log),log_sha256=sha(log),
            launch_sha256=sha(root/'launch.json'),plan_sha256=sha(root/'plan/rank_plan.json')),
        protocol=launch['protocol'],skipped_policy_updates=skipped_updates,
        responses=responses,response_tokens=tokens,empty_responses=empty,
        offline_rollout_reward=sum(quality)/len(quality),reward_scorer_sha256=sha(scorer_file),
        inter_worker_rank_s=inter,intra_worker_rank_s=intra,total_reusable_rank_s=inter+intra,
        multiplier_over_worker_only=(inter+intra)/inter if inter>0 else None,
        full_decode_audits=len(audits),driver_restore_barriers=len(restores),
        worker_local_full_restores=len(restore_done),
        preemptions=sum(s['preemptions'] for s in steps),rollout_s=sum(durations),
        boundary='Confirmed rank-local resource release to completion of cleanup in both workers; all restore time and common handoff gap excluded from reuse credit',
        intra_credit='Only ranks with a confirmed EP detach; retained ranks have no within-worker cleanup-jitter credit',
        comparison='TLT-style worker-only reuse boundary and additional intra-worker capacity in one run, not a complete TLT implementation or a standalone speedup comparison',
        graph_buckets=launch['graph_buckets'],steps_detail=steps,
        shutdown_diagnostics=shutdown_diagnostics,
        runtime_audits=[audits[key] for key in sorted(audits)],
        runtime_source_sha256=launch['runtime_sha256'],
        plan_summary_sha256=sha(root/'plan/summary.json'),
        analyzer_sha256=sha(__file__))


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);args=p.parse_args()
    report=analyze(args.root)
    (args.root/'RESULT.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='steps_detail'},indent=2))


if __name__=='__main__':main()
