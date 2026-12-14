"""Audit each targeted arm without treating ordinary KV preemption as failure."""
from collections import Counter,defaultdict
import importlib.util
import hashlib
import json
import math
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
sys.path.insert(0,str(REPO/'tools'))
from analyze_worker_composition import classify_tracebacks


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def parse_rollout_seconds(line):
    # Ray may append a process prefix without whitespace after the number.
    match=re.search(r'rollout_output_time_s:\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)(?=\s|\(|$)',line)
    if match is None:
        raise ValueError('Missing or malformed rollout duration')
    seconds=float(match[1])
    if not math.isfinite(seconds) or seconds<=0:
        raise ValueError('Invalid rollout duration')
    return seconds


def analyze_arm(root,kind,name):
    directory=root/'epoch_001'
    manifest=json.loads((root/'launch.json').read_text()) if (root/'launch.json').exists() else {}
    config=manifest.get('env',{})
    response_n=int(config.get('ROLLOUT_N',16))
    response_limit=int(config.get('MAX_RESPONSE_LENGTH',16384))
    batch_size=int(config.get('TRAIN_BATCH_SIZE',32))
    responses_per_step=batch_size*response_n
    baseline=manifest.get('method')=='vanilla'
    expected=10 if kind=='memory' and name=='natural_f2' else 5
    logs=list((directory/'logs').glob('*.txt'))
    if len(logs)!=1:raise ValueError('Expected one successful immutable log')
    text=re.sub(r'\x1b\[[0-9;]*[mK]','',logs[0].read_text(errors='replace'))
    if json.loads((root/'exit.json').read_text())['exit_code']!=0:
        raise ValueError('Child did not complete')
    if re.search(r'NPU out of memory|OutOfMemoryError|RayTaskError|Main MoE FULL/eager boundary shadow mismatch',text):
        raise ValueError('Fatal execution failure')
    teardown=classify_tracebacks(text)
    accounting=load_module('supplement_rank_time',HERE.parent/'mlsys2027_two_metrics_v2/analyze_rank_time.py')
    audits=[];caps=[];memory=[];shadows=[];weights=[];durations=[]
    rollout_ends=[];shrink_events=[]
    decoder=json.JSONDecoder()
    for line in text.splitlines():
        for marker,target in (('MODE1_STEP_RUNTIME_AUDIT ',audits),('TAILGUARD_CAP_AUDIT ',caps),
                ('NPU_MEMORY_OWNERSHIP ',memory),('MAIN_MOE_BOUNDARY_SHADOW ',shadows)):
            if marker in line:target.append(decoder.raw_decode(line.split(marker,1)[1])[0])
        if '=> rollout_output_time_s:' in line:
            durations.append(parse_rollout_seconds(line))
            stamp=accounting.timestamp(line)
            if stamp is None:raise ValueError('Rollout end has no timestamp')
            rollout_ends.append(stamp[0])
        shrink=re.search(r'Elastic parallel shrink done: rank=(\d+) active_ranks=\[([^]]*)\]',line)
        if shrink:
            stamp=accounting.timestamp(line)
            if stamp is None:raise ValueError('Topology transition has no timestamp')
            shrink_events.append(dict(time=stamp[0],rank=int(shrink[1]),
                active_ranks=list(map(int,re.findall(r'\d+',shrink[2])))))
        if 'MOE_WEIGHT_VALUE_AUDIT ' in line:
            import ast
            weights.append(ast.literal_eval(line.split('MOE_WEIGHT_VALUE_AUDIT ',1)[1]))
    identities={(s,r) for s in range(1,expected+1) for r in range(16)}
    if len(audits)!=expected*16 or {(a['step'],a['rank']) for a in audits}!=identities:
        raise ValueError('Incomplete full-rank generation coverage')
    if not all(a['complete'] and a['full_iterations']>0 for a in audits):
        raise ValueError('Incomplete FULL decode')
    if len(durations)!=expected:raise ValueError('Missing complete rollout windows')
    if any(a['global_failed'] or a['mismatch_count'] for a in shadows):
        raise ValueError('Model boundary mismatch')
    plans=({p['step']:p for p in json.loads((directory/'oracle/length_sorted_rank_plan.json').read_text())}
        if not baseline else {step:dict(selected_floor=16) for step in range(1,expected+1)})
    actual_caps={(c['step'],c['rank']):c['max_tokens'] for c in caps}
    if set(actual_caps)!=identities:raise ValueError('Missing actual response limits')
    scorer=load_module('supplement_reward',REPO/'deepscaler.py')
    quality=[];totals=0;by_step={};all_prompt_counts=Counter()
    for step in range(1,expected+1):
        path=directory/f'rollout_data/{step}.jsonl'
        rows=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if len(rows)!=responses_per_step:raise ValueError('Missing real generated requests')
        prompt_counts=Counter(row['input'] for row in rows)
        all_prompt_counts.update(prompt_counts)
        if len(prompt_counts)!=batch_size or set(prompt_counts.values())!={response_n}:
            raise ValueError(f'Expected exactly{batch_size} real prompts with{response_n} responses each')
        cap=actual_caps[(step,0)]
        if any(actual_caps[(step,r)]!=cap for r in range(16)):raise ValueError('Per-rank cap differs')
        raw_lengths=[];short=global_hits=empty=0;scores=[]
        for row in rows:
            if 'vllm_raw_response_len' in row:
                length=int(row['vllm_raw_response_len'])
            else:
                # Updated-policy outputs need only the separate standard
                # length file, never retokenized text. No speedup claim uses
                # this instrumented memory diagnostic.
                length=None
            if not row['output'].strip():empty+=1
            if length is not None:
                if length>cap or length<=0:raise ValueError('Invalid raw response length')
                raw_lengths.append(length)
                short+=int(cap<response_limit and length==cap)
                global_hits+=int(cap==response_limit and length==cap)
            score=row.get('score')
            if score is None:score=scorer.compute_score('deepscaler',row['output'],row['gts'])
            scores.append(float(score))
        if empty==len(rows):raise ValueError('All answers empty in completed step')
        if not raw_lengths:
            lengths=list(map(int,(directory/f'rollout_length/length_{step}.txt').read_text().split()))
            if len(lengths)!=responses_per_step:raise ValueError('Missing actual response-mask lengths')
            raw_lengths=[n-1 if cap<response_limit and n==cap+1 else n for n in lengths]
            short=sum(cap<response_limit and n==cap for n in raw_lengths)
            global_hits=sum(cap==response_limit and n==cap for n in raw_lengths)
        elif len(raw_lengths)!=responses_per_step:
            raise ValueError('Partial raw-length metadata within one step')
        tokens=sum(raw_lengths);totals+=tokens;quality.extend(scores)
        records=[a for a in audits if a['step']==step]
        end=rollout_ends[step-1];start=end-durations[step-1]
        transitions=[event for event in shrink_events if start<=event['time']<=end]
        actual_floors=sorted({16}|{len(event['active_ranks']) for event in transitions},reverse=True)
        by_step[step]=dict(responses=responses_per_step,response_tokens=tokens,cap=cap,
            planned_floor=plans[step]['selected_floor'],short_guard_boundary_hits=short,
            actual_floors=actual_floors,actual_min_floor=min(actual_floors),
            actual_topology_events=transitions,
            global_limit_hits=global_hits,mean_reward=sum(scores)/responses_per_step,
            empty_answers=empty,
            preemptions=sum(a['preemptions'] for a in records),
            no_nonfull_decode_verified=all(a['eager_iterations']==a['global_prefill_iterations'] for a in records),
            rollout_s=durations[step-1])
    if len(all_prompt_counts)!=batch_size*5 or set(all_prompt_counts.values())!={response_n*(expected//5)}:
        raise ValueError('Cross-step prompt identities are missing, repeated or substituted')
    cohort_digest=hashlib.sha256(json.dumps(sorted(all_prompt_counts)).encode()).hexdigest()
    result=dict(status='COMPLETE_AUDITED',kind=kind,method=name,steps=expected,
        responses=responses_per_step*expected,response_tokens=totals,mean_reward=sum(quality)/len(quality),
        rollout_n=response_n,global_response_limit=response_limit,
        unique_prompts=len(all_prompt_counts),prompt_cohort_sha256=cohort_digest,
        rollout_s=sum(durations),Q=totals/sum(durations),
        preemptions=sum(a['preemptions'] for a in audits),step_results=by_step,
        diagnostic_only=kind=='memory',global_limit_and_short_guard_hits_separate=True,
        teardown_diagnostics=teardown,actual_shrink_floor_is_not_required_to_equal_plan=True)
    if kind in ('prediction','sensitivity'):
        occupancy=accounting.parse_epoch(dict(epoch_dir=str(directory),step_seconds=durations,response_tokens=totals),by_step,
            responses_per_step=responses_per_step)
        H=[sum(s['occupied_rank_s_bounds'][i] for s in occupancy['steps']) for i in (0,1)]
        result.update(occupied_rank_s_bounds=H,E_bounds=[totals/H[1],totals/H[0]],occupancy=occupancy,
            accounting='Confirmed local release to first restore/wake. Preparation, cleanup and reoccupation charged. Clock-resolution bounds retained.')
    else:
        if sorted({m['rank'] for m in memory})!=list(range(16)):
            raise ValueError('Physical ownership audit did not cover all16 ranks')
        if not shadows:raise ValueError('Updated-weight generation lacks boundary checks')
        if not weights or any(w['failed'] for w in weights):raise ValueError('Missing or failed current-source reload audits')
        digest_by_rank=defaultdict(set)
        for w in weights:
            if 'source_weight_sha256' in w:digest_by_rank[w['ep_rank']].add(w['source_weight_sha256'])
        if not any(len(v)>1 for v in digest_by_rank.values()):
            raise ValueError('No observed change in the audited updated expert weights')
        by_state=defaultdict(list)
        for m in memory:
            active=m.get('active_graph_world_ranks')
            by_state[(m['rank'],m['stage'],str(m.get('planned_floor')),
                str(m.get('planned_kv_tokens')),len(active) if active is not None else -1)].append(m)
        physical={str(rank):dict(
            observed_peak_used_bytes=max(m['physical_total']-m['physical_free'] for m in memory if m['rank']==rank),
            allocator_max_allocated=max(m['max_allocated'] for m in memory if m['rank']==rank),
            allocator_max_reserved=max(m['max_reserved'] for m in memory if m['rank']==rank)) for rank in range(16)}
        result.update(memory_samples=len(memory),physical_memory_by_rank=physical,
            same_stage_series=[dict(rank=rank,stage=stage,planned_floor=floor,
                planned_kv_tokens=kv_tokens,active_world_size=world_size,samples=len(rows),
                first_free=rows[0]['physical_free'],last_free=rows[-1]['physical_free'],
                free_series=[r['physical_free'] for r in rows],times=[r['time'] for r in rows],
                steps=[r.get('step',-1) for r in rows])
                for (rank,stage,floor,kv_tokens,world_size),rows in sorted(by_state.items())],
            source_weight_digest_versions={str(k):len(v) for k,v in digest_by_rank.items()},
            graph_pool_samples=[dict(rank=m['rank'],stage=m['stage'],time=m['time'],
                physical_free=m['physical_free'],graph_pools=m['graph_pools'])
                for m in memory if 'graph_pools' in m],
            source_weight_audit_scope='Exact source-to-execution checks for layer0 experts. Current graph/eager boundary forwards cover the complete model, but do not establish all-layer source-value equality.',
            boundary_shadow_checks=len(shadows),actual_shadow_floors=sorted({len(s['active_ranks']) for s in shadows}),
            physical_peak_scope='Observed synchronized phase-boundary physical HBM samples. Allocator maxima are per-process lifetime counters, not a continuous all-device physical peak.',
            leak_conclusion='Inspect repeated same-floor/same-phase states. A flat or rising reservation alone is not proof of a leak; detailed state series retained.',
            performance_scope='Instrumented diagnostic, not a replacement for production throughput results')
    return result
