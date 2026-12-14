"""Separate actual counters, passive hardware observations and diagnostic timing."""
from collections import defaultdict,Counter
from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
import re
from statistics import mean

TZ=timezone(timedelta(hours=8))


def stamp(line):
    m=re.search(r'(?:(2026)-)?(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)(?:,(\d{3}))?',line)
    if not m:return None
    y,month,day,hour,minute,second,ms=m.groups()
    value=datetime(int(y or 2026),int(month),int(day),int(hour),int(minute),int(second),int(ms or 0)*1000,tzinfo=TZ).timestamp()
    return value,value+(.001 if ms else 1.)


def contained(begin,end,windows):return any(lo<=begin<=end<=hi for lo,hi in windows)


def read_rows(path):
    with path.open() as stream:return [json.loads(line) for line in stream if line.strip()]


def analyze(root):
    launch=json.loads((root/'launch.json').read_text());policy=launch['method']
    steps=1 if policy=='vanilla' else 5
    assert json.loads((root/'exit.json').read_text())['exit_code']==0
    logs=list((root/'epoch_001/logs').glob('*.txt'));assert len(logs)==1
    text=re.sub(r'\x1b\[[0-9;]*[mK]','',logs[0].read_text(errors='replace'))
    assert set(re.findall(r'Initializing a V1 LLM engine \(v([^)]*)\)',text))=={'0.14.1'}
    if re.search(r'RayTaskError|NPU out of memory|OutOfMemoryError',text):raise ValueError('Runtime failure')
    audits=[];high=[];devices=[];phases=[];captures=[];progress=[];audit_times={};rpc=defaultdict(list)
    markers={'MODE1_STEP_RUNTIME_AUDIT ':audits,'RESOURCE_HIGHWATER ':high,
        'RESOURCE_DEVICE_IDENTITY ':devices,'RESOURCE_PHASE_EVENT ':phases,'RESOURCE_GRAPH_CAPTURE ':captures}
    for line in text.splitlines():
        for chunk in re.split(r'(?=\((?:WorkerDict|TaskRunner) pid=\d+\))',line):
            for marker,target in markers.items():
                if marker in chunk:
                    row=json.JSONDecoder().raw_decode(chunk.split(marker,1)[1])[0];target.append(row)
                    if marker=='MODE1_STEP_RUNTIME_AUDIT ':audit_times[(row['step'],row['rank'])]=stamp(chunk)
            match=re.search(r'rollout_forward_begin dp_rank=(\d+) iteration=(\d+)',chunk)
            if match and stamp(chunk):progress.append((int(match[1]),int(match[2]),*stamp(chunk)))
            match=re.search(r'Elastic parallel (shrink|restore) done: rank=(\d+).*total_ms=([\d.]+)',chunk)
            if match and stamp(chunk):
                lo,hi=stamp(chunk);duration=float(match[3])/1000
                rpc[match[1]].append((lo-duration,hi))
    expected={(step,rank) for step in range(1,steps+1) for rank in range(16)}
    assert {(r['step'],r['rank']) for r in audits}==expected and len(audits)==16*steps
    assert all(r['complete'] and r['full_iterations']>0 for r in audits)
    assert {(r['step'],r['rank']) for r in high}==expected and len(high)==16*steps
    assert all(r['complete'] and 1<=r['peak_used_blocks_including_null']<=r['num_blocks'] for r in high)
    assert all(r['minimum_free_blocks']==r['num_blocks']-r['peak_used_blocks_including_null'] for r in high)
    assert max(r['attention_graph_workspace_bytes'] for r in high)>0,'No measurable captured Attention workspace'
    rank_to_device={}
    for row in devices:
        ids=row['ray_accelerator_ids'].get('NPU',[])
        if len(ids)!=1:raise ValueError(f'Cannot identify unique physical NPU{row}')
        phy=int(ids[0]);assert rank_to_device.setdefault(row['rank'],phy)==phy
    assert set(rank_to_device)==set(range(16)) and set(rank_to_device.values())==set(range(16))
    phase_rows=[row for row in phases if row['event']=='end']
    windows=defaultdict(list)
    for row in phase_rows:windows[row['stage']].append((row['time']-row['duration_s'],row['time']))
    util=read_rows(root/'device_samples/util_samples.jsonl')
    hccs=read_rows(root/'device_samples/hccs_samples.jsonl')
    assert sum(row['complete'] for row in util)>5 and sum(row['complete'] for row in hccs)>5
    assert all({device['phy'] for device in row['devices']}==set(range(16)) for row in util if row['complete'])
    for row in hccs:
        if not row['complete']:continue
        assert {(endpoint['card'],endpoint['chip']) for endpoint in row['endpoints']}=={(card,chip) for card in range(8) for chip in range(2)}
        measured=sum(endpoint['tx_gbps']+endpoint['rx_gbps'] for endpoint in row['endpoints'])/2
        assert abs(measured-row['fabric_GB_s'])<1e-6
    classified=defaultdict(list)
    for sample in hccs:
        if not sample['complete']:continue
        begin,end=sample['begin'],sample['end']
        label=None
        # Coarse log timestamps make RPC envelopes uncertain. Only samples
        # at least one second inside an observed RPC are used for that label.
        for kind in ('restore','shrink'):
            if contained(begin,end,[(lo+1,hi-1) for lo,hi in rpc[kind]]):label=kind;break
        if label is None and contained(begin,end,windows['actor_to_rollout']):label='actor_to_rollout'
        if label is None and contained(begin,end,windows['generation']):
            if not any(begin<hi and end>lo for kind in rpc for lo,hi in rpc[kind]):label='steady_generation'
        if label:classified[label].append(sample['fabric_GB_s'])
    timing={}
    for stage in ('actor_to_rollout','generation','local_release'):
        selected=[row for row in phase_rows if row['stage']==stage]
        assert len(selected)==16*steps,(stage,len(selected))
        timing[stage]=[dict(step=step,maximum_rank_local_s=max(row['duration_s'] for row in selected if row['step']==step),
            global_host_span_s=max(row['time'] for row in selected if row['step']==step)-min(row['time']-row['duration_s'] for row in selected if row['step']==step))
            for step in range(1,steps+1)]
    result=dict(status='COMPLETE_AUDITED',policy=policy,steps=steps,diagnostic_only=True,
        no_hardware_work_in_analyzer=True,preemptions=sum(row['preemptions'] for row in audits),
        kv_highwater=high,attention_workspace_scope=high[0]['workspace_scope'],
        maximum_attention_workspace_bytes=max(row['attention_graph_workspace_bytes'] for row in high),
        phase_timings=timing,rank_to_physical_device=rank_to_device,
        hccs_phase_GB_s={stage:dict(samples=len(values),mean=mean(values),minimum=min(values),maximum=max(values)) for stage,values in classified.items()},
        hccs_scope='Sum of endpoint TX and RX divided by2. Samples fully contained in phase windows only. Query begin/end are retained, not assumed instantaneous.',
        util_complete_samples=sum(row['complete'] for row in util),hccs_complete_samples=sum(row['complete'] for row in hccs))
    result['hardware_phase_coverage']={kind:('OBSERVED' if classified.get(kind)
        else 'NO_QUALIFIED_SAMPLE' if rpc.get(kind) else 'PHASE_NOT_ENTERED') for kind in ('shrink','restore')}
    if policy=='vanilla':
        assert all(row['preemptions']==0 and row['eager_iterations']==1 for row in audits)
        output=read_rows(root/'epoch_001/rollout_data/1.jsonl')
        assert len(output)==512
        maxima={rank:max(row['vllm_raw_response_len'] for row in output if row['rollout_rank']==rank) for rank in range(16)}
        assert all(row['full_iterations']+row['eager_iterations']==maxima[row['rank']] for row in audits)
        start=min(lo for lo,hi in windows['generation'])
        global_end=(max(lo for rank,index,lo,hi in progress),min(v[1] for v in audit_times.values()))
        bounds={}
        points=[(index,lo,hi) for rank,index,lo,hi in progress]
        for rank,count in maxima.items():
            before=[lo for index,lo,hi in points if index<count]
            after=[hi for index,lo,hi in points if index>count]
            bounds[rank]=(max(before,default=start),min(after,default=global_end[1]))
        observations=defaultdict(list)
        for sample in util:
            if not sample['complete']:continue
            per_device={row['phy']:row for row in sample['devices']}
            for rank,phy in rank_to_device.items():
                lower,upper=bounds[rank]
                if start<=sample['begin']<=sample['end']<=lower:label='active'
                elif upper<=sample['begin']<=sample['end']<=global_end[0]:label='completed_but_coupled'
                else:continue
                observations[(rank,label)].append(per_device[phy]['aicore'])
        result['baseline_AICore']={f'{rank}/{label}':dict(samples=len(values),mean=mean(values)) for (rank,label),values in observations.items()}
        result['dummy_samples_observed']=any(label=='completed_but_coupled' and values for (rank,label),values in observations.items())
        result['baseline_completion_bounds']={str(rank):values for rank,values in bounds.items()}
        result['aicore_scope']='Passive device utilization samples joined by actual Ray NPU assignment and conservative completion brackets. Not the allocation metric.'
    missing=[kind for kind,value in result['hardware_phase_coverage'].items() if value=='NO_QUALIFIED_SAMPLE']
    if policy=='vanilla' and not result['dummy_samples_observed']:missing.append('dummy_AICore')
    result['missing_measurement_coverage']=missing
    if missing:result['status']='COMPLETE_RUNTIME_WITH_PARTIAL_HARDWARE_PHASE_COVERAGE'
    return result
