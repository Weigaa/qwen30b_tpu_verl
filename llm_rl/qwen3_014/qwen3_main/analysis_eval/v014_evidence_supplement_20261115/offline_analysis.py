#!/usr/bin/env python3
"""Read-only prediction analysis and common-model planner replay on v0.14 archives."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'tools'))
import build_mode1_length_sorted_e2e_plan as planner
from build_mode1_optimized_rank_plan import _prompt_content_key, PromptStats

DATA = Path('/data/adafloor_graph_results')
COMMON = Path('/data/adafloor_shared_state/common_epoch0_probe_gpu09_kv380800_permanent/epoch_000_mode0_probe')
PRIMARY = DATA / 'mlsys_fig6_v014_graph_calibrated_20261017T134200Z'
N2 = DATA / 'mlsys_n2_f8_349952_20261025T143000Z/primary'
NOGUARD = DATA / 'mlsys_p4_no_tailguard_20261021T134500Z'
CAPS = {2:131072., 4:280576., 8:349952., 16:380800.}
SEEDS = (0, 2, 3)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def distribution(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return dict(count=0)
    return dict(count=len(values), mean=float(values.mean()),
        **{f'p{q}':float(np.percentile(values,q)) for q in (0,25,50,75,90,95,99,100)})


def prompt_key(text):
    return _prompt_content_key(text)


def history(directory):
    path = directory / 'offline_planning_history.json'
    data = json.loads(path.read_text())
    assert data['prompt_count'] == 160 and data['responses_per_prompt'] == 16
    result = {}
    for i, record in enumerate(data['records']):
        key = prompt_key(record['input'])
        assert key not in result and len(record['lengths']) == 16
        result[key] = dict(lengths=tuple(map(float,record['lengths'])),step=i//32+1)
    assert len(result)==160
    return result


def epoch_path(root, seed, policy, epoch):
    residency = 'planned' if policy=='planned_f4' else 'natural'
    return root / f'seed_{seed}/{policy}/fig6/epoch_{epoch:03d}_mode1_{residency}'


def prediction_metrics(records):
    eligible = [r for r in records if not r['actual_global_censored'] and not r['history_global_censored']]
    assert eligible
    predicted = np.asarray([r['predicted_max'] for r in eligible])
    actual = np.asarray([r['actual_max'] for r in eligible])
    ratios = actual / predicted
    return dict(total_prompts=len(records), uncensored_both=len(eligible),
        actual_global_censored=sum(r['actual_global_censored'] for r in records),
        history_global_censored=sum(r['history_global_censored'] for r in records),
        underestimation_fraction=float(np.mean(ratios>1)),
        actual_over_predicted=distribution(ratios),
        underestimated_actual_over_predicted=distribution(ratios[ratios>1]),
        signed_relative_error=distribution((actual-predicted)/predicted),
        spearman_uncensored=float(spearmanr(predicted,actual).statistic))


def analyze_prediction():
    initial=history(COMMON)
    records=[]; epochs=[]; provenance=[]
    for seed in SEEDS:
        previous=initial
        predicted={k:max(v['lengths']) for k,v in initial.items()}
        for epoch in (1,2):
            directory=epoch_path(NOGUARD,seed,'planned_f4',epoch)
            actual=history(directory)
            assert set(actual)==set(initial)
            plans=json.loads((directory/'oracle/length_sorted_rank_plan_summary.json').read_text())
            assert all(not p['tail_guard_enabled'] and p['tail_guard_response_cap']==16384 for p in plans)
            for plan in plans:
                members=[k for k,v in actual.items() if v['step']==plan['step']]
                assert math.isclose(max(predicted[k] for k in members),plan['predicted_step_exit'],abs_tol=1e-5)
            ordered_prediction=sorted(predicted,key=lambda k:(predicted[k],k))
            ordered_actual=sorted(actual,key=lambda k:(max(actual[k]['lengths']),k))
            predicted_bucket={k:i//32 for i,k in enumerate(ordered_prediction)}
            actual_bucket={k:i//32 for i,k in enumerate(ordered_actual)}
            rho=float(spearmanr([predicted[k] for k in ordered_prediction],
                [max(actual[k]['lengths']) for k in ordered_prediction]).statistic)
            predicted_tail_sum=sum(max(max(actual[k]['lengths']) for k in ordered_prediction[i:i+32])
                for i in range(0,160,32))
            hindsight_tail_sum=sum(max(max(actual[k]['lengths']) for k in ordered_actual[i:i+32])
                for i in range(0,160,32))
            deployed_tail_sum=sum(max(max(v['lengths']) for v in actual.values() if v['step']==step)
                for step in range(1,6))
            subset=[]
            for k,v in actual.items():
                row=dict(seed=seed,epoch=epoch,prompt_sha256=hashlib.sha256(k.encode()).hexdigest(),
                    predicted_max=predicted[k],actual_max=max(v['lengths']),step=v['step'],guard_cap=16384,
                    predicted_bucket=predicted_bucket[k]+1,hindsight_bucket=actual_bucket[k]+1,
                    actual_global_censored=max(v['lengths'])>=16384,
                    history_global_censored=max(previous[k]['lengths'])>=16384,
                    actual_global_hits=sum(n>=16384 for n in v['lengths']))
                records.append(row);subset.append(row)
            epochs.append(dict(seed=seed,epoch=epoch,transition=f'{epoch-1}->{epoch}',
                **prediction_metrics(subset),spearman_all_observed=rho,
                exact_bucket_hit=float(np.mean([predicted_bucket[k]==actual_bucket[k] for k in actual])),
                adjacent_bucket_hit=float(np.mean([abs(predicted_bucket[k]-actual_bucket[k])<=1 for k in actual])),
                deployed_step_bucket_hit=float(np.mean([v['step']==actual_bucket[k]+1 for k,v in actual.items()])),
                predicted_order_observed_step_tail_sum=predicted_tail_sum,
                deployed_order_observed_step_tail_sum=deployed_tail_sum,
                hindsight_observed_step_tail_sum=hindsight_tail_sum,
                predicted_order_tail_gap_percent=100*(predicted_tail_sum/hindsight_tail_sum-1),
                deployed_order_tail_gap_percent=100*(deployed_tail_sum/hindsight_tail_sum-1)))
            for name in ('offline_planning_history.json','oracle/length_sorted_rank_plan_summary.json'):
                p=directory/name;provenance.append(dict(path=str(p),sha256=sha(p)))
            predicted={k:0.3*predicted[k]+0.7*max(v['lengths']) for k,v in actual.items()}
            previous=actual
    result=dict(status='COMPLETE_OFFLINE_NO_NPU',protocol='Three no-TailGuard arms, epochs0->1 and1->2, EMA decay0.3',
        unique_prompts=len(initial),observation_unit='prompt-epoch observation, not an independent unique prompt',
        initial_history_backend='vLLM0.11.0 shared preserved epoch0. This is the actual planner input. Epoch1 and epoch2 targets are vLLM0.14.1.',
        records=records,epochs=epochs,aggregate=prediction_metrics(records),
        aggregate_by_transition={f'{e-1}->{e}':prediction_metrics([r for r in records if r['epoch']==e]) for e in (1,2)},
        censoring='Global-limit observations are marked lower bounds. Error ratios exclude prompts censored in either adjacent history or target. Bucket and tail comparisons use observed capped lengths and are not uncensored oracle estimates.',
        bucket_protocol='Five equal-size groups of32. Equal lengths break ties by canonical prompt text. Deployed buckets additionally include bounded KV repair.',
        step_tail_unit='response-token length proxy, not seconds',
        new_npu_runs=0,sources=[dict(path=str(COMMON/'offline_planning_history.json'),sha256=sha(COMMON/'offline_planning_history.json'))]+provenance)
    save(HERE/'prediction.json',result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9,4),sharex=True,sharey=True)
    for epoch,ax in zip((1,2),axes):
        subset=[r for r in records if r['epoch']==epoch]
        for censored,color,marker,label in ((False,'#4C78A8','o','Uncensored target'),(True,'#E45756','^','Target at global limit')):
            rows=[r for r in subset if r['actual_global_censored']==censored]
            ax.scatter([r['predicted_max'] for r in rows],[r['actual_max'] for r in rows],s=9,c=color,marker=marker,alpha=.6,label=label)
        ax.plot([0,16384],[0,16384],'--',color='#555',linewidth=.8)
        ax.set(title=f'Epoch {epoch-1} history to epoch {epoch}',xlabel='Predicted maximum response length')
        ax.set_xlim(0,17000);ax.set_ylim(0,17000)
    axes[0].set_ylabel('Observed maximum response length');axes[1].legend(fontsize=7)
    fig.tight_layout();fig.savefig(HERE/'prediction_scatter.pdf');plt.close(fig)
    print(json.dumps(dict(stage='prediction',aggregate=result['aggregate']),indent=2),flush=True)
    return result


def ordinary_cases():
    for policy in ('natural_f2','natural_f4','planned_f4'):
        root=N2 if policy=='natural_f2' else PRIMARY
        for seed in SEEDS:
            for epoch in (1,2):
                yield policy,seed,epoch,epoch_path(root,seed,policy,epoch)
    for seed in SEEDS:
        for epoch in (1,2):
            yield 'planned_f4_noguard',seed,epoch,epoch_path(NOGUARD,seed,'planned_f4',epoch)


def trace_group(directory,step,plan,current):
    # History records preserve the first-seen prompt order from each saved
    # rollout file, yielding the actual32-prompt step membership.
    keys=[k for k,v in current.items() if v['step']==step]
    assert len(keys)==32
    token_lengths=plan['prompt_token_lengths_by_source_idx']
    # The sorted parquet is in rank order and carries the original source IDs
    # only in the plan. Recover canonical prompt text without retokenization.
    import pandas as pd
    train=pd.read_parquet(directory/'oracle/length_sorted_train.parquet')
    by_source={}
    for rank,source_ids in plan['rank_to_source_idx'].items():
        dataset_ids=plan['rank_to_dataset_item_idx'][rank]
        for dataset_id,source_id in zip(dataset_ids,source_ids):
            prompt=train.iloc[int(dataset_id)]['prompt']
            if hasattr(prompt,'tolist'):prompt=prompt.tolist()
            if len(prompt)!=1 or prompt[0]['role']!='user':raise ValueError('Unexpected prompt schema')
            by_source[int(source_id)]=prompt_key(prompt[0]['content'])
    assert set(by_source.values())==set(keys)
    cap=int(plan['tail_guard_response_cap'])
    group=[]
    for index,key in sorted(by_source.items()):
        # Replay the realized capped response-length model. The deployment
        # history's first padding EOS is not actual work and is removed here.
        lengths=tuple(float(cap if cap<16384 and n==cap+1 else n) for n in current[key]['lengths'])
        if any(n>cap for n in lengths):raise ValueError('Length exceeds audited response cap')
        stat=planner._stats_from_lengths(lengths,predicted_tail=max(lengths))
        group.append(replace(stat,source_idx=index,prompt_token_length=int(token_lengths[str(index)])))
    return group


def result_for_plan(plan):
    loads=sorted(plan.rank_loads.values());tail=max(loads)
    stages={};release=0.
    for floor,quota,multiplicity in ((8,8,8),(4,12,4),(2,14,2)):
        if floor>=plan.selected_floor and plan.feasible:
            threshold=loads[quota-1]
            area=multiplicity*max(0.,tail-threshold)
            stages[str(floor)]=dict(completion_threshold=threshold,release_area=area)
            release+=area
    return dict(feasible=bool(plan.feasible),selected_floor=plan.selected_floor,
        release_area=release,first_effective_exit=next((x['completion_threshold'] for x in stages.values() if x['release_area']>0),None),
        stages=stages,tail=tail,objective=plan.rank_matching_objective,
        matching={str(k):v for k,v in plan.rank_to_prompt_indices.items()})


def replay_one(case):
    policy,seed,epoch,directory,step=case
    current=history(directory)
    plan=json.loads((directory/'oracle/length_sorted_rank_plan.json').read_text())[step-1]
    group=trace_group(directory,step,plan,current)
    result=dict(policy=policy,seed=seed,epoch=epoch,step=step,methods={},
        cap=int(plan['tail_guard_response_cap']),input_censored_at_cap=sum(max(s.lengths)>=plan['tail_guard_response_cap'] for s in group),
        input_sha256=hashlib.sha256(json.dumps([(s.source_idx,s.lengths,s.prompt_token_length) for s in group]).encode()).hexdigest())
    statuses=[]
    real_milp=planner.milp
    def audited_milp(*args,**kwargs):
        answer=real_milp(*args,**kwargs)
        statuses.append(dict(status=int(answer.status),success=bool(answer.success),message=answer.message))
        return answer
    planner.milp=audited_milp
    try:
        for name,matching,fixed in (('quota','release_area',None),('minskew','min_skew',None),('stepwise_f4','contiguous',4)):
            statuses.clear();start=time.perf_counter()
            try:
                p=planner._solve_one_batch(group,max_rank_peak_tokens=CAPS[16],floor_kv_caps=CAPS,
                    adaptive_floor=True,min_adaptive_floor=2,kv_safe_fixed_floor=fixed,
                    rank_matching_policy=matching,active_peak_safety_factor=1.16,
                    max_response_len=result['cap'])
                row=result_for_plan(p)
                row['exception']=None
            except Exception as exc:
                row=dict(feasible=False,exception=f'{type(exc).__name__}: {exc}',release_area=None)
            row.update(cpu_seconds=time.perf_counter()-start,milp_calls=len(statuses),
                milp_timeouts=sum(s['status']==1 for s in statuses),
                milp_infeasible_probes=sum(s['status']==2 for s in statuses),milp_other_status=[s for s in statuses if s['status'] not in (0,1,2)])
            result['methods'][name]=row
    finally:
        planner.milp=real_milp
    valid={k:v for k,v in result['methods'].items() if v['feasible'] and v['release_area'] is not None}
    top=max((v['release_area'] for v in valid.values()),default=None)
    result['winners']=[k for k,v in valid.items() if math.isclose(v['release_area'],top,abs_tol=1e-6)]
    a,b=result['methods']['quota'],result['methods']['minskew']
    result['quota_gain_percent']=(100*(a['release_area']/b['release_area']-1)
        if a['feasible'] and b['feasible'] and b['release_area']>0 else None)
    result['quota_gain_rank_tokens']=(a['release_area']-b['release_area']
        if a['feasible'] and b['feasible'] else None)
    return result


def analyze_replay(workers):
    from concurrent.futures import ProcessPoolExecutor,as_completed
    paths=list(ordinary_cases())
    cases=[(*case,step) for case in paths for step in range(1,6)]
    directory=HERE/'replay_records';directory.mkdir(exist_ok=True)
    pending=[];results=[]
    for case in cases:
        policy,seed,epoch,_,step=case
        output=directory/f'{policy}_seed{seed}_epoch{epoch}_step{step}.json'
        if output.exists():
            results.append(json.loads(output.read_text()))
        else:pending.append((case,output))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(replay_one,case):output for case,output in pending}
        for future in as_completed(futures):
            result=future.result();save(futures[future],result);results.append(result)
            print(f'replay completed {len(results)}/{len(cases)} {futures[future].name}',flush=True)
    results.sort(key=lambda r:(r['policy'],r['seed'],r['epoch'],r['step']))
    summary={name:dict(first_including_ties=sum(name in r['winners'] for r in results),
        first_sole=sum(r['winners']==[name] for r in results),
        infeasible=sum(not r['methods'][name]['feasible'] for r in results),
        exceptions=sum(r['methods'][name]['exception'] is not None for r in results),
        milp_timeouts=sum(r['methods'][name]['milp_timeouts'] for r in results),
        fallbacks=sum('fallback' in r['methods'][name].get('objective','') or
            r['methods'][name].get('selected_floor')==16 for r in results),
        cpu_seconds=distribution([r['methods'][name]['cpu_seconds'] for r in results]))
        for name in ('quota','minskew','stepwise_f4')}
    report=dict(status='COMPLETE_OFFLINE_NO_NPU',records=len(results),methods=summary,
        quota_gain_percent=distribution([r['quota_gain_percent'] for r in results if r['quota_gain_percent'] is not None]),
        quota_gain_rank_tokens=distribution([r['quota_gain_rank_tokens'] for r in results if r['quota_gain_rank_tokens'] is not None]),
        zero_release_comparisons=sum(r['methods']['minskew']['release_area']==0 for r in results),
        floor_kv_caps=CAPS,active_peak_safety_factor=1.16,
        scope='Hindsight replay of the same observed capped lengths within each existing32-prompt step. No future lengths are supplied to the production system. Natural residency budgets shared across all three algorithms.',
        stepwise_protocol='Adjacent pairs in length order, F4 when feasible, otherwise Full16 under the existing fixed-floor solver. Not an optimized quota-aware Fixed-F4 arm.',
        metric='Modeled rank-token release only, not response throughput, seconds, or physically free HBM',
        planner_sha256=sha(REPO/'tools/build_mode1_length_sorted_e2e_plan.py'),
        sources=[dict(path=str(d/'offline_planning_history.json'),sha256=sha(d/'offline_planning_history.json')) for _,_,_,d in paths])
    save(HERE/'ordinary_replay.json',report)
    return report


def markdown(prediction,replay):
    lines=['# v0.14 targeted offline evidence','',
        'No new NPU run. Original archives and the common epoch0 are read-only.','',
        prediction['initial_history_backend'],'',
        'There are160 unique prompts and960 prompt-epoch observations. These are not960 independent prompts.','',
        '## History prediction','',
        '| Seed | Transition | Uncensored pairs | Underestimated | Exact bucket | Tail gap |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for e in prediction['epochs']:
        lines.append(f"| {e['seed']} | {e['transition']} | {e['uncensored_both']} | {100*e['underestimation_fraction']:.2f}% | {100*e['exact_bucket_hit']:.2f}% | {e['predicted_order_tail_gap_percent']:.2f}% |")
    lines += ['',prediction['censoring'],'',
        'Bucket hit and tail gaps describe all observed capped lengths. Error ratios exclude global-limit censoring in both epochs. Tail gaps are token-length proxies, not wall-time speedups.']
    if replay:
        lines += ['', '## Ordinary workload replay','',
            f"Audited records {replay['records']}. All algorithms share prompt membership, response lengths, cap, floor options, and Natural KV budgets.",'',
            '| Method | First including ties | Sole first | Infeasible | Exceptions | Solver timeouts |',
            '| --- | ---: | ---: | ---: | ---: | ---: |']
        for name,row in replay['methods'].items():
            lines.append(f"| {name} | {row['first_including_ties']} | {row['first_sole']} | {row['infeasible']} | {row['exceptions']} | {row['milp_timeouts']} |")
        lines += ['',replay['scope'],'',replay['metric'],'',replay['stepwise_protocol']]
    (HERE/'OFFLINE_RESULTS.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prediction','replay','all'])
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    prediction=analyze_prediction() if args.action in ('prediction','all') else json.loads((HERE/'prediction.json').read_text())
    replay=analyze_replay(args.workers) if args.action in ('replay','all') else None
    markdown(prediction,replay)


if __name__=='__main__':main()
