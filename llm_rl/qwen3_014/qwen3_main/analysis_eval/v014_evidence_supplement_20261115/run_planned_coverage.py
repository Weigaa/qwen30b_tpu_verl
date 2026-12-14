#!/usr/bin/env python3
"""One extra matched step per arm to exercise Planned-F4, not remeasure speed."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

from run_correctness import ROOT,REPO,FILES,launch,save
from frozen_graph_inputs import verify


def role_permutation(maxima):
    if set(maxima)!=set(range(16)):raise ValueError('Missing physical ranks')
    # Move whole two-prompt pairs, never split pairs or insert dummy requests.
    return {str(new):str(old) for new,old in
        enumerate(sorted(maxima,key=lambda rank:(maxima[rank],rank)))}


def permute_plan(plan,mapping):
    result=json.loads(json.dumps(plan))
    for name,value in plan.items():
        if name.startswith('rank_') and isinstance(value,dict) and set(value)==set(mapping):
            result[name]={new:value[old] for new,old in mapping.items()}
    result['coverage_diagnostic_role_permutation']=True
    # Original matching's release objective is not a valid result for this
    # constructed physical placement. Do not publish it as planner evidence.
    result['release_area']=None
    result['schedule_thresholds']=[]
    result['schedule_quotas']=[]
    return result


def prepare(root):
    target=root/'planned_coverage'
    source=root/'inputs/planned_f4'
    records=root/'correctness/planned_f4/epoch_001/rollout_data/1.jsonl'
    maxima=defaultdict(int)
    for line in records.read_text().splitlines():
        row=json.loads(line);rank=int(row['rollout_rank'])
        maxima[rank]=max(maxima[rank],int(row['vllm_raw_response_len']))
    mapping=role_permutation(maxima)
    for reference in (True,False):
        name='planned_f4'+('_reference' if reference else '')
        bundle=target/'inputs'/name
        if (bundle/'manifest.json').exists():verify(bundle);continue
        bundle.mkdir(parents=True,exist_ok=True)
        for filename in FILES:shutil.copyfile(source/filename,bundle/filename)
        for filename in FILES[1:3]:
            rows=json.loads((bundle/filename).read_text())
            rows[0]=permute_plan(rows[0],mapping)
            if reference:
                for row in rows:
                    row.update(selected_floor=16,shrink_stages=[16],
                        stage_survivor_ranks=[list(range(16))],
                        final_survivor_ranks=list(range(16)),intermediate_survivor_ranks=list(range(16)),
                        schedule_thresholds=[],schedule_quotas=[],release_area=0.,reference_no_shrink=True)
            save(bundle/filename,rows)
        manifest=json.loads((source/'manifest.json').read_text())
        manifest.update(source=str(source),executed_steps=1,
            workload='Controlled greedy correctness coverage only. Previously observed lengths select a permutation of whole prompt pairs into fixed physical roles. No production or speedup claim.')
        manifest['files']={filename:hashlib.sha256((bundle/filename).read_bytes()).hexdigest() for filename in FILES}
        manifest['bundle_id']=hashlib.sha256(json.dumps(manifest['files'],sort_keys=True).encode()).hexdigest()
        save(bundle/'manifest.json',manifest);verify(bundle)
    save(target/'protocol.json',dict(diagnostic_only=True,executed_steps_per_arm=1,
        seed=0,batch=32,n=16,common_updated_checkpoint=True,
        reference_same_prompt_rank_layout=True,raw_input_sha256=hashlib.sha256(records.read_bytes()).hexdigest(),
        new_rank_to_original_rank=mapping,original_rank_greedy_maxima=dict(maxima),
        unchanged=['weights','prompts','two-prompt pair membership','sampling cap5120','KV133120','K8 graph sizes','native sleep2','lifecycle1','FULL decode','TQ1'],
        changed='Physical placement of whole pairs for a dedicated F4 coverage test. Not planner or production performance evidence.'))
    return target


def run(root):
    target=prepare(root)
    for reference in (True,False):
        out,env,command=launch(target,'planned_f4',reference)
        if (out/'exit.json').exists():
            if json.loads((out/'exit.json').read_text())['exit_code']!=0:
                raise RuntimeError(f'Previous failed coverage attempt retained at{out}')
            continue
        if (out/'launch.json').exists():raise RuntimeError(f'Existing coverage launch retained at{out}')
        env['TRAINER_TOTAL_TRAINING_STEPS']='1'
        env['RAY_TMPDIR']=f'/tmp/cov14_{__import__("os").getpid()}'
        out.mkdir(parents=True,exist_ok=True)
        save(out/'launch.json',dict(command=command,env={key:value for key,value in env.items()
            if key.startswith(('ADAFLOOR_','VLLM_','VERL_','TRAIN','PLAN','OUTPUT','TASK_','ACTOR_','ROLLOUT','SAVE_'))},
            model_runner_sha256=hashlib.sha256((REPO/'vllm_ascend/worker/model_runner_v1.py').read_bytes()).hexdigest()))
        save(root/'COVERAGE_STATUS.json',dict(status='RUNNING',arm=out.name,time=time.time()))
        save(root/'EXTENSION_STATUS.json',dict(status='RUNNING',kind='correctness_coverage',
            method=out.name,time=time.time()))
        with (out/'driver.log').open('x') as log:
            child=subprocess.Popen(command,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            save(out/'pid.json',dict(pid=child.pid,time=time.time()));rc=child.wait()
        save(out/'exit.json',dict(exit_code=rc,time=time.time()))
        if rc:raise RuntimeError(f'Coverage child{out.name} exited{rc}')
    from analyze_correctness import analyze
    result=analyze(root)
    save(root/'COVERAGE_STATUS.json',dict(status=result['status'],time=time.time()))
    if result['status']=='TOKEN_PARITY_MISMATCH':raise RuntimeError('Coverage token mismatch')
    # Valid execution without target-floor coverage stays an explicit gap,
    # not a child-program failure. Independent validated N2 arms may proceed.
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','run'))
    parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args()
    if args.action=='prepare':prepare(args.root)
    else:run(args.root)
