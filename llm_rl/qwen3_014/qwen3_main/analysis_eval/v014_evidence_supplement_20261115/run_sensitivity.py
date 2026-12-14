#!/usr/bin/env python3
"""Minimum frozen sensitivity pairs. No batch16 or additional method matrix."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from run_correctness import ROOT,REPO,INITIAL,save
from run_extensions import arm_launch as base_launch,make_manifest
from frozen_graph_inputs import FILES,verify

POINTS={'center':(16,16384),'n8':(8,16384),'8k':(16,8192),'batch16':(16,16384)}


def replace_values(command,replacements):
    result=[];used=set();index=0
    while index<len(command):
        value=command[index]
        if value in replacements:
            result.extend((value,str(replacements[value])));used.add(value);index+=2
        else:result.append(value);index+=1
    if set(replacements)!=used:raise ValueError(f'Unknown planner option{set(replacements)-used}')
    return result


def prepare(root):
    base=json.loads((root/'prediction_inputs/normal/planner_launch.json').read_text())['command']
    baseline_cohort=None
    for point,(n,cap) in POINTS.items():
        batch=16 if point=='batch16' else 32
        plan=root/'prediction_inputs/normal' if point=='center' else root/'sensitivity_inputs'/point
        if point!='center' and not (plan/'manifest.json').exists():
            plan.mkdir(parents=True,exist_ok=True)
            replacements={'--responses-per-prompt':n,'--max-response-len':cap,
                '--batch-size':batch,'--max-samples':5*batch,
                '--timing-output':plan/'planner_timing.json',
                **{key:plan/name for key,name in zip(
                    ('--output-train','--output-plan','--output-summary','--output-oracle'),FILES)}}
            command=replace_values(base,replacements)
            save(plan/'planner_launch.json',dict(command=command,n=n,max_response_length=cap))
            with (plan/'planner.log').open('w') as output:
                rc=subprocess.call(command,cwd=REPO,env=dict(os.environ,
                    ADAFLOOR_FORECAST_PERTURBATION='normal',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),
                    stdout=output,stderr=subprocess.STDOUT)
            if rc:raise RuntimeError(f'Sensitivity planner{point} failed with{rc}')
            make_manifest(plan)
            manifest=json.loads((plan/'manifest.json').read_text())
            manifest.update(rollout_n=n,max_response_length=cap,batch_size=batch,prompts=5*batch)
            save(plan/'manifest.json',manifest)
        verify(plan)
        output=root/'sensitivity_inputs'/point/'vanilla_buckets.json'
        if not output.exists():
            command=[sys.executable,str(REPO/'tools/build_vanilla_aclgraph_bucket_plan.py'),
                '--baseline-dir',str(INITIAL),'--train-file','/data/deepscaler/train.parquet',
                '--output',str(output),'--steps','5','--batch-size',str(batch),
                '--responses-per-prompt',str(n),'--bucket-count','8','--length-ema-decay','0.3',
                '--dataset-fraction','0.005','--response-cap',str(cap)]
            output.parent.mkdir(parents=True,exist_ok=True)
            with (output.parent/'vanilla_bucket_planner.log').open('w') as log:
                rc=subprocess.call(command,cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
            if rc:raise RuntimeError(f'Vanilla bucket planning{point} failed with{rc}')
        rows=json.loads((plan/FILES[1]).read_text());buckets=json.loads(output.read_text())
        cohort={i for row in rows for pair in row['rank_to_source_idx'].values() for i in pair}
        vanilla={i for row in buckets for pair in row['rank_to_source_idx'].values() for i in pair}
        if len(cohort)!=5*batch or cohort!=vanilla:raise RuntimeError('Sensitivity prompt cohorts differ')
        if baseline_cohort is not None and ((batch==32 and cohort!=baseline_cohort) or (batch==16 and not cohort.issubset(baseline_cohort))):
            raise RuntimeError('Parameter point changed the prespecified prompt cohort')
        if batch==32:baseline_cohort=cohort
        if any(len(row['aclgraph_capture_sizes'])!=8 or max(row['aclgraph_capture_sizes'])!=batch*n//16 for row in rows+buckets):
            raise RuntimeError('Graph buckets do not match the real per-rank response count')
    save(root/'sensitivity_protocol.json',dict(seed=0,frozen_actor=True,steps=5,
        prompts=160,points=POINTS,methods=['vanilla','natural_f2'],batch=32,ranks=16,
        production_sampling=True,common_updated_checkpoint=True,
        center_natural_reused_from='prediction/normal',new_npu_steps=35,
        tailguard='Ada-N2 retains history-based guard. Vanilla retains its global cap without TailGuard.',
        baseline='Original full16 mode0 launcher, random/source prompt order and no elastic grouping',
        hardware_execution_requires_core_audits=True,batch16='Five steps of the first80 common prompts, one real prompt/rank on16 ranks. No dummy prompts or rank-count substitution.'))


def arm_launch(root,point,method):
    n,cap=POINTS[point]
    batch=16 if point=='batch16' else 32
    _,env,command=base_launch(root,'prediction','normal')
    output=root/'sensitivity'/point/method
    plan=root/'prediction_inputs/normal' if point=='center' else root/'sensitivity_inputs'/point
    settings=dict(OUTPUT_ROOT=output,OUTPUT_SUBDIR='epoch_001',LOG_DIR=output/'epoch_001/logs',
        RECORD_DIR=output/'epoch_001',PLAN_DIR=output/'epoch_001/oracle',
        ROLLOUT_N=n,MAX_RESPONSE_LENGTH=cap,MAX_RESPONSE_LEN=cap,
        ROLLOUT_MAX_NUM_BATCHED_TOKENS=cap+1024,TRAIN_BATCH_SIZE=batch,
        VLLM_ROLLOUT_CAP_AUDIT=1,RAY_TMPDIR=f'/tmp/sens14_{os.getpid()}',
        ROLLOUT_ENFORCE_EAGER='False',VLLM_ASCEND_RUNTIME_PROGRESS_INTERVAL=0)
    if method=='natural_f2':settings['ADAFLOOR_PREBUILT_PLAN_DIR']=plan
    elif method=='vanilla':
        for key in ('ADAFLOOR_PREBUILT_PLAN_DIR','ADAFLOOR_FROZEN_INPUTS_DIR','ADAFLOOR_GRAPH_BASE_RUNNER'):
            env.pop(key,None)
        settings.update(TRAIN_FILE='/data/deepscaler/train.parquet',DATASET_FRACTION=0.005,
            DATA_SHUFFLE='False',MODE0_SAVE_ROLLOUT_ARTIFACTS=1,
            VLLM_ASCEND_ENABLE_ELASTIC_PARALLEL_SHRINK=0,VLLM_ASCEND_ELASTIC_EXECUTION_MODE=0,
            VLLM_ASCEND_SHRINK_AWARE_ENABLE=0,ROLLOUT_GPU_MEMORY_UTILIZATION=0.9,
            VLLM_ROLLOUT_SHRINK_AWARE_SHORT_STEP_CAP_ENABLE=0)
        command=['bash',str(REPO/'run_mode0_no_shrink_baseline.sh'),*command[2:]]
        command=[('++actor_rollout_ref.rollout.engine_kwargs.vllm.num_gpu_blocks_override=2975'
            if arg.startswith('++actor_rollout_ref.rollout.engine_kwargs.vllm.num_gpu_blocks_override=') else arg) for arg in command]
        command.extend(('actor_rollout_ref.rollout.cudagraph_mode=FULL_DECODE_ONLY',
            'actor_rollout_ref.rollout.cudagraph_capture_sizes=[32]',
            f'++actor_rollout_ref.rollout.aclgraph_bucket_plan_path={root}/sensitivity_inputs/{point}/vanilla_buckets.json',
            '++actor_rollout_ref.rollout.aclgraph_bucket_count=8'))
    else:raise ValueError(method)
    env.update({key:str(value) for key,value in settings.items()})
    if batch==16:command.append('actor_rollout_ref.actor.ppo_mini_batch_size=16')
    return output,env,command


def execute(root,point,method):
    output,env,command=arm_launch(root,point,method)
    if (output/'exit.json').exists():
        if json.loads((output/'exit.json').read_text())['exit_code']!=0:
            raise RuntimeError(f'Previous sensitivity failure retained at{output}')
    else:
        if (output/'launch.json').exists():raise RuntimeError(f'Existing live sensitivity launch at{output}')
        output.mkdir(parents=True,exist_ok=True)
        save(output/'launch.json',dict(command=command,method=method,point=point,
            env={key:value for key,value in env.items() if key.startswith(
                ('ADAFLOOR_','VLLM_','VERL_','ROLLOUT','TRAIN','PLAN','OUTPUT','SAVE_','TASK_','MAX_RESPONSE'))},
            model_runner_sha256=hashlib.sha256((REPO/'vllm_ascend/worker/model_runner_v1.py').read_bytes()).hexdigest()))
        save(root/'EXTENSION_STATUS.json',dict(status='RUNNING',kind='sensitivity',method=method,point=point,time=time.time()))
        with (output/'driver.log').open('x') as log:
            child=subprocess.Popen(command,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            save(output/'pid.json',dict(pid=child.pid,time=time.time()));rc=child.wait()
        save(output/'exit.json',dict(exit_code=rc,time=time.time()))
        if rc:raise RuntimeError(f'Sensitivity{point}/{method} exited{rc}')
    from analyze_extensions import analyze_arm
    save(output/'RESULT.json',analyze_arm(output,'sensitivity',method))
    from report_results import write
    write(root)


def run(root):
    if not (root/'CORE_AUDIT_PASS.json').exists():raise RuntimeError('Core result audit not yet complete')
    prepare(root)
    for point in POINTS:
        for method in ('vanilla','natural_f2'):
            if point=='center' and method=='natural_f2':continue
            execute(root,point,method)
    rows={}
    for point in POINTS:
        natural=root/'prediction/normal/RESULT.json' if point=='center' else root/'sensitivity'/point/'natural_f2/RESULT.json'
        baseline=json.loads((root/'sensitivity'/point/'vanilla/RESULT.json').read_text())
        ada=json.loads(natural.read_text())
        if baseline['prompt_cohort_sha256']!=ada['prompt_cohort_sha256']:
            raise RuntimeError('Generated sensitivity arms did not execute the same prompt identities')
        rows[point]=dict(vanilla=baseline,natural_f2=ada,Q_gain_percent=100*(ada['Q']/baseline['Q']-1),
            E_gain_percent_bounds=[100*(ada['E_bounds'][i]/baseline['E_bounds'][1-i]-1) for i in (0,1)])
    save(root/'SENSITIVITY_RESULT.json',dict(status='COMPLETE_AUDITED',points=rows,seed=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','dry-run','run'))
    args=parser.parse_args()
    if args.action=='prepare':prepare(ROOT)
    elif args.action=='run':run(ROOT)
    else:
        for point in POINTS:
            for method in ('vanilla','natural_f2'):
                output,env,command=arm_launch(ROOT,point,method)
                print(json.dumps(dict(output=str(output),command=command,n=env['ROLLOUT_N'],
                    cap=env['MAX_RESPONSE_LENGTH'],frozen=env['VLLM_ROLLOUT_DEBUG_GENERATE_ONLY'])))
