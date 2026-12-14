#!/usr/bin/env python3
"""Finish the remaining workload pairs, then shared resource diagnostics."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
sys.path.insert(0,str(REPO/'analysis_eval/v014_evidence_supplement_20261115'))
from run_correctness import ROOT as PREVIOUS,launch,save
from run_sensitivity import arm_launch as sensitivity_launch,execute as sensitivity_execute
from device_sampler import Sampler

ROOT=Path('/data/adafloor_graph_results/v014_orange_completion_20261117')


def profile_launch(name):
    policy='planned_f4' if name=='planned_f4' else 'natural_f2'
    if name=='vanilla':
        _,env,command=sensitivity_launch(PREVIOUS,'center','vanilla')
    else:
        _,env,command=launch(PREVIOUS,policy,False)
        env.pop('ADAFLOOR_FROZEN_INPUTS_DIR',None)
        env['ADAFLOOR_PREBUILT_PLAN_DIR']=str(PREVIOUS/'inputs'/policy)
        command=[arg.split('=',1)[0]+'='+{'actor_rollout_ref.rollout.temperature':'0.9',
            'actor_rollout_ref.rollout.top_p':'0.9','actor_rollout_ref.rollout.top_k':'50'}[arg.split('=',1)[0]]
            if arg.split('=',1)[0] in ('actor_rollout_ref.rollout.temperature','actor_rollout_ref.rollout.top_p','actor_rollout_ref.rollout.top_k') else arg for arg in command]
    out=ROOT/'profiles'/name
    env.update({key:str(value) for key,value in dict(OUTPUT_ROOT=out,OUTPUT_SUBDIR='epoch_001',
        RECORD_DIR=out/'epoch_001',LOG_DIR=out/'epoch_001/logs',PLAN_DIR=out/'epoch_001/oracle',
        TRAINER_TOTAL_TRAINING_STEPS=1 if name=='vanilla' else 5,TRAINER_TOTAL_EPOCHS=1,
        VLLM_ROLLOUT_RESOURCE_PROFILE=1,VLLM_ROLLOUT_STAGE_DEBUG=1,VLLM_ROLLOUT_STAGE_TIMING=1,
        VLLM_ROLLOUT_PHASE_MEMORY_LOG=0,VLLM_ROLLOUT_MEMORY_OWNERSHIP_LOG=0,
        VLLM_ASCEND_BOUNDARY_SHADOW=0,VLLM_ROLLOUT_WEIGHT_VALUE_AUDIT=0,
        VLLM_ROLLOUT_VERIFY_WEIGHT_COVERAGE=0,VERL_PAIRED_REQUEST_SAMPLING_SEEDS=0,
        VERL_LOGGING_LEVEL='INFO',VLLM_ASCEND_RUNTIME_PROGRESS_INTERVAL=64,
        RAY_TMPDIR=f'/tmp/or17_{os.getpid()}').items()})
    return out,env,command


def run_profile(name):
    out,env,command=profile_launch(name)
    if (out/'exit.json').exists():
        if json.loads((out/'exit.json').read_text())['exit_code']!=0:
            raise RuntimeError(f'Previous failed profile retained at{out}')
    else:
        if (out/'launch.json').exists():raise RuntimeError(f'Existing live profile at{out}')
        out.mkdir(parents=True,exist_ok=True)
        save(out/'launch.json',dict(method=name,command=command,
            diagnostic_only=True,sampling_protocol='Production sampling, frozen common epoch0',
            env={k:v for k,v in env.items() if k.startswith(('ADAFLOOR_','VLLM_','VERL_','TRAIN','PLAN','ROLLOUT','TASK_','MAX_','ACTOR_','OUTPUT','SAVE_'))}))
        save(ROOT/'STATUS.json',dict(status='RUNNING',kind='resource_profile',method=name,time=time.time()))
        sampler=Sampler(out/'device_samples');sampler.start()
        try:
            with (out/'driver.log').open('x') as log:
                child=subprocess.Popen(command,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                save(out/'pid.json',dict(pid=child.pid,time=time.time()));rc=child.wait()
        finally:sampler.finish()
        save(out/'exit.json',dict(exit_code=rc,time=time.time()))
        if rc:raise RuntimeError(f'Resource profile{name} failed with{rc}')
    from analyze_profiles import analyze
    save(out/'RESULT.json',analyze(out))


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    save(ROOT/'PROTOCOL.json',dict(workload_pairs='n8,8K,batch16 frozen five-step pairs, original center reused',
        profiling=dict(vanilla_steps=1,natural_steps=5,planned_steps=5,ranks=16,
            sleep2=True,full_decode=True,TQ=1,diagnostic_not_production_performance=True,
            KV='Allocation/touch high-water count of live block-pool blocks',
            workspace='Unique persistent Attention graph workspace storage bytes, opaque vendor allocations not separately attributed',
            monitoring='Timestamped passive AICore/HBM and HCCS endpoint samples'),
        expert_mechanisms='Protocol choice requested. Never substitute microkernel timings for full rollout timings.',
        budgets='Natural131072/280576/349952/380800, existing Planned family budgets unchanged'))
    try:
        files=[PREVIOUS/'sensitivity'/point/method/'RESULT.json'
            for point in ('n8','8k','batch16') for method in ('vanilla','natural_f2')]
        while not all(p.exists() for p in files):
            for p in files:
                ex=p.parent/'exit.json'
                if ex.exists() and json.loads(ex.read_text())['exit_code']!=0:
                    raise RuntimeError(f'Workload arm failed{p.parent}; profiles were not launched')
            save(ROOT/'STATUS.json',dict(status='WAITING_FOR_N8_8K_BATCH16_COMPLETION',time=time.time()))
            time.sleep(20)
        for name in ('vanilla','natural_f2','planned_f4'):run_profile(name)
        save(ROOT/'STATUS.json',dict(status='WORKLOAD_AND_RESOURCE_PROFILES_COMPLETE',
            expert_mechanism_status='Awaiting chosen protocol and implementation',time=time.time()))
    except Exception as exc:
        save(ROOT/'STATUS.json',dict(status='STOPPED_AT_RUNTIME_OR_AUDIT_ERROR',error=f'{type(exc).__name__}: {exc}',time=time.time()))
        raise


if __name__=='__main__':main()
