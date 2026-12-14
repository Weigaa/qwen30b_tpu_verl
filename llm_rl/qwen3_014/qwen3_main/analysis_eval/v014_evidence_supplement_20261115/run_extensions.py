#!/usr/bin/env python3
"""Minimal prediction-error and lifecycle arms, gated by main-MoE correctness."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from run_correctness import HERE,REPO,ROOT,INITIAL,CHECKPOINT,launch,save
sys.path.insert(0,str(REPO/'tools'))
from frozen_graph_inputs import FILES,verify
from forecast_perturbation import MODES


def make_manifest(directory,steps=5):
    files={n:hashlib.sha256((directory/n).read_bytes()).hexdigest() for n in FILES}
    manifest=dict(files=files,steps=steps,prompts=160,batch_size=32,rollout_n=16,seed=0,
        common_epoch0=str(INITIAL.parent),workload='Prepared inputs only. Sampling and actor-update protocol is defined by the arm launch manifest.')
    manifest['bundle_id']=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    save(directory/'manifest.json',manifest)
    verify(directory)


def prepare(root):
    for mode in MODES:
        output=root/'prediction_inputs'/mode
        if (output/'manifest.json').exists():verify(output);continue
        output.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ,ADAFLOOR_FORECAST_PERTURBATION=mode,
            OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        command=[sys.executable,str(REPO/'tools/build_mode1_length_sorted_e2e_plan.py'),
            '--baseline-dir',str(INITIAL),'--require-compact-history',
            '--train-file','/data/deepscaler/train.parquet',
            '--tokenizer-path','/data/Qwen3-30B-A3B','--require-prompt-token-lengths',
            '--output-train',str(output/FILES[0]),'--output-plan',str(output/FILES[1]),
            '--output-summary',str(output/FILES[2]),'--output-oracle',str(output/FILES[3]),
            '--steps','5','--batch-size','32','--responses-per-prompt','16',
            '--aclgraph-bucket-count','8','--dataset-fraction','0.005',
            '--max-samples','160','--length-ema-decay','0.3',
            '--adaptive-floor','--min-adaptive-floor','2',
            '--floor-kv-caps','2:131072,4:280576,8:349952,16:380800',
            '--max-rank-peak-tokens','380800','--active-peak-safety-factor','1.16',
            '--max-response-len','16384','--rank-matching-policy','release_area',
            '--tail-guard-default-ratio','1.20','--tail-guard-ratio-quantile','0.95',
            '--tail-guard-ratio-window','3','--tail-guard-min-cap','4096',
            '--tail-guard-round-to','512','--max-cross-step-repair-swaps','8',
            '--repair-candidate-limit','8','--timing-output',str(output/'planner_timing.json')]
        save(output/'planner_launch.json',dict(command=command,mode=mode,
            calibrated_guard_ratio=1.2,perturbs_scheduling_and_kv=True))
        with (output/'planner.log').open('w') as log:
            rc=subprocess.call(command,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
        if rc:raise RuntimeError(f'Prediction plan {mode} failed with exit{rc}')
        if mode!='normal':
            audit=json.loads(Path(str(output/FILES[1])+'.forecast_perturbation.json').read_text())
            if audit['guard_ratio']!=1.2:raise RuntimeError('Perturbation changed the frozen guard calibration')
        make_manifest(output)
    # A single process repeats the160-prompt dataset for a second epoch. Its
    # global steps6..10 use the same input memberships/caps as1..5, not a new
    # independent five-step process. This isolates repeated-state memory use.
    target=root/'memory_inputs/natural_f2'
    if not (target/'manifest.json').exists():
        target.mkdir(parents=True,exist_ok=True)
        source=root/'inputs/natural_f2'
        for name in FILES:shutil.copyfile(source/name,target/name)
        for filename in FILES[1:3]:
            original=json.loads((target/filename).read_text())
            later=json.loads(json.dumps(original))
            for row in later:row['step']+=5
            save(target/filename,original+later)
        make_manifest(target,steps=10)
    verify(target)
    save(root/'extension_protocol.json',dict(
        prediction=dict(modes=list(MODES),seed=0,steps_per_arm=5,frozen_actor=True,
            requests_per_arm=2560,production_sampling=True,paired_request_seeds=False,
            guard_calibration='Common unmodified epoch0, ratio1.2 held fixed',
            perturbation_fields=['prompt-tail estimate','response profile for KV admission']),
        memory=dict(natural_steps=10,planned_steps=5,all_ranks=16,
            real_actor_updates=True,sleep_level=2,lifecycle=1,KV_first=True,
            fixed_history_diagnostic=True,not_production_performance_points=True),
        sensitivities='Deferred until core correctness and robustness complete. No automatic full matrix.'))


def arm_launch(root,kind,name):
    policy='planned_f4' if name=='planned_f4' else 'natural_f2'
    out,env,command=launch(root,policy,False)
    out=root/kind/name
    if kind=='prediction':
        bundle=root/'prediction_inputs'/name
        settings=dict(TRAINER_TOTAL_EPOCHS=1,TRAINER_TOTAL_TRAINING_STEPS=5,
            PLAN_STEPS=5,VLLM_ROLLOUT_DEBUG_GENERATE_ONLY=1,
            VLLM_ASCEND_BOUNDARY_SHADOW=0,VLLM_ROLLOUT_WEIGHT_VALUE_AUDIT=0,
            VLLM_ROLLOUT_VERIFY_WEIGHT_COVERAGE=0,VLLM_ROLLOUT_PHASE_MEMORY_LOG=0,
            VLLM_ROLLOUT_MEMORY_OWNERSHIP_LOG=0,VLLM_ROLLOUT_STAGE_TIMING=0,
            VERL_LOGGING_LEVEL='WARN',ACTOR_USE_KL_LOSS='False')
        learning_rate='0'
    elif kind=='memory':
        bundle=root/'memory_inputs/natural_f2' if policy=='natural_f2' else root/'inputs/planned_f4'
        settings=dict(TRAINER_TOTAL_EPOCHS=2 if policy=='natural_f2' else 1,
            TRAINER_TOTAL_TRAINING_STEPS=10 if policy=='natural_f2' else 5,
            PLAN_STEPS=10 if policy=='natural_f2' else 5,
            VLLM_ROLLOUT_DEBUG_GENERATE_ONLY=0,VLLM_ASCEND_BOUNDARY_SHADOW=1,
            VLLM_ROLLOUT_WEIGHT_VALUE_AUDIT=1,VLLM_ROLLOUT_VERIFY_WEIGHT_COVERAGE=1,
            VLLM_ROLLOUT_PHASE_MEMORY_LOG=1,VLLM_ROLLOUT_MEMORY_OWNERSHIP_LOG=1,
            VLLM_ROLLOUT_MEMORY_AUDIT_RANKS='all',VLLM_ROLLOUT_STAGE_TIMING=1,
            VERL_LOGGING_LEVEL='INFO',ACTOR_USE_KL_LOSS='True')
        learning_rate='1e-6'
    else:raise ValueError(kind)
    env.pop('ADAFLOOR_FROZEN_INPUTS_DIR',None)
    settings.update(OUTPUT_ROOT=out,OUTPUT_SUBDIR='epoch_001',LOG_DIR=out/'epoch_001/logs',
        PLAN_DIR=out/'epoch_001/oracle',ADAFLOOR_PREBUILT_PLAN_DIR=bundle,
        VERL_PAIRED_REQUEST_SAMPLING_SEEDS=0,RAY_TMPDIR=f'/tmp/ex14_{os.getpid()}',
        ADAFLOOR_FORECAST_PERTURBATION='normal',SAVE_CKPT_ENABLE=0,
        VLLM_ASCEND_MODE1_PARITY_MAX_KV_TOKENS_FLOOR8=349952)
    env.update({k:str(v) for k,v in settings.items()})
    replacements={'actor_rollout_ref.actor.optim.lr':learning_rate,
        'actor_rollout_ref.rollout.temperature':'0.9',
        'actor_rollout_ref.rollout.top_p':'0.9','actor_rollout_ref.rollout.top_k':'50'}
    command=[arg.split('=',1)[0]+'='+replacements[arg.split('=',1)[0]]
        if arg.split('=',1)[0] in replacements else arg for arg in command]
    return out,env,command


def execute(root,kind,name):
    out,env,command=arm_launch(root,kind,name)
    if (out/'exit.json').exists():
        if json.loads((out/'exit.json').read_text())['exit_code']!=0:
            raise RuntimeError(f'Failed attempt retained at {out}')
        # An exit0 marker alone is not an audited result, e.g. after an
        # interrupted offline audit. Resume must recheck saved evidence.
        from analyze_extensions import analyze_arm
        save(out/'RESULT.json',analyze_arm(out,kind,name))
        return
    if (out/'launch.json').exists():raise RuntimeError(f'Existing live launch retained at {out}')
    out.mkdir(parents=True,exist_ok=True)
    public_env={k:v for k,v in env.items() if k.startswith(('ADAFLOOR_','VLLM_','VERL_',
        'TRAIN','PLAN','TASK_','ROLLOUT','ACTOR_','OUTPUT','SAVE_'))}
    save(out/'launch.json',dict(command=command,env=public_env,kind=kind,method=name,
        main_runtime_sha256=hashlib.sha256((REPO/'vllm_ascend/worker/model_runner_v1.py').read_bytes()).hexdigest()))
    save(root/'EXTENSION_STATUS.json',dict(status='RUNNING',kind=kind,method=name,time=time.time()))
    with (out/'driver.log').open('x') as log:
        child=subprocess.Popen(command,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        save(out/'pid.json',dict(pid=child.pid,time=time.time()))
        rc=child.wait()
    save(out/'exit.json',dict(exit_code=rc,time=time.time()))
    if rc:raise RuntimeError(f'Child {kind}/{name} failed with exit{rc}')
    from analyze_extensions import analyze_arm
    save(out/'RESULT.json',analyze_arm(out,kind,name))
    from analyze_overheads import analyze
    analyze(root)


def await_correctness(root):
    from analyze_correctness import analyze
    expected=[root/'correctness'/(p+suffix)/'exit.json'
        for p in ('natural_f2','planned_f4') for suffix in ('_reference','')]
    while not all(p.exists() for p in expected):
        if any(p.exists() and json.loads(p.read_text())['exit_code']!=0 for p in expected):
            raise RuntimeError('Correctness arm failed. No robustness/memory arms started.')
        save(root/'EXTENSION_STATUS.json',dict(status='WAITING_FOR_CORRECTNESS',time=time.time()))
        time.sleep(20)
    report=analyze(root)
    if report['status']=='TOKEN_PARITY_MISMATCH':raise RuntimeError('Main MoE token parity failed')
    if report['status']!='PASS':
        raise RuntimeError(f'Unrecognized correctness status{report["status"]}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','dry-run','run'])
    parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args();root=args.root.resolve()
    if args.action=='prepare':prepare(root);return
    if args.action=='dry-run':
        for kind,names in (('prediction',MODES),('memory',('natural_f2','planned_f4'))):
            for name in names:
                out,env,cmd=arm_launch(root,kind,name)
                print(json.dumps(dict(output=str(out),command=cmd,paired_seeds=env['VERL_PAIRED_REQUEST_SAMPLING_SEEDS'],
                    frozen=env['VLLM_ROLLOUT_DEBUG_GENERATE_ONLY'],memory_ranks=env['VLLM_ROLLOUT_MEMORY_AUDIT_RANKS'])))
        return
    try:
        await_correctness(root)
        prepare(root)
        for name in MODES:execute(root,'prediction',name)
        for name in ('natural_f2','planned_f4'):execute(root,'memory',name)
        save(root/'EXTENSION_STATUS.json',dict(status='COMPLETE_AUDITED',time=time.time()))
    except Exception as exc:
        save(root/'EXTENSION_STATUS.json',dict(status='STOPPED_AT_GATE_OR_RUNTIME_FAILURE',error=f'{type(exc).__name__}: {exc}',time=time.time()))
        raise


if __name__=='__main__':main()
