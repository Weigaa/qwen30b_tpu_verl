#!/usr/bin/env python3
"""Twelve diagnostic steps, matching per-policy frozen prompt/rank layouts.

These arms are greedy, frozen, and instrumented. They are not performance
measurements. Native sleep2 and the real FULL graph path remain enabled.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
sys.path.insert(0,str(REPO/'tools'))
import frozen_graph_inputs
import run_mlsys_fig6 as suite

ROOT=Path('/data/adafloor_graph_results/v014_evidence_supplement_20261115')
INITIAL=suite.COMMON/'epoch_000_mode0_probe'
CHECKPOINT=INITIAL/'checkpoints/qwen3moe_for_eagle3/global_step_5'
SOURCES={
    'natural_f2':Path('/data/adafloor_graph_results/mlsys_n2_f8_349952_20261025T143000Z/primary/seed_0/natural_f2/fig6/epoch_001_mode1_natural/oracle'),
    'planned_f4':Path('/data/adafloor_graph_results/mlsys_fig6_v014_graph_calibrated_20261017T134200Z/seed_0/planned_f4/fig6/epoch_001_mode1_planned/oracle')}
FILES=list(frozen_graph_inputs.FILES)


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def prepare(root):
    import shutil
    for policy,source in SOURCES.items():
        bundle=root/'inputs'/policy
        if not bundle.exists():
            frozen_graph_inputs.create(source,bundle)
        frozen_graph_inputs.verify(bundle)
        reference=root/'inputs'/(policy+'_reference')
        if not reference.exists():
            reference.mkdir(parents=True)
            for name in FILES:
                shutil.copyfile(bundle/name,reference/name)
            for filename in ('length_sorted_rank_plan.json','length_sorted_rank_plan_summary.json'):
                plans=json.loads((reference/filename).read_text())
                for p in plans:
                    p.update(selected_floor=16,shrink_stages=[16],stage_survivor_ranks=[list(range(16))],
                        final_survivor_ranks=list(range(16)),intermediate_survivor_ranks=list(range(16)),
                        schedule_thresholds=[],schedule_quotas=[],release_area=0.,reference_no_shrink=True)
                save(reference/filename,plans)
            manifest=json.loads((bundle/'manifest.json').read_text())
            manifest.update(source=str(bundle),workload='Matched greedy frozen reference. Same prompt/rank layout, sampling cap and per-rank KV capacity. Only shrinking is disabled.')
            manifest['files']={n:hashlib.sha256((reference/n).read_bytes()).hexdigest() for n in FILES}
            manifest['bundle_id']=hashlib.sha256(json.dumps(manifest['files'],sort_keys=True).encode()).hexdigest()
            save(reference/'manifest.json',manifest)
        frozen_graph_inputs.verify(reference)
    save(root/'correctness_protocol.json',dict(
        actor_checkpoint=str(CHECKPOINT),checkpoint_is_previously_updated_common_epoch0=True,
        frozen=True,seed=0,steps=3,batch=32,n=16,cap=16384,
        backend='vLLM0.14.1, FULL decode, TQ1, native sleep2, lifecycle1, KV-first',
        same_updated_weights_each_arm=True,within_arm_policy_update=False,
        updated_weight_transition_verification='Pending separate common-updated-weight handoff. Loading an already-updated epoch0 does not establish change across steps.',
        methods=['natural_f2','planned_f4'],references='Separate references for differing original prompt/rank layouts',
        diagnostic_only=True,boundary_shadow='Two FULL/eager forwards at the start of each step and each actual topology, including idle dummy ranks',
        full16=380800,natural_floors={'2':131072,'4':280576,'8':349952,'16':380800},
        planned_floors={'4':133120,'8':235264,'16':380800},
        short_step_policy='Archived per-step TailGuard cap takes precedence over the legacy short-step fallback',
        paired_request_seeds=True,note='Both members of each correctness pair retain the frozen archived TailGuard caps. No re-planning and no actor divergence.'))


def launch(root,policy,reference=False):
    arm=policy+('_reference' if reference else '')
    env=suite.arm_env(root,0,policy)
    out=root/'correctness'/arm
    settings=dict(
        OUTPUT_ROOT=out,OUTPUT_SUBDIR='epoch_001',LOG_DIR=out/'epoch_001/logs',
        PLAN_DIR=out/'epoch_001/oracle',BASELINE_DIRS=INITIAL,
        ADAFLOOR_FROZEN_INPUTS_DIR=root/'inputs'/arm,
        ADAFLOOR_FROZEN_INPUT_TOOL=REPO/'tools/frozen_graph_inputs.py',
        ADAFLOOR_GRAPH_BASE_RUNNER=REPO/('run_mode1_local_length_sorted_e2e_adaptive_floor2.sh' if policy=='natural_f2' else 'run_mode1_local_length_sorted_e2e_adaptive_floor4.sh'),
        TRAINER_TOTAL_EPOCHS=1,TRAINER_TOTAL_TRAINING_STEPS=3,PLAN_STEPS=5,
        TRAIN_BATCH_SIZE=32,ROLLOUT_N=16,MAX_RESPONSE_LENGTH=16384,
        MIN_ADAPTIVE_FLOOR=2 if policy=='natural_f2' else 4,
        VLLM_ASCEND_SHRINK_AWARE_TARGET_POLICY='natural' if policy=='natural_f2' else 'planned',
        VLLM_ASCEND_MODE1_PARITY_MAX_KV_TOKENS_FLOOR8=349952,
        VLLM_ROLLOUT_DEBUG_GENERATE_ONLY=1,VLLM_ROLLOUT_DEBUG_PERSIST_GENERATION_ONLY=1,
        VLLM_ROLLOUT_DEBUG_GENERATION=1,VLLM_ASCEND_BOUNDARY_SHADOW=1,
        VLLM_ASCEND_BOUNDARY_SHADOW_CHECKS=2,VLLM_ASCEND_FULL_GRAPH_PARITY_STEPS=0,
        VLLM_ROLLOUT_VERIFY_WEIGHT_COVERAGE=1,VLLM_ROLLOUT_WEIGHT_VALUE_AUDIT=1,
        VLLM_ROLLOUT_MEMORY_OWNERSHIP_LOG=1,VLLM_ROLLOUT_MEMORY_AUDIT_RANKS='all',
        VLLM_ROLLOUT_PHASE_MEMORY_LOG=1,VLLM_ROLLOUT_STAGE_TIMING=1,
        VERL_RESET_TRAINER_PROGRESS_AFTER_RESUME=1,VERL_LOGGING_LEVEL='INFO',
        VLLM_ROLLOUT_SHRINK_AWARE_SHORT_STEP_CAP_ENABLE=1,
        VERL_PAIRED_REQUEST_SAMPLING_SEEDS=1,
        SAVE_CKPT_ENABLE=0,ACTOR_USE_KL_LOSS='False',
        HCCL_IF_BASE_PORT=12000,VERL_HCCL_IF_BASE_PORT_START=12000,
        MASTER_PORT=15000,VERL_MASTER_PORT_START=15000,
        RAY_TMPDIR=f'/tmp/sup14_{os.getpid()}',GIT_TRACK_RUN_LOGS=0)
    env.update({k:str(v) for k,v in settings.items()})
    command=['bash',str(REPO/'run_mode1_local_length_sorted_e2e_adaptive_floor4_aclgraph.sh'),
        'trainer.resume_mode=resume_path',f'trainer.resume_from_path={CHECKPOINT}',
        'trainer.save_freq=-1','trainer.test_freq=-1','trainer.val_before_train=False',
        'actor_rollout_ref.actor.optim.lr=0','actor_rollout_ref.rollout.seed=0',
        'actor_rollout_ref.rollout.temperature=0','actor_rollout_ref.rollout.top_p=1',
        'actor_rollout_ref.rollout.top_k=-1','actor_rollout_ref.rollout.ignore_eos=false',
        'actor_rollout_ref.actor.megatron.seed=42','actor_rollout_ref.ref.megatron.seed=42',
        '++data.seed=42','++actor_rollout_ref.rollout.engine_kwargs.vllm.num_gpu_blocks_override=810',
        '++actor_rollout_ref.actor.megatron.override_transformer_config.moe_shared_expert_overlap=False']
    return out,env,command


def run(root,only):
    plan=[(p,r) for p in ('natural_f2','planned_f4') for r in (True,False)]
    if only:plan=[(p,r) for p,r in plan if p+('_reference' if r else '')==only]
    for policy,reference in plan:
        out,env,command=launch(root,policy,reference)
        if (out/'exit.json').exists():
            status=json.loads((out/'exit.json').read_text())
            if status['exit_code']!=0:raise RuntimeError(f'Previous failed attempt retained at {out}')
            continue
        if (out/'launch.json').exists():raise RuntimeError(f'Existing launch retained at {out}')
        out.mkdir(parents=True,exist_ok=True)
        changes={k:v for k,v in env.items() if k.startswith(('VLLM_','ADAFLOOR_','VERL_','TASK_','TRAIN','PLAN','OUTPUT','SAVE_','ROLLOUT'))}
        sources=['vllm_ascend/worker/boundary_shadow.py','vllm_ascend/worker/model_runner_v1.py',
            'verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py','verl/trainer/ppo/ray_trainer.py',
            'verl/utils/npu_memory_audit.py','verl/workers/megatron_workers.py']
        save(out/'launch.json',dict(command=command,env=changes,
            runtime_source_sha256={n:suite.digest(REPO/n) for n in sources}))
        save(root/'STATUS.json',dict(stage='correctness',arm=out.name,status='RUNNING',time=time.time()))
        with (out/'driver.log').open('x') as log:
            child=subprocess.Popen(command,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            save(out/'pid.json',dict(pid=child.pid,time=time.time()))
            rc=child.wait()
        save(out/'exit.json',dict(exit_code=rc,time=time.time()))
        if rc:
            save(root/'STATUS.json',dict(stage='correctness',arm=out.name,status='FAILED',exit_code=rc))
            raise SystemExit(rc)
    save(root/'STATUS.json',dict(stage='correctness',status='RUNS_FINISHED_AUDIT_PENDING',time=time.time()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','dry-run','run'])
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--only',choices=['natural_f2_reference','natural_f2','planned_f4_reference','planned_f4'])
    args=parser.parse_args();root=args.root.resolve()
    if args.action=='prepare':prepare(root)
    elif args.action=='dry-run':
        for p in ('natural_f2','planned_f4'):
            for r in (True,False):
                out,env,cmd=launch(root,p,r);print(json.dumps(dict(arm=str(out),command=cmd,sleep_level=env['VLLM_ROLLOUT_SLEEP_LEVEL'],boundary_shadow=env['VLLM_ASCEND_BOUNDARY_SHADOW'])))
    else:
        prepare(root);run(root,args.only)


if __name__=='__main__':main()
