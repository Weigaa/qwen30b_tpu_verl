#!/usr/bin/env python3
"""One frozen common-epoch0, five-step DP2/EP8 capacity composition probe.

This isolates TLT-style worker-level reuse and AdaFloor's additional intra-EP
release in the SAME execution. No draft model, speculative decoder, training,
sidecar or new checkpoint. Natural generation and the common history are used.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('composition_suite', REPO/'tools/run_mlsys_fig6.py')
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)


def build_launch(root):
    root = Path(root).resolve()
    env = suite.arm_env(root, 0, 'natural_f2')
    values = dict(
        HIERARCHICAL_DP2_EP8=1, DP2_EP8_GROUPING='length_sorted', DP2_EP8_SEED=0,
        DP2_EP8_REUSE_PLAN=1, VLLM_DP_SIZE=8, ROLLOUT_DP_SIZE_OVERRIDE=8,
        VLLM_ASCEND_ELASTIC_LOCAL_GROUP_CREATION=1,
        OUTPUT_ROOT=root, OUTPUT_SUBDIR='epoch_001', LOG_DIR=root/'epoch_001/logs',
        PLAN_DIR=root/'plan', BASELINE_DIRS=suite.COMMON/'epoch_000_mode0_probe',
        OPT_TRAIN_FILE=root/'plan/train.parquet', OPT_RANK_PLAN=root/'plan/rank_plan.json',
        OPT_SUMMARY=root/'plan/summary.json', OPT_ORACLE=root/'plan/oracle.json',
        TRAINER_TOTAL_EPOCHS=1, TRAINER_TOTAL_TRAINING_STEPS=5,
        PLAN_STEPS=5, TRAIN_BATCH_SIZE=32, ROLLOUT_N=16,
        ADAFLOOR_GRAPH_BASE_RUNNER=REPO/'run_mode1_local_length_sorted_e2e_adaptive_floor2.sh',
        ADAFLOOR_GRAPH_CAPTURE_SIZES='[1,2,4,8,12,16,24,32]',
        VLLM_ASCEND_ACLGRAPH_BUCKET_COUNT=0,
        DP2_EP8_FLOOR_KV_CAPS='2:131072,4:280576,8:349952',
        VLLM_ASCEND_MODE1_PARITY_MAX_KV_TOKENS_FLOOR8=349952,
        VLLM_ASCEND_MODE1_PARITY_MAX_KV_TOKENS=349952,
        MAX_CROSS_STEP_REPAIR_SWAPS=16, REPAIR_CANDIDATE_LIMIT=16,
        VLLM_ROLLOUT_DEBUG_GENERATE_ONLY=1,
        VLLM_ROLLOUT_DEBUG_GENERATION=1,
        VERL_RESET_TRAINER_PROGRESS_AFTER_RESUME=1, SAVE_CKPT_ENABLE=0,
        ACTOR_USE_KL_LOSS='False',
        VERL_SIDECAR_ENABLE=0, GIT_TRACK_RUN_LOGS=0,
        VERL_PAIRED_REQUEST_SAMPLING_SEEDS=1,
        DYNAMIC_DISABLE_TAIL_GUARD=0,
        VLLM_ROLLOUT_SHRINK_AWARE_SHORT_STEP_CAP_ENABLE=1,
        VLLM_ROLLOUT_SHRINK_AWARE_SHORT_STEP_CAP_FLOORS='2,4,8',
        VLLM_ASCEND_MODE1_PARITY_FIXED_TOPOLOGY_REUSE=0,
        VLLM_ASCEND_MODE1_PARITY_PRECREATE_PLANNED_FLOOR_GROUPS=0,
        VLLM_ASCEND_MODE1_PARITY_CACHE_PLANNED_FLOOR_GROUPS=0,
        VLLM_ASCEND_MODE1_PARITY_PRECREATE_COMM_CACHE=0,
        VLLM_ASCEND_MODE1_PARITY_PRECREATE_DISPATCH_WARMUP=0,
        VLLM_ASCEND_MODE1_PARITY_CACHE_FLOOR_GROUPS=0,
        VLLM_ASCEND_MODE1_PARITY_KEEP_MC2_GROUP_CACHE=0,
        HCCL_IF_BASE_PORT=12000, VERL_HCCL_IF_BASE_PORT_START=12000,
        MASTER_PORT=15000, VERL_MASTER_PORT_START=15000,
        RAY_TMPDIR='/tmp/comp14_'+str(os.getpid()),
        VLLM_ASCEND_RUNTIME_PROGRESS_INTERVAL=256,
    )
    env.update({k:str(v) for k,v in values.items()})
    checkpoint = suite.COMMON/'epoch_000_mode0_probe/checkpoints/qwen3moe_for_eagle3/global_step_5'
    command = ['bash', str(REPO/'run_mode1_local_length_sorted_e2e_adaptive_floor4_aclgraph.sh'),
        'trainer.resume_mode=resume_path', f'trainer.resume_from_path={checkpoint}',
        'trainer.save_freq=-1', 'trainer.test_freq=-1', 'trainer.val_before_train=False',
        'actor_rollout_ref.rollout.seed=0', 'actor_rollout_ref.actor.optim.lr=0',
        'actor_rollout_ref.actor.megatron.seed=42', 'actor_rollout_ref.ref.megatron.seed=42',
        '++data.seed=42',
        '++actor_rollout_ref.actor.megatron.override_transformer_config.moe_shared_expert_overlap=False']
    return env, command


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action', choices=['dry-run','run'])
    parser.add_argument('--root', type=Path, default=Path('/data/adafloor_graph_results/mlsys_dp2_ep8_v014_20261104'))
    args=parser.parse_args();root=args.root.resolve()
    env,command=build_launch(root)
    plan=json.loads((root/'plan/summary.json').read_text())
    if len(plan['steps'])!=5 or plan['topology']!='external_dp2_ep8':
        raise RuntimeError('Require the five-step common-history EP8 plan')
    if any(not w['kv_cap']>0 for s in plan['steps'] for w in s['workers']):
        raise RuntimeError('Invalid planned capacity')
    manifest=dict(command=command,env=env,root=str(root),seed=0,steps=5,
        protocol='Frozen common epoch0; one real dual-EP8 run; no TLT draft model',
        topology='2 independent 8-rank expert groups inside a 16-rank RL rollout worker group',
        graph_buckets=[1,2,4,8,12,16,24,32],graph_bucket_selection='fixed, disclosed mechanism control',
        common_epoch0=str(suite.COMMON),generated_only=True,
        plan_sha256=hashlib.sha256((root/'plan/rank_plan.json').read_bytes()).hexdigest(),
        runtime_sha256={str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__),REPO/'vllm_ascend/worker/worker_v1.py',
                      REPO/'vllm/distributed/parallel_state.py',
                      REPO/'vllm_ascend/patch/worker/patch_distributed.py',REPO/'verl/workers/megatron_workers.py',
                      REPO/'verl/trainer/ppo/ray_trainer.py',
                      REPO/'tools/build_dp2_ep8_adafloor_plan.py']})
    if args.action=='dry-run':
        print(json.dumps({k:v for k,v in manifest.items() if k!='env'},indent=2));return
    if (root/'launch.json').exists():
        raise RuntimeError('Existing run retained; select a new root or archive the failed attempt')
    root.mkdir(parents=True,exist_ok=True)
    (root/'launch.json').write_text(json.dumps(manifest,indent=2)+'\n')
    start=time.time()
    with (root/'driver.log').open('x') as log:
        process=subprocess.Popen(command,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        (root/'pid.json').write_text(json.dumps(dict(pid=process.pid,start=start))+'\n')
        rc=process.wait()
    (root/'exit.json').write_text(json.dumps(dict(exit_code=rc,start=start,end=time.time()))+'\n')
    raise SystemExit(rc)


if __name__=='__main__':main()
