#!/usr/bin/env python3
"""One five-step frozen verl baseline for unoptimized dual-EP8 tail anatomy.

No planner, sorting, TailGuard, shrink, sidecar, actor update or checkpoint save.
The optional host probe only observes existing per-rank request completion and
existing EP-group finish synchronization. No new device/collective operations.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = Path('/data/adafloor_graph_results/verl_baseline_dp2_ep8_dummy_20261117')
COMMON = Path('/data/adafloor_shared_state/common_epoch0_probe_gpu09_kv380800_permanent/epoch_000_mode0_probe')
CHECKPOINT = COMMON / 'checkpoints/qwen3moe_for_eagle3/global_step_5'
KV_TOKENS = 349952


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_launch(root):
    suite = load_module('baseline_dp2_suite', REPO / 'tools/run_mlsys_fig6.py')
    env = suite.arm_env(root, 0, 'vanilla')
    for key in list(env):
        if key.startswith(('ADAFLOOR_', 'DP2_EP8_')):
            env.pop(key)
    values = dict(
        HIERARCHICAL_DP2_EP8=1, ROLLOUT_DP_SIZE_OVERRIDE=8, VLLM_DP_SIZE=8,
        VLLM_ENABLE_V1_MULTIPROCESSING=0, VLLM_BASELINE_DUMMY_TAIL_AUDIT=1,
        VLLM_ASCEND_ENABLE_ELASTIC_PARALLEL_SHRINK=0,
        VLLM_ASCEND_ELASTIC_EXECUTION_MODE=0, VLLM_ASCEND_SHRINK_AWARE_ENABLE=0,
        VLLM_ROLLOUT_FORCE_ELASTIC_MOE_POLICY=0,
        VLLM_ASCEND_MODE1_ADAPTIVE_KV_RESIZE=0,
        VLLM_ASCEND_MODE1_PARITY_MAX_KV_TOKENS=KV_TOKENS,
        VLLM_ASCEND_MODE1_PARITY_MAX_KV_TOKENS_FLOOR8=KV_TOKENS,
        OUTPUT_ROOT=root, OUTPUT_SUBDIR='epoch_001', RECORD_DIR=root/'epoch_001',
        LOG_DIR=root/'epoch_001/logs', PLAN_DIR=root/'unused_no_planner',
        TRAIN_FILE='/data/deepscaler/train.parquet', DATASET_FRACTION=.005,
        DATA_SHUFFLE='False', TRAIN_BATCH_SIZE=32, ROLLOUT_N=16,
        MAX_PROMPT_LENGTH=1024, MAX_RESPONSE_LENGTH=16384, MAX_RESPONSE_LEN=16384,
        TRAINER_TOTAL_EPOCHS=1, TRAINER_TOTAL_TRAINING_STEPS=5,
        ROLLOUT_ENFORCE_EAGER='False', ROLLOUT_GPU_MEMORY_UTILIZATION=.9,
        ROLLOUT_MAX_NUM_BATCHED_TOKENS=17408, ROLLOUT_MAX_NUM_SEQS=32,
        VLLM_ROLLOUT_DEBUG_GENERATE_ONLY=1, VLLM_ROLLOUT_DEBUG_PERSIST_GENERATION_ONLY=1,
        VLLM_ROLLOUT_DEBUG_GENERATION=1, VERL_RESET_TRAINER_PROGRESS_AFTER_RESUME=1,
        SAVE_CKPT_ENABLE=0, ACTOR_USE_KL_LOSS='False',
        VERL_PAIRED_REQUEST_SAMPLING_SEEDS=0, VERL_SIDECAR_ENABLE=0,
        VLLM_ROLLOUT_SHRINK_AWARE_SHORT_STEP_CAP_ENABLE=0,
        VLLM_EPOCH_LENGTH_REGROUP_ENABLE=0, VLLM_ROLLOUT_EARLY_STOP_ENABLE=0,
        MODE0_SAVE_ROLLOUT_ARTIFACTS=1, GIT_TRACK_RUN_LOGS=0,
        VLLM_ASCEND_BOUNDARY_SHADOW=0, VLLM_ROLLOUT_RESOURCE_PROFILE=0,
        VLLM_ASCEND_RUNTIME_PROGRESS_INTERVAL=512, VERL_LOGGING_LEVEL='INFO',
        RAY_TMPDIR=f'/tmp/bdp8_{os.getpid()}',
    )
    env.update({k: str(v) for k, v in values.items()})
    command = ['bash', str(REPO/'run_mode0_no_shrink_baseline.sh'),
        'trainer.resume_mode=resume_path', f'trainer.resume_from_path={CHECKPOINT}',
        'trainer.save_freq=-1', 'trainer.test_freq=-1', 'trainer.val_before_train=False',
        'actor_rollout_ref.actor.optim.lr=0', 'actor_rollout_ref.rollout.seed=0',
        'actor_rollout_ref.actor.megatron.seed=42', 'actor_rollout_ref.ref.megatron.seed=42',
        '++data.seed=42',
        'actor_rollout_ref.rollout.shrink_aware.enable_shrink_aware_scheduling=False',
        'actor_rollout_ref.rollout.async_scheduling=false',
        'actor_rollout_ref.rollout.cudagraph_mode=FULL_DECODE_ONLY',
        'actor_rollout_ref.rollout.cudagraph_capture_sizes=[1,2,4,8,12,16,24,32]',
        f'++actor_rollout_ref.rollout.engine_kwargs.vllm.num_gpu_blocks_override={KV_TOKENS//128}',
        '++actor_rollout_ref.actor.megatron.override_transformer_config.moe_shared_expert_overlap=False']
    return env, command


def decompose(local_done, worker_done):
    if set(local_done) != set(range(16)) or set(worker_done) != set(range(16)):
        raise ValueError('Require local and group completion events on all16 ranks')
    ends = [max(worker_done[r] for r in range(w*8, w*8+8)) for w in range(2)]
    global_end = max(ends)
    if any(local_done[r] > ends[r//8] for r in range(16)):
        raise ValueError('Local completion occurs after group completion')
    intra = sum(ends[r//8] - local_done[r] for r in range(16))
    inter = 8 * sum(global_end - t for t in ends)
    total = sum(global_end - local_done[r] for r in range(16))
    assert math.isclose(intra + inter, total, abs_tol=1e-5)
    return dict(worker_decode_end_wall_s=ends, global_decode_end_wall_s=global_end,
        intra_worker_rank_s=intra, inter_worker_rank_s=inter,
        total_completed_local_tail_rank_s=total,
        within_over_between=(intra/inter if inter else None))


def analyze(root):
    if json.loads((root/'exit.json').read_text())['exit_code'] != 0:
        raise RuntimeError('Baseline did not finish successfully')
    logs = list((root/'epoch_001/logs').glob('*.txt'))
    if len(logs) != 1:
        raise RuntimeError('Expected one immutable baseline log')
    log = logs[0]
    text = re.sub(r'\x1b\[[0-9;]*[mK]', '', log.read_text(errors='replace'))
    versions = set(re.findall(r'Initializing a V1 LLM engine \(v([^)]*)\)', text))
    if versions != {'0.14.1'}:
        raise RuntimeError(f'Unexpected runtime versions {versions}')
    if re.search(r'NPU out of memory|RayTaskError|collective.*timed out|Traceback \(most recent call last\):', text):
        # Keep the known shutdown-only TBE exception distinct from runtime failure.
        validator = load_module('baseline_composition_validator', REPO/'tools/analyze_worker_composition.py')
        validator.classify_tracebacks(text)
        if re.search(r'NPU out of memory|RayTaskError|collective.*timed out', text):
            raise RuntimeError('Baseline runtime failed')
    events, batches, released, audits = defaultdict(list), {}, {}, {}
    durations = []
    for line in text.splitlines():
        for marker, target in [('BASELINE_DUMMY_TAIL ', events),
                               ('BASELINE_COMPOSITION_BATCH ', batches),
                               ('COMPOSITION_RANK_RELEASE_READY ', released),
                               ('MODE1_STEP_RUNTIME_AUDIT ', audits)]:
            if marker in line:
                row = json.JSONDecoder().raw_decode(line.split(marker, 1)[1])[0]
                key = row['step'], row['rank']
                if marker == 'BASELINE_DUMMY_TAIL ':
                    target[key].append(row)
                else:
                    if key in target:
                        raise RuntimeError(f'Duplicate {marker}{key}')
                    target[key] = row
        m = re.search(r'=> rollout_output_time_s: ([0-9.]+)', line)
        if m:
            durations.append(float(m[1]))
    expected = {(s,r) for s in range(1,6) for r in range(16)}
    if any(set(t) != expected for t in (events,batches,released,audits)) or len(durations)!=5:
        raise RuntimeError('Incomplete five-step, all-rank measurement coverage')
    if text.count('skip reward/logprob/update after rollout generation for this step.') != 5:
        raise RuntimeError('Not a five-step frozen-policy diagnostic')
    if 'Elastic parallel shrink rpc done:' in text:
        raise RuntimeError('Baseline unexpectedly used elastic shrink')
    for (step,rank), row in batches.items():
        expected_group=list(range((rank//8)*8,(rank//8+1)*8))
        if row['dp_ranks']!=expected_group or row['ep_ranks']!=expected_group:
            raise RuntimeError('Not two independent fixed EP8 workers')
        names = [e['event'] for e in events[step,rank]]
        if names != ['local_active','local_done','worker_done']:
            raise RuntimeError(f'Unexpected request lifecycle {(step,rank)} {names}')
        audit=audits[step,rank]
        if not audit['complete'] or audit['full_iterations']<=0 or audit['kv_tokens']!=KV_TOKENS:
            raise RuntimeError('Missing FULL execution or wrong fixed EP8 KV capacity')
        if not released[step,rank]['native_release_complete']:
            raise RuntimeError('Missing native resource release')
    helper=load_module('baseline_prompt_keys', REPO/'tools/build_mode1_optimized_rank_plan.py')
    common=json.loads((COMMON/'offline_planning_history.json').read_text())
    expected_prompts={helper._prompt_content_key(r['input']) for r in common['records']}
    cohort=Counter();summary=[]
    grader=load_module('baseline_dummy_reward',REPO/'deepscaler.py')
    for step in range(1,6):
        done={r:next(e['time'] for e in events[step,r] if e['event']=='local_done') for r in range(16)}
        worker={r:next(e['time'] for e in events[step,r] if e['event']=='worker_done') for r in range(16)}
        parts=decompose(done,worker)
        ready={r:released[step,r]['time'] for r in range(16)}
        physical=[max(ready[r] for r in range(w*8,w*8+8)) for w in range(2)]
        # Physical worker-only reuse is separate from the decode-tail anatomy.
        free_end=max(physical)
        rows=[json.loads(s) for s in (root/f'epoch_001/rollout_data/{step}.jsonl').read_text().splitlines() if s.strip()]
        if len(rows)!=512 or Counter(int(r['rollout_rank']) for r in rows)!=Counter({r:32 for r in range(16)}):
            raise RuntimeError('Prompt/sample/rank coverage differs from batch32 x n16')
        tokens=0;scores=[]
        for row in rows:
            key=helper._prompt_content_key(row['input']);cohort[key]+=1
            raw=int(row['vllm_raw_response_len'])
            if raw<=0 or not row['output'].strip() or len(row['response_token_ids'])<raw:
                raise RuntimeError('Empty or missing saved output')
            tokens+=raw;scores.append(grader.compute_score('deepscaler',row['output'],row['gts']))
        duration=durations[step-1]
        summary.append(dict(step=step,**parts,rollout_s=duration,
            capacity_rank_s=16*duration,
            intra_percent=100*parts['intra_worker_rank_s']/(16*duration),
            inter_percent=100*parts['inter_worker_rank_s']/(16*duration),
            local_completion_wall_s=done,worker_completion_wall_s=worker,
            physical_release_by_rank=ready,physical_worker_release_wall_s=physical,
            confirmed_inter_worker_free_rank_s=8*sum(free_end-t for t in physical),
            responses=512,response_tokens=tokens,Q=tokens/duration,reward=sum(scores)/len(scores),
            preemptions=sum(audits[step,r]['preemptions'] for r in range(16))))
    if set(cohort)!=expected_prompts or len(cohort)!=160 or set(cohort.values())!={16}:
        raise RuntimeError('Actual prompt cohort differs from the common epoch0')
    intra=sum(r['intra_worker_rank_s'] for r in summary);inter=sum(r['inter_worker_rank_s'] for r in summary)
    capacity=sum(r['capacity_rank_s'] for r in summary)
    return dict(status='AUDITED_BASELINE_DP2_EP8_DUMMY',protocol='Pure fixed-EP8 frozen baseline, no sorting/TailGuard/shrink',
        source_log=str(log),source_log_sha256=sha(log),steps=summary,
        intra_worker_rank_s=intra,inter_worker_rank_s=inter,
        within_over_between=(intra/inter if inter else None),
        intra_percent=100*intra/capacity,inter_percent=100*inter/capacity,
        total_tail_percent=100*(intra+inter)/capacity,
        accounting='Local output completion to own EP8 group decode end, plus whole-worker decode gap. Not AICore inactivity or physically reclaimable rank capacity. Physical worker release is reported separately.',
        responses=2560,unique_prompts=160,checkpoint=str(CHECKPOINT),within_arm_policy_updates=False)


def controller_alive(pid):
    if pid is None:
        return False
    try:
        stat=Path(f'/proc/{pid}/stat').read_text().split()
        return stat[2] != 'Z'
    except FileNotFoundError:
        return False


def wait_for_devices(root, wait, after_pid):
    settled=0
    while True:
        predecessor=controller_alive(after_pid)
        smi=subprocess.check_output(['npu-smi','info'],text=True)
        idle=smi.count('No running processes found')==8
        settled=settled+1 if idle and not predecessor else 0
        if settled >= (2 if wait else 1):
            return
        if not wait:
            raise RuntimeError('NPUs are occupied; no unrelated task was stopped')
        save(root/'STATUS.json',dict(status='WAITING_FOR_PRECEDING_QUEUE_AND_DEVICES',
            preceding_controller_pid=after_pid,preceding_controller_alive=predecessor,
            all_devices_idle=idle,consecutive_idle_checks=settled,
            poll_seconds=20,time=time.time()))
        time.sleep(20)


def run(root, wait=False, after_pid=None):
    env,command=build_launch(root)
    if (root/'launch.json').exists():
        raise RuntimeError('Existing launch retained; select a fresh output root')
    if not (CHECKPOINT/'.PRESERVE_COMMON_EPOCH0').exists():
        raise RuntimeError('Missing preserved common checkpoint')
    root.mkdir(parents=True,exist_ok=True)
    save(root/'QUEUED_PROTOCOL.json',dict(seed=0,steps=5,batch=32,n=16,cap=16384,
        checkpoint=str(CHECKPOINT),topology='Two independent fixed EP8 workers',
        baseline='No sorting, planner, TailGuard, shrink, sidecar or policy update',
        graph='FULL_DECODE_ONLY/TQ1',native_sleep=2,KV_tokens=KV_TOKENS,
        after_pid=after_pid,command=command))
    wait_for_devices(root,wait,after_pid)
    tracked=['tools/run_baseline_dp2ep8_dummy.py','vllm/v1/engine/dummy_tail_audit.py',
             'vllm/v1/engine/llm_engine.py','verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py']
    save(root/'launch.json',dict(command=command,env={k:v for k,v in env.items() if k.startswith(
        ('VLLM_','VERL_','ROLLOUT','TRAIN','DATA','MAX_','SAVE_','TASK_','HIERARCHICAL','ACTOR_'))},
        root=str(root),seed=0,steps=5,batch=32,n=16,cap=16384,KV_tokens=KV_TOKENS,
        baseline='No planner or prompt reordering, TailGuard, elastic shrink, sidecar, or actor updates',
        source_prompt_order='First common160 prompts in source order, same cohort not the optimized length order',
        common_history_sha256=sha(COMMON/'offline_planning_history.json'),
        graph='FULL_DECODE_ONLY/TQ1, fixed capture sizes [1,2,4,8,12,16,24,32]',
        native_sleep=2,lifecycle=1,KV_first=True,checkpoint=str(CHECKPOINT),
        runtime_sha256={p:sha(REPO/p) for p in tracked}))
    with (root/'driver.log').open('x') as out:
        child=subprocess.Popen(command,cwd=REPO,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        save(root/'pid.json',dict(pid=child.pid,start=time.time()))
        save(root/'STATUS.json',dict(status='RUNNING',pid=child.pid,time=time.time()))
        rc=child.wait()
    save(root/'exit.json',dict(exit_code=rc,end=time.time()))
    if rc:
        save(root/'STATUS.json',dict(status='RUNTIME_ERROR',exit_code=rc,time=time.time()))
        raise RuntimeError(f'Baseline failed with exit{rc}; output retained at{root}')
    try:
        result=analyze(root)
    except Exception as exc:
        save(root/'STATUS.json',dict(status='OUTPUT_AUDIT_ERROR',error=str(exc),time=time.time()))
        raise
    save(root/'RESULT.json',result)
    save(root/'STATUS.json',dict(status='COMPLETE_AUDITED',time=time.time()))
    print(json.dumps({k:v for k,v in result.items() if k!='steps'},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['dry-run','run','analyze'])
    p.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    p.add_argument('--wait',action='store_true',help='Queue without stopping other tasks')
    p.add_argument('--after-pid',type=int,help='Wait for this preceding controller to exit')
    args=p.parse_args();root=args.root.resolve()
    if args.action=='dry-run':
        env,cmd=build_launch(root)
        print(json.dumps(dict(command=cmd,env={k:v for k,v in env.items() if k.startswith(
            ('VLLM_','VERL_','ROLLOUT','TRAIN','DATA','MAX_','SAVE_','TASK_','HIERARCHICAL'))}),indent=2))
    elif args.action=='analyze':
        result=analyze(root);save(root/'RESULT.json',result);print(json.dumps(result,indent=2))
    else:run(root,args.wait,args.after_pid)
