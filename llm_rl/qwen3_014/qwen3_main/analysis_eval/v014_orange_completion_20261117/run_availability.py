#!/usr/bin/env python3
"""Frozen full-model F4 availability study, never a weight microbenchmark."""
import argparse
import ast
from collections import Counter,defaultdict
import fcntl
import hashlib
import json
import io
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import time
import tokenize

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
sys.path.insert(0,str(REPO/'analysis_eval/v014_evidence_supplement_20261115'))
from run_correctness import CHECKPOINT,save
from run_mlsys_fig6 import arm_env
from analyze_extensions import parse_rollout_seconds
from device_sampler import Sampler
from analyze_profiles import stamp

ROOT=Path('/data/adafloor_graph_results/v014_expert_availability_20261118')
PREVIOUS=Path('/data/adafloor_graph_results/v014_orange_completion_20261117')
SENSITIVITY=Path('/data/adafloor_graph_results/v014_evidence_supplement_20261115')
ARMS={'resident':1,'cpu_swap':2,'cpu_double':3,'remote_npu':4,'dual_source':5}
ORDERS=[list(ARMS),['remote_npu','dual_source','resident','cpu_swap','cpu_double'],
        ['cpu_double','cpu_swap','dual_source','remote_npu','resident']]
RUNTIME_SOURCES=(
    'vllm_ascend/ops/availability_storage.py',
    'vllm_ascend/ops/fused_moe/weight_value_audit.py',
    'vllm_ascend/ops/availability_experiment.py','vllm_ascend/worker/availability_algorithms.py',
    'vllm_ascend/worker/availability_experiment.py','vllm_ascend/ops/availability_instrumentation.py',
    'verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py','vllm_ascend/ascend_forward_context.py',
    'vllm_ascend/worker/worker_v1.py','vllm_ascend/worker/model_runner_v1.py',
    'vllm_ascend/envs.py','vllm_ascend/utils.py','vllm_ascend/ops/fused_moe/__init__.py',
    'vllm/model_executor/models/qwen3_moe.py','verl/trainer/ppo/ray_trainer.py',
    'verl/workers/megatron_workers.py','vllm/v1/engine/llm_engine.py',
    'vllm_ascend/ops/moe/moe_mlp.py','vllm_ascend/ops/moe/moe_comm_method.py',
    'vllm_ascend/ops/moe/token_dispatcher.py','vllm_ascend/ops/moe/experts_selector.py',
    'vllm_ascend/device_allocator/camem.py','vllm_ascend/attention/attention_v1.py',
    'internal/wj_train_grpo_qwen30b_a3b_16die_true_weight_regroup.sh')


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_performance_runtime():
    path=ROOT/'PERFORMANCE_PROTOCOL.json'
    protocol=dict(source_sha256={n:digest(REPO/n) for n in RUNTIME_SOURCES},
        input_manifest_sha256=digest(ROOT/'inputs/manifest.json'),
        mode3_overlap='async NPU, async CPU stage/pack, direct/bulk CPU copies, device event waits',
        dual_source_fixed_remote_fraction=0.75,physical_rank_map={str(r):r for r in range(16)},
        same_common_backend='eager/TQ2, native sleep2, KV-first',
        unused_reference_model=False,
        response_tokens_per_run=262144,kv_tokens_per_rank=133120,repetition_orders=ORDERS)
    if path.exists():
        if json.loads(path.read_text())!=protocol:
            raise RuntimeError('Runtime or protocol changed during the timed comparison; refusing mixed evidence')
    else:save(path,protocol)
    return protocol


def literal_report_prefix(payload):
    """Parse one printed Python dictionary even if Ray appends a new prefix."""
    payload=payload.lstrip();depth=0
    for token in tokenize.generate_tokens(io.StringIO(payload).readline):
        if token.type!=tokenize.OP:continue
        if token.string in ('{','[','('):depth+=1
        elif token.string in ('}',']',')'):
            depth-=1
            if depth==0:
                result=ast.literal_eval(payload[:token.end[1]])
                if not isinstance(result,dict):raise ValueError('Expected weight audit dictionary')
                return result
    raise ValueError('Incomplete weight audit record')


def verify_inputs():
    manifest=json.loads((ROOT/'inputs/manifest.json').read_text())
    for name,value in manifest['files'].items():
        if digest(ROOT/'inputs'/name)!=value:raise RuntimeError('Frozen input changed: '+name)
    return manifest


def prepare():
    if (ROOT/'inputs/manifest.json').exists():return verify_inputs()
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    from verl.utils.rollout_seeding import prompt_token_hash
    tokenizer=AutoTokenizer.from_pretrained('/data/Qwen3-30B-A3B',trust_remote_code=True)
    cohort=json.loads((SENSITIVITY/'sensitivity_inputs/center/vanilla_buckets.json').read_text())
    ids=sorted({i for row in cohort for pair in row['rank_to_source_idx'].values() for i in pair})[:32]
    if ids!=list(range(32)):raise RuntimeError('Unexpected source ordering; explicit input review required')
    table=pq.read_table('/data/deepscaler/train.parquet').take(ids)
    records=[]
    for index,row in enumerate(table.to_pylist()):
        messages=list(row['prompt'])
        text=tokenizer.apply_chat_template(messages,add_generation_prompt=True,tokenize=False)
        tokens=tokenizer.encode(text,add_special_tokens=False)
        if not 0<len(tokens)<=1024:raise RuntimeError('Frozen prompt violates common admission')
        records.append(dict(source_id=ids[index],rank=index//2,prompt_token_ids=tokens,
            prompt_token_hash=prompt_token_hash(tokens)))
    target=ROOT/'inputs';target.mkdir(parents=True,exist_ok=True)
    pq.write_table(table,target/'train.parquet')
    save(target/'prompts.json',records)
    manifest=dict(actor_checkpoint=str(CHECKPOINT),checkpoint_provenance='Permanent previously updated common epoch0; not a newly trained checkpoint',
        source='/data/deepscaler/train.parquet',source_ids=ids,batch=32,n=16,ranks=16,seed=0,
        files={name:digest(target/name) for name in ('train.parquet','prompts.json')},
        frozen_actor=True,greedy=True,ignore_eos=True,kv_tokens_per_rank=133120,block_size=128,
        prompt_hash_algorithm='BLAKE2b-128 with adafloor.prompt personalization; rollout_seeding.prompt_token_hash',
        correctness_caps=[8,16,32],performance_caps=[256,512,1024],
        work_tokens_per_timed_run=262144,requested_floors=[16,8,4],
        arms=ARMS,repetition_orders=ORDERS,repeats_not_independent_seeds=True,
        native_sleep=2,lifecycle=1,execution='eager/TQ2 common to every arm',
        graph_production_results_unchanged=True,sidecars=False,tailguard=False,
        prerequisite=str(PREVIOUS/'STATUS.json'))
    save(target/'manifest.json',manifest)
    return verify_inputs()


def launch_config(name,stage,repeat=0):
    reference=name=='reference'
    mode=1 if reference else ARMS[name]
    gate=stage=='correctness'
    out=ROOT/stage/(name if gate else f'repeat_{repeat+1}/{name}')
    env=arm_env(ROOT,0,'planned_f4')
    # Remove inherited graph-policy and per-step planner controls. This study
    # uses one fixed common KV allocation and one explicitly frozen rank map.
    for key in list(env):
        if key.startswith(('ADAFLOOR_','VLLM_ASCEND_MODE1_','VLLM_ASCEND_ELASTIC_ACLGRAPH')):
            env.pop(key,None)
    settings=dict(ADAFLOOR_EXPERT_AVAILABILITY_STUDY=1,
        OUTPUT_ROOT=out,OUTPUT_SUBDIR='epoch_001',RECORD_DIR=out/'epoch_001',
        TRAIN_FILE=ROOT/'inputs/train.parquet',DATASET_FRACTION=1.0,DATA_SHUFFLE='False',
        CONFIG_DIR=REPO/'verl/trainer/config',PYTHONPATH=REPO,HOME=REPO,
        TRAIN_BATCH_SIZE=32,ACTOR_PPO_MINI_BATCH_SIZE=32,ROLLOUT_N=16,
        MAX_RESPONSE_LENGTH=16384,ROLLOUT_MAX_NUM_SEQS=32,ROLLOUT_MAX_NUM_BATCHED_TOKENS=17408,
        TRAINER_TOTAL_TRAINING_STEPS=2 if gate else 1,TRAINER_TOTAL_EPOCHS=2 if gate else 1,
        VLLM_ENABLE_GRAPH_MODE=0,VLLM_ASCEND_EAGER_COMPILE=0,
        ROLLOUT_ENFORCE_EAGER='True',VLLM_ROLLOUT_TASK_QUEUE_ENABLE=2,TASK_QUEUE_ENABLE=2,
        VLLM_ASCEND_FUSED_MOE_BACKEND='legacy',VLLM_ASCEND_USE_LEGACY_FUSED_MOE=1,
        VLLM_QWEN3_MOE_ASCEND_LEGACY_STACK=1,VLLM_QWEN3_MOE_ASCEND_LEGACY_INIT=1,
        VLLM_ASCEND_ENABLE_ELASTIC_PARALLEL_SHRINK=1,VLLM_ASCEND_ELASTIC_EXECUTION_MODE=mode,
        VLLM_ASCEND_ELASTIC_MOE_MODE='lossless',VLLM_ASCEND_ELASTIC_MIN_COMPUTE_GROUP_SIZE=16 if reference else 4,
        VLLM_ASCEND_ELASTIC_HYBRID_RESIDENT_EXPERT_SLOTS=8,
        VLLM_ASCEND_SHRINK_AWARE_ENABLE=0,VLLM_EAGER_BASELINE_NO_RESAMPLE=1,VLLM_EPOCH_LENGTH_REGROUP_ENABLE=0,
        VLLM_ASCEND_SHRINK_AWARE_TARGET_POLICY='natural',
        VLLM_ROLLOUT_SHRINK_AWARE_SHORT_STEP_CAP_ENABLE=0,
        VERL_ELASTIC_TAIL_VALIDATE_LEVEL_TOKENS='8,16,32' if gate else '256,512,1024',
        VLLM_ASCEND_MODE1_ADAPTIVE_KV_RESIZE=0,VLLM_ASCEND_MODE1_PREEMPTION_AUDIT=1,
        VLLM_ROLLOUT_SLEEP_LEVEL=2,VLLM_ROLLOUT_NATIVE_SLEEP_GRAPH_LIFECYCLE=1,
        VLLM_ROLLOUT_NATIVE_SLEEP_GRAPH_KV_FIRST=1,VLLM_ROLLOUT_CAMEM_WEIGHT_RELOAD=1,
        VLLM_ROLLOUT_MANUAL_FREE_CACHE_ENGINE=0,VLLM_ROLLOUT_FREE_CACHE_ENGINE='True',
        VLLM_ROLLOUT_DEBUG_GENERATE_ONLY=1,VLLM_ROLLOUT_DEBUG_PERSIST_GENERATION_ONLY=1,
        VLLM_ROLLOUT_DEBUG_GENERATION=1,VLLM_ROLLOUT_CAP_AUDIT=1,
        VLLM_ROLLOUT_VERIFY_WEIGHT_COVERAGE=int(gate),VLLM_ROLLOUT_WEIGHT_VALUE_AUDIT=int(gate),
        VERL_RESET_TRAINER_PROGRESS_AFTER_RESUME=1,VERL_PAIRED_REQUEST_SAMPLING_SEEDS=0,
        VLLM_ROLLOUT_RESOURCE_PROFILE=0,VLLM_ROLLOUT_STAGE_DEBUG=0,VLLM_ROLLOUT_STAGE_TIMING=0,
        VLLM_ASCEND_BOUNDARY_SHADOW=0,VLLM_ROLLOUT_MEMORY_OWNERSHIP_LOG=0,
        VLLM_ROLLOUT_PHASE_MEMORY_LOG=0,VLLM_ASCEND_RUNTIME_PROGRESS_INTERVAL=256,
        VLLM_ROLLOUT_ASYNC_SCHEDULING='false',VLLM_ROLLOUT_ENABLE_CHUNKED_PREFILL='true',
        VLLM_ROLLOUT_ENABLE_PREFIX_CACHING='true',VLLM_ROLLOUT_FORCE_ELASTIC_MOE_POLICY=1,
        VLLM_ASCEND_MC2_MIN_EP_SIZE=2,VLLM_ASCEND_MC2_TOKENS_CAPACITY=512,
        VLLM_ASCEND_MODE3_ASYNC_NPU_PREFETCH=1,VLLM_ASCEND_MODE3_ASYNC_CPU_STAGE=1,
        VLLM_ASCEND_MODE3_ASYNC_CPU_PACK=1,VLLM_ASCEND_MODE3_DIRECT_CPU_SLOT=1,
        VLLM_ASCEND_MODE3_DEVICE_READY_WAIT=1,VLLM_ASCEND_MODE3_BULK_CPU_DIRECT=1,
        VLLM_ASCEND_MODE3_BULK_NPU_COPY=1,VLLM_ASCEND_MODE3_BULK_CPU_STAGE=1,
        VLLM_ASCEND_MODE3_USE_FUSED_EXPERTS_PATH=1,VLLM_ASCEND_MODE3_TIMING_LOG=0,
        VLLM_ASCEND_MODE3_TRANSFER_LOG=0,VLLM_ASCEND_MODE4_BLOCK_PREFETCH_LAYERS=1,
        VLLM_ASCEND_MODE5_REMOTE_EXPERT_FRACTION='0.75',
        VLLM_ASCEND_MODE5_REMOTE_EXPERT_FRACTION_POLICY='fixed',
        VLLM_ASCEND_MODE5_CPU_DP_METADATA_SYNC=1,
        VLLM_ASCEND_MODE5_SINGLE_CONTROL_MESSAGE_REMOTE=1,
        VLLM_ASCEND_MODE5_PARALLEL_REMOTE_FETCH=1,
        VERL_LOGGING_LEVEL='INFO',GIT_TRACK_RUN_LOGS=0,SAVE_CKPT_ENABLE=0,
        SAVE_DRAFT_HIDDEN_ENABLE=0,VLLM_MOE_PATTERN_STATS=0,VLLM_MOE_STATS_TIMING=0,
        # Generation-only arms neither compute KL nor update the actor.
        # Do not initialize an unused reference model in every process.
        ACTOR_USE_KL_LOSS='False',
        VERL_SIDECAR_ENABLE=0,VLLM_ROLLOUT_EARLY_STOP_ENABLE=0,
        # Match the already validated v0.14 diagnostic launcher. A phased
        # 50021 base reaches the Linux ephemeral range and can collide with
        # Ray's outgoing sockets before the actor model even loads.
        HCCL_IF_BASE_PORT=12000,VERL_HCCL_IF_BASE_PORT_START=12000,
        RAY_TMPDIR=f'/tmp/availability14_{os.getpid()}',HCCL_EXEC_TIMEOUT=600)
    env.update({key:str(value) for key,value in settings.items()})
    command=['bash',str(REPO/'internal/wj_train_grpo_qwen30b_a3b_16die_true_weight_regroup.sh'),
        'trainer.resume_mode=resume_path',f'trainer.resume_from_path={CHECKPOINT}',
        'trainer.save_freq=-1','trainer.test_freq=-1','trainer.val_before_train=False',
        'trainer.balance_batch=False','actor_rollout_ref.actor.optim.lr=0',
        'actor_rollout_ref.rollout.seed=0','actor_rollout_ref.rollout.temperature=0',
        'actor_rollout_ref.rollout.top_p=1','actor_rollout_ref.rollout.top_k=-1',
        'actor_rollout_ref.rollout.ignore_eos=True',
        'actor_rollout_ref.actor.megatron.seed=42','actor_rollout_ref.ref.megatron.seed=42','++data.seed=42',
        'actor_rollout_ref.rollout.cudagraph_mode=NONE',
        '++actor_rollout_ref.rollout.engine_kwargs.vllm.num_gpu_blocks_override=1040',
        '++actor_rollout_ref.actor.megatron.override_transformer_config.moe_shared_expert_overlap=False']
    return out,env,command


def analyze(out,name,stage,expected_graph=False):
    if json.loads((out/'exit.json').read_text())['exit_code']!=0:raise RuntimeError('Child failed')
    logs=list((out/'epoch_001/logs').glob('*.txt'))
    if len(logs)!=1:raise RuntimeError('Expected one immutable run log')
    text=re.sub(r'\x1b\[[0-9;]*[mK]','',logs[0].read_text(errors='replace'))
    if re.search(r'OutOfMemoryError|NPU out of memory|RayTaskError|fallback to mode2|NaN|\bnan\b',text):
        raise RuntimeError('Runtime/semantic error; not a valid performance point')
    if '0.14.1' not in text:raise RuntimeError('Missing v0.14.1 runtime identity')
    decoder=json.JSONDecoder();events=[];audits=[];paths=[];durations=[];weights=[]
    for line in text.splitlines():
        for marker,target in [('EXPERT_AVAILABILITY_EVENT ',events),('MODE1_STEP_RUNTIME_AUDIT ',audits),
                              ('EXPERT_MECHANISM_AUDIT ',paths)]:
            if marker in line:target.append(decoder.raw_decode(line.split(marker,1)[1])[0])
        if '=> rollout_output_time_s:' in line:durations.append(parse_rollout_seconds(line))
        if 'MOE_WEIGHT_VALUE_AUDIT ' in line:
            weights.append(literal_report_prefix(line.split('MOE_WEIGHT_VALUE_AUDIT ',1)[1]))
    steps=2 if stage=='correctness' else 1
    if len(durations)!=steps or len(audits)!=16*steps:raise RuntimeError('Incomplete step/rank coverage')
    devices={e['rank']:e['physical_npu'] for e in events if e['event']=='device_identity'}
    if devices!={r:r for r in range(16)}:raise RuntimeError('Frozen physical NPU placement was not verified')
    # The forward counter is sparse: an eager-only step never inserts the
    # full_iterations key. Require affirmative eager execution and reject any
    # FULL replay, rather than demanding a nonexistent explicit zero field.
    if any(not a['complete'] or a['kv_tokens']!=133120 or
           (a.get('full_iterations',0)<=0 if expected_graph else
            a.get('full_iterations',0)!=0 or a.get('eager_iterations',0)<=0)
           for a in audits):
        raise RuntimeError('Wrong execution path or KV capacity')
    if stage=='correctness':
        if not weights or any(w['failed'] or w['checked']<=0 for w in weights):
            raise RuntimeError('Missing or failing current-source expert value checks')
        if any({w['ep_rank'] for w in weights if w['stage']==stage_name}!=set(range(16))
               for stage_name in ('after_loader','after_process_weights')):
            raise RuntimeError('Incomplete full-rank reload value-check coverage')
    expected_inputs={x['prompt_token_hash']:x for x in json.loads((ROOT/'inputs/prompts.json').read_text())}
    outputs={};tokens=0
    caps=[8,16,32] if stage=='correctness' else [256,512,1024]
    for step in range(1,steps+1):
        rows=[json.loads(line) for line in (out/f'epoch_001/rollout_data/{step}.jsonl').read_text().splitlines()]
        if len(rows)!=512:raise RuntimeError('Expected 512 actual responses')
        counts=Counter()
        for row in rows:
            ph=row['rollout_prompt_hash'];rank=int(row['rollout_rank'])
            if ph not in expected_inputs or rank!=expected_inputs[ph]['rank']:
                raise RuntimeError('Prompt token identity or physical rank placement changed')
            cap=caps[0 if rank<8 else 1 if rank<12 else 2]
            if row['vllm_raw_response_len']!=cap:raise RuntimeError('Unequal generated work')
            if row['vllm_finish_reason']!='length':raise RuntimeError('Unexpected continuation termination')
            value=row['vllm_raw_response_sha256']
            if not re.fullmatch('[0-9a-f]{64}',value):raise RuntimeError('Missing actual raw-token digest')
            raw=row['vllm_raw_response_token_ids']
            if len(raw)!=cap or hashlib.sha256(json.dumps(raw,separators=(',',':')).encode()).hexdigest()!=value:
                raise RuntimeError('Raw token artifact does not match measured length/digest')
            # Match the same expanded request across wakes/mechanisms, not
            # every replica of one prompt against every other replica.
            # BF16 batched execution can break a near-tie differently at
            # different batch positions even for greedy identical prompts.
            # Input order and rank placement are frozen; all 16 occurrence
            # ordinals must still match exactly, with no token tolerance.
            request_key=f'{ph}:{counts[ph]}'
            counts[ph]+=1;tokens+=cap
            outputs.setdefault(request_key,set()).add(value)
        if set(counts)!=set(expected_inputs) or set(counts.values())!={16}:
            raise RuntimeError('Missing or duplicate prompt cohort')
    if any(len(v)!=1 for v in outputs.values()):
        raise RuntimeError('Matched greedy request output changed across native-sleep wake')
    shrinks=[event for event in events if event['event']=='shrink_end']
    floors=sorted({16}|{len(e['active_ranks']) for e in shrinks},reverse=True)
    if name!='reference' and floors!=[16,8,4]:
        raise RuntimeError(f'Controlled trajectory not exercised: {floors}; retain output, not a matched F4 comparison')
    if name!='reference' and ARMS[name]>1:
        mode=ARMS[name]
        # Mode2 uses one wave when the selected experts fit the cache. Its
        # multi-wave single-dispatch optimization need not run in every layer.
        expected_paths=({'_execute_mode2_single_dispatch_hybrid','materialize_hybrid_resident_experts'}
                        if mode==2 else {'_execute_mode3_single_dispatch_hybrid'})
        if expected_graph:
            expected_paths={'full_graph_static_retrieval'}
        for floor in (8,4):
            layer_ranks={(p['rank'],p['layer']) for p in paths if p['mode']==mode and p['floor']==floor
                         and p['path'] in expected_paths and p['executed'] and p.get('live_decode')}
            survivors=set(range(8,16)) if floor==8 else set(range(12,16))
            if layer_ranks!={(r,l) for r in survivors for l in range(48)}:
                raise RuntimeError(f'Missing actual {name} execution coverage at F{floor}')
    # The host rollout boundary includes local release and full restore. Use
    # exact time events for compute slots; remote source service stays charged.
    occupied=[]
    end_stamps=[stamp(line)[0] for line in text.splitlines() if '=> rollout_output_time_s:' in line]
    for duration,end in zip(durations,end_stamps):
        end_s=end;start_s=end_s-duration
        restore=[e['time'] for e in events if e['event']=='restore_begin' and start_s<=e['time']<=end_s]
        restore_s=min(restore) if restore else end_s
        H=16*duration
        exited={e['rank'] for e in events if e['event']=='shrink_end'
                and start_s<=e['time']<=end_s and e['rank'] not in e['active_ranks']}
        for rank in range(16):
            if rank not in exited:continue
            release=[e['time'] for e in events if e['event']=='local_release_confirmed' and e['rank']==rank
                     and e.get('compute_released') and start_s<=e['time']<restore_s]
            if release:H-=restore_s-min(release)
        occupied.append(H)
    preemptions=sum(a['preemptions'] for a in audits)
    counters=[e for e in events if e['event']=='mechanism_counters']
    # Counters are cumulative across sleep calls. Sum rank maxima, not each
    # emitted snapshot, so initialization/exit/restore cannot double-count.
    movement={key:sum(max((int(e.get(key,0)) for e in counters if e['rank']==rank),default=0)
                      for rank in range(16))
              for key in ('cpu_h2d_weight_bytes','remote_received_weight_bytes')}
    if name!='reference':
        mode=ARMS[name]
        if mode in (2,3,5) and movement['cpu_h2d_weight_bytes']<=0:
            raise RuntimeError(f'{name}: no actual CPU weight movement was observed')
        if mode in (4,5) and movement['remote_received_weight_bytes']<=0:
            raise RuntimeError(f'{name}: no actual remote-NPU weight movement was observed')
    report=dict(status='COMPLETE_AUDITED',arm=name,stage=stage,steps=steps,
        response_tokens=tokens,rollout_s=sum(durations),Q=tokens/sum(durations),
        occupied_rank_s=sum(occupied),released_rank_s=16*sum(durations)-sum(occupied),
        E=tokens/sum(occupied),actual_floors=floors,preemptions=preemptions,
        token_hashes={k:next(iter(v)) for k,v in outputs.items()},
        executed_path_records=len(paths),raw_token_work_not_response_mask=True,
        reward_scope='Constructed ignore-EOS mechanism study, not a response-quality experiment',
        mechanism_counters=counters,observed_weight_transfer_bytes=movement,
        source_service_charged=True,weight_value_check_records=len(weights),
        retained_ranks_charged_for_whole_window=True,rank_to_physical_device=devices,
        weight_audit_scope='Exact exported-to-execution first-layer expert values; raw-token parity checks whole-model behavior',
        timing_log_timezone='UTC+08:00')
    windows=[(end-duration,end) for end,duration in zip(end_stamps,durations)]
    contained=lambda row:any(lo<=row['begin']<=row['end']<=hi for lo,hi in windows)
    def read_samples(name):
        path=out/'device_samples'/name
        return [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []
    util=[r for r in read_samples('util_samples.jsonl') if r['complete'] and contained(r)]
    hccs=[r for r in read_samples('hccs_samples.jsonl') if r['complete'] and contained(r)]
    for row in hccs:
        if len(row['endpoints'])!=16:raise RuntimeError('Incomplete HCCS endpoint aggregation')
        if abs(sum(e['tx_gbps']+e['rx_gbps'] for e in row['endpoints'])/2-row['fabric_GB_s'])>1e-6:
            raise RuntimeError('HCCS aggregation double-counted or corrupted')
    report['hardware_observations']=dict(rollout_qualified_util_samples=len(util),
        rollout_qualified_hccs_samples=len(hccs),
        observed_max_device_HBM_GiB=max(d['hbm_used']/1024 for r in util for d in r['devices']) if util else None,
        mean_fabric_GB_s=statistics.mean(r['fabric_GB_s'] for r in hccs) if hccs else None,
        scope='Passive rollout-window samples; observed HBM maximum, not continuous peak; HCCS includes all model collectives, not expert transfer alone')
    report['transition_host_spans']={}
    for floor in (8,4):
        starts=[e['time'] for e in events if e['event']=='shrink_begin' and len(e['active_ranks'])==floor]
        ends=[e['time'] for e in events if e['event']=='shrink_end' and len(e['active_ranks'])==floor]
        if starts and ends and steps==1:
            report['transition_host_spans'][str(floor)]=max(ends)-min(starts)
    model_loads=[]
    for rank in range(16):
        begin=[e['time'] for e in events if e['event']=='model_load_begin' and e['rank']==rank]
        end=[e['time'] for e in events if e['event']=='model_load_end' and e['rank']==rank]
        if begin and end:model_loads.append(max(end)-min(begin))
    report['one_time_model_load_max_rank_s']=max(model_loads) if model_loads else None
    launch_info=out/'pid.json'
    report['launcher_to_first_rollout_s']=(windows[0][0]-json.loads(launch_info.read_text())['time']
        if launch_info.exists() else None)
    return report


def prepare_runtime_directories(env):
    """Create CANN/cache paths before Ray propagates them to its workers."""
    for key in ('XDG_CACHE_HOME','TORCHAIR_CACHE_HOME','TRITON_CACHE_DIR',
                'ASCEND_CACHE_PATH','ASCEND_WORK_PATH','RAY_TMPDIR'):
        if env.get(key):
            Path(env[key]).mkdir(parents=True,exist_ok=True)


def execute(name,stage,repeat=0):
    if stage=='performance':freeze_performance_runtime()
    out,env,command=launch_config(name,stage,repeat)
    if (out/'exit.json').exists():
        if json.loads((out/'exit.json').read_text())['exit_code']!=0:
            raise RuntimeError(f'Previous failed attempt retained at {out}')
    else:
        if (out/'launch.json').exists():raise RuntimeError(f'Unfinished launch retained at {out}')
        # Do not kill unrelated Ray/NPU processes or compete with another job.
        # The current queue has its own dependency gate; this guards a newly
        # submitted external workload during the longer experiment sequence.
        while True:
            smi=subprocess.run(['npu-smi','info'],capture_output=True,text=True,timeout=30)
            if smi.returncode:raise RuntimeError('Cannot establish NPU availability')
            active=re.search(r'\|\s*\d+\s+\d+\s*\|\s*\d+\s*\|',smi.stdout)
            if not active:break
            save(ROOT/'STATUS.json',dict(status='WAITING_FOR_NPU_IDLE',arm=name,stage=stage,time=time.time()))
            time.sleep(20)
        out.mkdir(parents=True,exist_ok=True)
        # CANN validates ASCEND_CACHE_PATH on its first operator compilation.
        # arm_env provides paths, not directories; unlike the production
        # launcher this direct mechanism runner has no outer cache setup.
        # Prepare every inherited cache/work directory before Ray snapshots
        # the environment for workers. Never reinterpret a missing cache as
        # a device/driver failure or change the model execution path.
        prepare_runtime_directories(env)
        print(f'[availability] starting stage={stage} arm={name} repeat={repeat+1} output={out}',flush=True)
        save(out/'launch.json',dict(arm=name,stage=stage,repeat=repeat,command=command,
            env={k:v for k,v in env.items() if k.startswith(('ADAFLOOR_','VLLM_','VERL_','ROLLOUT','TRAIN','TASK_','OUTPUT','DATA','MAX_'))},
            source_sha256={n:digest(REPO/n) for n in RUNTIME_SOURCES},input_manifest_sha256=digest(ROOT/'inputs/manifest.json')))
        save(ROOT/'STATUS.json',dict(status='RUNNING',stage=stage,arm=name,repeat=repeat,time=time.time()))
        sampler=Sampler(out/'device_samples');sampler.start()
        try:
            with (out/'driver.log').open('x') as stream:
                child=subprocess.Popen(command,cwd=REPO,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                print(f'[availability] child_pid={child.pid} driver_log={out}/driver.log',flush=True)
                save(out/'pid.json',dict(pid=child.pid,time=time.time()))
                limit=int(env.get('ADAFLOOR_AVAILABILITY_ARM_TIMEOUT_S','0'))
                try:
                    rc=child.wait(timeout=limit or None)
                except subprocess.TimeoutExpired:
                    # The child owns a separate process group. Do not stop
                    # global Ray services or unrelated NPU experiments.
                    save(out/'TIMEOUT.json',dict(limit_s=limit,pid=child.pid,time=time.time()))
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid,signal.SIGKILL);child.wait()
                    rc=124
        finally:sampler.finish()
        save(out/'exit.json',dict(exit_code=rc,time=time.time()))
        if rc:raise RuntimeError(f'{name} {stage} child failed with {rc}')
    result=analyze(out,name,stage)
    if name!='reference' and stage=='correctness':
        reference=json.loads((ROOT/'correctness/reference/RESULT.json').read_text())
        mismatch=[k for k,v in result['token_hashes'].items() if reference['token_hashes'].get(k)!=v]
        if mismatch:
            save(out/'TOKEN_MISMATCH.json',dict(prompts=mismatch,reference='reference'))
            raise RuntimeError(f'{name}: {len(mismatch)} matched requests differ from Full16 raw-token reference')
        result['full16_greedy_parity']=True
    if stage=='performance':
        reference_path=ROOT/'performance/repeat_1/resident/RESULT.json'
        if name!='resident' or repeat>0:
            reference=json.loads(reference_path.read_text())
            mismatch=[k for k,v in result['token_hashes'].items() if reference['token_hashes'].get(k)!=v]
            if mismatch:
                def raw_rows(path):
                    occurrences=Counter();result={}
                    for r in (json.loads(s) for s in path.read_text().splitlines()):
                        ph=r['rollout_prompt_hash']
                        result[f'{ph}:{occurrences[ph]}']=r['vllm_raw_response_token_ids']
                        occurrences[ph]+=1
                    return result
                expected=raw_rows(reference_path.parent/'epoch_001/rollout_data/1.jsonl')
                actual=raw_rows(out/'epoch_001/rollout_data/1.jsonl')
                first={key:next(i for i,(a,b) in enumerate(zip(expected[key],actual[key])) if a!=b)
                       for key in mismatch}
                save(out/'RAW_TOKEN_MISMATCH.json',dict(prompts=mismatch,first_token_offsets=first,
                    reference=str(reference_path)))
                raise RuntimeError(f'{name}: full-length routing workload differs on {len(mismatch)} prompts; no matched performance point reported')
        result['full_length_resident_raw_token_parity']=True
    save(out/'RESULT.json',result)
    print(f'[availability] audited stage={stage} arm={name} repeat={repeat+1} response_tokens={result["response_tokens"]}',flush=True)
    return result


def wait_current():
    last_message=0
    while True:
        state=json.loads((PREVIOUS/'STATUS.json').read_text())
        if state['status']=='WORKLOAD_AND_RESOURCE_PROFILES_COMPLETE':
            for name in ('vanilla','natural_f2','planned_f4'):
                report=json.loads((PREVIOUS/'profiles'/name/'RESULT.json').read_text())
                if not report['status'].startswith('COMPLETE'):
                    raise RuntimeError('Current resource evidence is not audited')
            save(ROOT/'PREREQUISITE_AUDIT.json',dict(current_queue=state,
                sensitivity=json.loads((SENSITIVITY/'SENSITIVITY_RESULT.json').read_text())['status']))
            print('[availability] existing workload/resource queue audited; starting expert correctness gates',flush=True)
            return
        if state['status']=='STOPPED_AT_RUNTIME_OR_AUDIT_ERROR':
            raise RuntimeError('Current resource queue needs repair before expert trials: '+str(state))
        save(ROOT/'STATUS.json',dict(status='WAITING_FOR_CURRENT_QUEUE',current=state,time=time.time()))
        if time.time()-last_message>=60:
            method=state.get('method','unknown')
            complete=len(list((PREVIOUS/'profiles'/method/'epoch_001/rollout_data').glob('*.jsonl')))
            print(f'[availability] waiting for existing queue: method={method} output_steps={complete}; no expert NPU arm launched',flush=True)
            last_message=time.time()
        time.sleep(20)


def summary():
    frozen_runtime=freeze_performance_runtime()
    rows={}
    for name in ARMS:
        cases=[json.loads((ROOT/f'performance/repeat_{r+1}/{name}/RESULT.json').read_text()) for r in range(3)]
        rows[name]=dict(repetitions=cases,**{key:dict(mean=statistics.mean(c[key] for c in cases),
            minimum=min(c[key] for c in cases),maximum=max(c[key] for c in cases))
            for key in ('Q','E','rollout_s','occupied_rank_s','released_rank_s')})
    save(ROOT/'RESULT.json',dict(status='COMPLETE_AUDITED',protocol=verify_inputs(),runtime=frozen_runtime,arms=rows,
        generalization='One constructed full-model workload, repeated three times; not independent-seed production quality evidence'))
    lines=['# Full-model expert availability comparison','',
        'vLLM 0.14.1, frozen common epoch0, seed0, F4, eager/TQ2, native sleep2.',
        'Each timed run generates exactly 262144 response tokens. Three repeated timings per mechanism.',
        'All arms passed short Full16 parity, two-step native sleep/wake, and full-length Resident raw-token parity.',
        'This constructed ignore-EOS study measures runtime mechanisms, not rollout reward.','',
        '| Mechanism | Rollout s | Response tokens/s | Tokens/rank-s | Released rank-s |',
        '| --- | --- | --- | --- | --- |']
    for name,row in rows.items():
        values=['{mean:.2f} [{minimum:.2f}, {maximum:.2f}]'.format(**row[k])
                for k in ('rollout_s','Q','E','released_rank_s')]
        lines.append('| '+name+' | '+' | '.join(values)+' |')
    lines.extend(['','Cells show mean and observed range, not a seed-level confidence interval.',
        'Retained ranks stay charged for the complete rollout window. Remote services stay charged until handback.',
        'Per-run token artifacts, source hashes, transfer counters and passive HBM/HCCS samples remain alongside each run.',''])
    (ROOT/'REPORT.md').write_text('\n'.join(lines))


def run():
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            prepare();wait_current()
            execute('reference','correctness')
            for name in ARMS:execute(name,'correctness')
            save(ROOT/'CORRECTNESS_PASS.json',dict(arms=list(ARMS),native_sleep_wake_steps=2,raw_token_parity=True))
            for repeat,order in enumerate(ORDERS):
                for name in order:execute(name,'performance',repeat)
            summary()
            save(ROOT/'STATUS.json',dict(status='COMPLETE_AUDITED',time=time.time()))
            print(f'[availability] all experiments audited; report={ROOT}/REPORT.md',flush=True)
        except Exception as exc:
            save(ROOT/'STATUS.json',dict(status='STOPPED_AT_RUNTIME_OR_AUDIT_ERROR',
                error=f'{type(exc).__name__}: {exc}',time=time.time()))
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','dry-run','run','summarize'))
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='run':run()
    elif args.action=='summarize':summary()
    else:
        for name in ('reference',*ARMS):
            out,env,command=launch_config(name,'correctness')
            print(json.dumps(dict(arm=name,out=str(out),env={k:env[k] for k in (
                'TASK_QUEUE_ENABLE','VLLM_ASCEND_ELASTIC_EXECUTION_MODE','VLLM_ROLLOUT_SLEEP_LEVEL',
                'VERL_ELASTIC_TAIL_VALIDATE_LEVEL_TOKENS')},command=command)))
