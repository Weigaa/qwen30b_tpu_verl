#!/usr/bin/env python3
"""Paired no-TailGuard extension; leave the completed Figure6 suite immutable."""
import argparse
from collections import Counter
import contextlib
from datetime import datetime, timezone
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
REFERENCE = Path('/data/adafloor_graph_results/mlsys_fig6_v014_graph_calibrated_20261017T134200Z')
SEEDS = (0, 2, 3)
OVERRIDES = dict(DYNAMIC_DISABLE_TAIL_GUARD='1', DYNAMIC_SHORT_STEP_CAP_ENABLE='0',
                 DYNAMIC_EXPECT_NO_RESPONSE_CAPS='1')


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


suite = module('tg_ablation_suite', REPO/'tools/run_mlsys_fig6.py')
quality = module('tg_ablation_quality', REFERENCE/'control/check_output_quality.py')


def read(path):
    return json.loads(Path(path).read_text())


def contract():
    original = read(REFERENCE/'protocol.json')
    if suite.protocol() != original:
        raise RuntimeError('Reference execution sources/inputs changed; do not mix versions')
    result = dict(original)
    result.update(experiment='Ada-P4 TailGuard ablation', policies=['planned_f4'],
        arms=3, measured_epochs=6, measured_steps=30,
        intervention=OVERRIDES, global_response_limit=16384,
        reference_root=str(REFERENCE), reference_protocol_sha256=suite.digest(REFERENCE/'protocol.json'),
        reference_receipts={str(s):suite.digest(REFERENCE/f'seed_{s}/planned_f4/ARM_PASS.json') for s in SEEDS},
        controller_source_sha256=suite.digest(Path(__file__)),
        quality_auditor_sha256=suite.digest(REFERENCE/'control/check_output_quality.py'),
        interpretation='Updated-policy two-epoch ablation; E1 identical assignment checked; E2 follows own updated checkpoint/history. Not token-identical parity or a frozen-policy cap-only microbenchmark.',
        artifacts='Fresh root, 3 new no-TG trajectories only; existing +TG records reused without rerun; protected common epoch0 untouched')
    return result


def pin(root):
    root.mkdir(parents=True, exist_ok=True)
    actual = contract()
    path = root/'protocol.json'
    if path.exists():
        if read(path) != actual:
            raise RuntimeError('Frozen ablation contract/source changed')
    else:
        suite.write_json(path, actual)
    return actual


def arm_env(root, seed):
    env = suite.arm_env(root, seed, 'planned_f4')
    env.update(OVERRIDES)
    env.pop('MODE1_PLAN_ONLY', None)
    env['RAY_TMPDIR'] = f'/tmp/tg_{seed}_{os.getpid()}'
    return env


def validate_disabled(plan):
    if len(plan) != 5 or {x['step'] for x in plan} != set(range(1, 6)):
        raise ValueError('Expected five unique planned steps')
    if any(x['tail_guard_enabled'] or x['tail_guard_response_cap'] != 16384 for x in plan):
        raise ValueError('TailGuard still active or global response limit changed')


def compare_initial_plan(new, old):
    validate_disabled(new)
    strip = lambda row: {k:v for k,v in row.items() if not k.startswith('tail_guard_')}
    if [strip(x) for x in new] != [strip(x) for x in old]:
        raise ValueError('Non-TailGuard E1 plan changed: assignments, floors, KV or graph buckets')


def plan_preflight(root):
    pin(root)
    output = root/'cpu_preflight'
    marker = output/'PREFLIGHT_PASS.json'
    if marker.exists():
        proof = read(marker)
        if proof['protocol_sha256'] != suite.digest(root/'protocol.json'):
            raise RuntimeError('Stale CPU preflight')
        for path, sha in proof['files'].items():
            if suite.digest(path) != sha:
                raise RuntimeError('CPU preflight artifact changed')
        return
    if output.exists():
        raise RuntimeError('Incomplete CPU preflight retained; inspect, do not overwrite')
    output.mkdir()
    env = arm_env(root, 0)
    env.update(MODE1_PLAN_ONLY='1', PLAN_DIR=str(output/'oracle'),
        BASELINE_DIRS=str(suite.COMMON/'epoch_000_mode0_probe'), REQUIRE_COMPACT_HISTORY='1',
        LENGTH_EMA_DECAY='0.3', VLLM_ASCEND_SHRINK_AWARE_TARGET_POLICY='planned',
        TAIL_GUARD_MIN_CAP='16384', TAIL_GUARD_DEFAULT_RATIO='999',
        TAIL_GUARD_RATIO_QUANTILE='1.0', EXPECT_NO_RESPONSE_CAPS='1',
        VLLM_ROLLOUT_SHRINK_AWARE_SHORT_STEP_CAP_ENABLE='0')
    command = ['bash', str(REPO/'run_mode1_local_length_sorted_e2e_adaptive_floor4.sh')]
    with (output/'planner.log').open('x') as log:
        subprocess.run(command, env=env, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
    old = REFERENCE/'seed_0/planned_f4/fig6/epoch_001_mode1_planned/oracle'
    compare_initial_plan(read(output/'oracle/length_sorted_rank_plan.json'), read(old/'length_sorted_rank_plan.json'))
    compare_initial_plan(read(output/'oracle/length_sorted_rank_plan_summary.json'), read(old/'length_sorted_rank_plan_summary.json'))
    if suite.digest(output/'oracle/length_sorted_train.parquet') != suite.digest(old/'length_sorted_train.parquet'):
        raise RuntimeError('E1 reordered dataset differs from existing +TG control')
    suite.write_json(marker, dict(status='PASS', no_npu_execution=True,
        protocol_sha256=suite.digest(root/'protocol.json'),
        same_e1_prompts_order_ranks_floors_kv_buckets=True,
        files={str(p):suite.digest(p) for p in (output/'oracle').iterdir() if p.is_file()}))
    print('[TailGuard] CPU preflight passed; E1 differs only in TailGuard fields', flush=True)


def audit_arm(root, seed):
    record = suite.parse_arm(root, seed, 'planned_f4')
    reference = suite.parse_arm(REFERENCE, seed, 'planned_f4')
    if reference != read(REFERENCE/f'seed_{seed}/planned_f4/ARM_PASS.json'):
        raise RuntimeError('Reference raw result/receipt mismatch')
    loads = []
    for number, epoch in enumerate(record['epochs'], 1):
        ep = Path(epoch['epoch_dir'])
        plan = read(ep/'oracle/length_sorted_rank_plan_summary.json')
        validate_disabled(plan)
        actual_caps = suite.tailguard_caps(ep)
        if set(actual_caps.values()) != {16384}:
            raise RuntimeError('Actual per-rank no-TG sampling cap mismatch')
        if number == 1:
            old = Path(reference['epochs'][0]['epoch_dir'])/'oracle'
            for name in ('length_sorted_rank_plan.json','length_sorted_rank_plan_summary.json'):
                compare_initial_plan(read(ep/'oracle'/name), read(old/name))
            if suite.digest(ep/'oracle/length_sorted_train.parquet') != suite.digest(old/'length_sorted_train.parquet'):
                raise RuntimeError('E1 dataset differs')
        log = next((ep/'logs').glob('*.txt'))
        text = suite.ANSI.sub('', log.read_text(errors='replace'))
        checkpoint = (suite.COMMON/'epoch_000_mode0_probe/checkpoints/qwen3moe_for_eagle3/global_step_5'
            if number == 1 else Path(record['epochs'][0]['epoch_dir'])/'checkpoints/qwen3moe_for_eagle3/global_step_5')
        ranks = {int(x) for x in re.findall(r'\[Rank (\d+)\] Loaded sharded model checkpoint from '+re.escape(str(checkpoint)), text)}
        if ranks != set(range(16)):
            raise RuntimeError('Incomplete actual checkpoint load chain')
        loads.append(dict(epoch=number, checkpoint=str(checkpoint), ranks=sorted(ranks), log_sha256=suite.digest(log)))
    if record['prompt_hash'] != reference['prompt_hash']:
        raise RuntimeError('No-TG and +TG global prompt cohorts differ')
    with contextlib.redirect_stdout(io.StringIO()):
        quality.check(root)
    q = read(root/'analysis_eval/INCREMENTAL_OUTPUT_QUALITY.json')
    selected = [x for x in q['steps'] if x['seed'] == seed]
    if len(selected) != 10 or any(x['quality_review_needed'] for x in selected):
        raise RuntimeError('Completed outputs need quality inspection before next seed')
    if any(x['raw_cap'] != 16384 or x['synthetic_first_pad_eos_excluded'] for x in selected):
        raise RuntimeError('No-TG output cap/work accounting mismatch')
    return dict(status='PASS', seed=seed, record=record, reference=reference,
        checkpoint_loads=loads, steps=10, responses=5120, full_rank_step_audits=160,
        actual_checkpoint_loads=32, protocol_sha256=suite.digest(root/'protocol.json'),
        e1_plan_identical_except_tailguard=True, no_npu_rerun=True,
        cap_boundary_responses=sum(x['mask_at_or_above_raw_cap'] for x in selected),
        quality_source_sha256=suite.digest(root/'analysis_eval/INCREMENTAL_OUTPUT_QUALITY.json'))


def summarize(root):
    rows = [read(root/f'seed_{s}/planned_f4/ARM_PASS.json') for s in SEEDS
            if (root/f'seed_{s}/planned_f4/ARM_PASS.json').exists()]
    paired = []
    for row in rows:
        new, old = row['record'], row['reference']
        paired.append(dict(seed=row['seed'], without_tailguard=new, with_tailguard=old,
            tailguard_rollout_reduction_pct=100*(1-old['rollout_s']/new['rollout_s']),
            tailguard_reward_delta_pp=100*(old['reward']-new['reward']),
            no_tg_cap_boundary_responses=row['cap_boundary_responses']))
    stats = {}
    for name in ('without_tailguard','with_tailguard'):
        stats[name] = {}
        for key in ('rollout_s','response_tokens_s','reward','mean_length','released_rank_s'):
            values = [x[name][key] for x in paired]
            if values:
                stats[name][key] = dict(mean=statistics.mean(values), sample_sd=statistics.stdev(values) if len(values)>1 else None)
    result = dict(complete=len(rows)==3, completed_seeds=[x['seed'] for x in rows],
        protocol_sha256=suite.digest(root/'protocol.json'), paired=paired, aggregate=stats,
        statistical_unit='mean of two sequential RL epochs within seed; n=3 seeds, sample SD ddof1',
        no_equivalence_or_noninferiority_claim_from_small_reward_difference=True,
        placement='Dedicated TailGuard ablation table/figure; Figure6 remains the main method comparison.')
    if len(paired)==3:
        result['paired_seed_intervals'] = {}
        for key in ('rollout_s','reward'):
            differences = [x['with_tailguard'][key]-x['without_tailguard'][key] for x in paired]
            mean=statistics.mean(differences);half=4.30265273*statistics.stdev(differences)/(3**0.5)
            result['paired_seed_intervals'][key] = dict(with_minus_without_mean=mean, ci95=[mean-half,mean+half])
    suite.write_json(root/'analysis_eval/summary.json', result)
    if result['complete']:
        suite.write_json(root/'TAILGUARD_ABLATION_PASS.json', dict(status='PASS',trajectories=3,epochs=6,steps=30,responses=15360,summary_sha256=suite.digest(root/'analysis_eval/summary.json')))
    print(json.dumps(result, indent=2), flush=True)


def run(root, seed):
    pin(root)
    if seed != 0:
        previous = SEEDS[SEEDS.index(seed)-1]
        review = read(root/f'seed_{previous}/SEED_REVIEW_PASS.json')
        if (not review.get('approved') or review['next_seed'] != seed
                or review['protocol_sha256'] != suite.digest(root/'protocol.json')
                or review['evidence_sha256'] != suite.digest(root/f'seed_{previous}/planned_f4/ARM_PASS.json')):
            raise RuntimeError('Previous seed requires retained explicit results review')
    arm = root/f'seed_{seed}/planned_f4'
    if (arm/'ARM_PASS.json').exists():
        raise RuntimeError('Completed evidence already exists; no rerun')
    if (arm/'fig6').exists():
        raise RuntimeError('Partial result retained; inspect before recovery, no automatic retry')
    plan_preflight(root)
    if shutil.disk_usage(root).free < 120*1024**3:
        raise RuntimeError('Need120GiB free for both private epoch checkpoints; no threshold reduction')
    subprocess.run([sys.executable,str(REPO/'tools/build_camem_lifecycle.py')],cwd=REPO,check=True)
    arm.mkdir(parents=True,exist_ok=True)
    env=arm_env(root,seed);command=suite.arm_command(seed,'planned_f4')
    for key in ('XDG_CACHE_HOME','TORCHAIR_CACHE_HOME','TRITON_CACHE_DIR','ASCEND_CACHE_PATH','ASCEND_WORK_PATH','RAY_TMPDIR'):
        Path(env[key]).mkdir(parents=True,exist_ok=True)
    suite.write_json(arm/'launch.json',dict(command=command,env={k:v for k,v in env.items() if k.startswith(('VLLM_','VERL_','FAIR_','ADAFLOOR_','DYNAMIC_')) or k in ('HCCL_BUFFSIZE','TASK_QUEUE_ENABLE','PYTORCH_NPU_ALLOC_CONF')}))
    print(f'[TailGuard] START seed={seed}; two RL epochs; no automatic next seed',flush=True)
    with (arm/'driver.log').open('x') as log:
        code=subprocess.run(command,env=env,cwd=REPO,stdout=log,stderr=subprocess.STDOUT).returncode
    if code:
        suite.write_json(arm/'FAILED.json',dict(exit_code=code,checkpoints_retained=True,automatic_retry=False))
        raise RuntimeError('Child/validation failed; original artifacts retained')
    for path in sorted((arm/'fig6').glob('epoch_*/rollout_data/*.jsonl')):
        subprocess.run(['gzip','-1','--',str(path)],check=True)
    evidence=audit_arm(root,seed)
    suite.write_json(arm/'ARM_PASS.json',evidence)
    shutil.rmtree(arm/'cache',ignore_errors=True)
    shutil.rmtree(env['RAY_TMPDIR'],ignore_errors=True)
    suite.write_json(root/f'seed_{seed}/SEED_COMPLETE_PENDING_REVIEW.json',dict(seed=seed,automatic_next_seed=False,evidence_sha256=suite.digest(arm/'ARM_PASS.json')))
    summarize(root)


def approve(root,seed):
    pin(root)
    record=root/f'seed_{seed}/planned_f4/ARM_PASS.json'
    if audit_arm(root,seed)['record'] != read(record)['record']:
        raise RuntimeError('Retained results changed')
    if seed==3:
        raise ValueError('Last seed has no next-seed approval; use summarize')
    path=root/f'seed_{seed}/SEED_REVIEW_PASS.json'
    if path.exists():raise RuntimeError('Review is immutable')
    suite.write_json(path,dict(approved=True,reviewed_seed=seed,next_seed=SEEDS[SEEDS.index(seed)+1],
        reviewed_at_utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=suite.digest(root/'protocol.json'),
        evidence_sha256=suite.digest(record),note='Explicit results review, not automatic approval on launch or partial progress.'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('dry-run','plan','run','summarize','approve-reviewed-seed'))
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--seed',type=int,choices=SEEDS,default=0)
    args=parser.parse_args()
    if args.action=='dry-run':
        print(json.dumps(dict(protocol=contract(),command=suite.arm_command(args.seed,'planned_f4'),intervention=OVERRIDES),indent=2))
    elif args.action=='plan':plan_preflight(args.root)
    elif args.action=='run':run(args.root,args.seed)
    elif args.action=='approve-reviewed-seed':approve(args.root,args.seed)
    else:summarize(args.root)


if __name__=='__main__':
    main()
