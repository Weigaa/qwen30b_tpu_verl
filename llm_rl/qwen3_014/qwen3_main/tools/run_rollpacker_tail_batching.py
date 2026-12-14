#!/usr/bin/env python3
"""Run only RollPacker tail batching on the AdaFloor paper's 0.14 graph backend."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from datetime import datetime

import run_mlsys_fig6 as fig6


REFERENCE = Path('/data/adafloor_graph_results/mlsys_fig6_v014_graph_calibrated_20261017T134200Z')
TRAIN = Path('/data/deepscaler/train.parquet')
TEST = Path('/data/deepscaler/test.parquet')


def setup(root, seed, short_cap=50):
    out = root / f'seed_{seed}'
    env = fig6.arm_env(root, seed, 'vanilla')
    env.update(
        FAIR_OUTPUT_ROOT=str(out), FAIR_RUN_NAME='rollpacker',
        DYNAMIC_START_EPOCH='1', DYNAMIC_TOTAL_EPOCHS='3', DYNAMIC_TRAIN_STEPS='5',
        FAIR_DATASET_FRACTION='0.005', TRAIN_FILE=str(TRAIN), TEST_FILE=str(TEST),
        VERL_ROLLPACKER_TAIL_BATCHING='1', GIT_TRACK_RUN_LOGS='0',
        HCCL_IF_BASE_PORT='12000', VERL_HCCL_IF_BASE_PORT_START='12000',
        VERL_HCCL_IF_BASE_PORT_BLOCK='16384', RAY_TMPDIR=f'/data/rp_{seed}_{os.getpid()}',
        XDG_CACHE_HOME=str(out/'cache/xdg'), TORCHAIR_CACHE_HOME=str(out/'cache/torchair'),
        TRITON_CACHE_DIR=str(out/'cache/triton'), ASCEND_CACHE_PATH=str(out/'cache/ascend'),
        ASCEND_WORK_PATH=str(out/'cache/work'),
    )
    cmd = fig6.arm_command(seed, 'vanilla')
    cmd[1:3] = [str(fig6.REPO/'run_baseline_vanilla_epoch1_2_from_common_epoch0.sh')]
    cmd.remove('trainer.save_freq=5')  # The wrapper saves only the epoch-1 resume point.
    cmd.append(f'actor_rollout_ref.rollout.max_num_seqs={short_cap}')
    cmd.extend(['actor_rollout_ref.rollout.temperature=0.9', 'actor_rollout_ref.rollout.top_p=0.9',
                'actor_rollout_ref.rollout.top_k=50',
                '+ray_kwargs.ray_init.runtime_env.env_vars.VERL_ROLLPACKER_TAIL_BATCHING="1"'])
    return out, cmd, env


def validate(out, seed):
    spec = json.loads((out/'launch.json').read_text())
    schedule = spec.get('max_num_seqs_by_step', [32]*5)
    if schedule not in ([32]*5, [50]*4+[32]):
        raise RuntimeError(f'invalid RollPacker concurrency schedule: {schedule}')
    baseline = json.loads((REFERENCE/f'seed_{seed}/vanilla/ARM_PASS.json').read_text())
    epochs = []
    cold_start = spec.get('cold_start', False)
    start_time = None
    for epoch in ((0, 1, 2) if cold_start else (1, 2)):
        directory = out/'rollpacker'/f'epoch_{epoch:03d}_mode0_vanilla'
        record = fig6.parse_epoch(directory, rollpacker_short_cap=schedule[0])
        runtime = fig6.json_records(directory, 'MODE1_STEP_RUNTIME_AUDIT ')
        if 'max_num_seqs_by_step' in spec and any(
            row.get('rollpacker_scheduler_cap') != schedule[row['step']-1]
            or not 0 < row.get('peak_local_full_decode', 0) <= row.get('peak_local_scheduled', 0) <= schedule[row['step']-1]
            for row in runtime
        ):
            raise RuntimeError('missing or invalid RollPacker concurrency audit')
        if record['prompt_hash'] != baseline['epochs'][max(epoch-1, 0)]['prompt_hash']:
            raise RuntimeError('RollPacker prompt pool differs from the main experiment')
        logs = '\n'.join(p.read_text(errors='replace') for p in (directory/'logs').glob('*.txt'))
        if cold_start:
            if epoch == 0 and ('Load from checkpoint folder:' in logs or 'Resuming from ' in logs):
                raise RuntimeError('cold epoch 0 unexpectedly resumed post-training')
            if epoch:
                prior = out/'rollpacker'/f'epoch_{epoch-1:03d}_mode0_vanilla/checkpoints/qwen3moe_for_eagle3/global_step_5'
                if f'Load from checkpoint folder: {prior}' not in logs:
                    raise RuntimeError('cold experiment did not resume its own preceding epoch')
            from verl.utils.rollpacker_tail_batching import STATIC_K8
            if epoch == 0:
                plans = re.findall(r'ROLLPACKER_BUCKETS step=(\d+) sizes=(\[[0-9, ]+\])', logs)
                if any(json.loads(a) != STATIC_K8[schedule[int(s)-1]] for s, a in plans):
                    raise RuntimeError('cold first epoch did not use the declared static buckets')
            started = re.findall(r'^\[run\] start_time=(\S+)', logs, re.M)
            ended = re.findall(r'^\[run\] end_time=(\S+) exit_code=0', logs, re.M)
            if len(started) != 1 or len(ended) != 1:
                raise RuntimeError('missing cold epoch wall clock bounds')
            step_times = [
                float(t) for t in re.findall(r'(?<!\S)timing_s/step:([\d.]+)', logs)
            ]
            if len(step_times) != 5 or any(t <= 0 for t in step_times):
                raise RuntimeError('missing measured end-to-end step durations')
            record['training_step_s'] = step_times
            begun, finished = datetime.fromisoformat(started[0]), datetime.fromisoformat(ended[0])
            if start_time is None:
                start_time = begun
            record['launch_wall_s'] = (finished-begun).total_seconds()
            record['cumulative_launch_wall_s'] = (finished-start_time).total_seconds()
        rounds = re.findall(r'ROLLPACKER_ROUND step=(\d+) kind=(\w+) prompts=(\d+) responses=(\d+)', logs)
        expected = [(str(i), 'short', '40', '20') for i in range(1, 5)] + [('5', 'long', '32', '16')]
        if rounds != expected or record['released_rank_s'] != 0:
            raise RuntimeError(f'invalid cycle or nonzero rank release: {rounds}')
        commits = re.findall(r'ROLLPACKER_COMMIT step=(\d+) kept=(\d+) deferred_total=(\d+)', logs)
        if commits != [(str(i), '512', str(8*i)) for i in range(1, 5)]:
            raise RuntimeError(f'invalid retained/deferred counts: {commits}')
        audits = fig6.json_records(directory, 'ROLLPACKER_SHORT ')
        if len(audits) != 64 or {(a['step'], a['rank']) for a in audits} != {
            (i, rank) for i in range(1, 5) for rank in range(16)
        }:
            raise RuntimeError('missing unique per-rank short-round records')
        for row in audits:
            if row['submitted'] != 50 or row['finished'] + row['aborted'] != 50:
                raise RuntimeError(f'candidate accounting broken: {row}')
        for key in ('submitted', 'retained', 'finished', 'aborted', 'retained_tokens',
                    'discarded_finished_tokens', 'discarded_partial_tokens'):
            record['short_' + key] = sum(a[key] for a in audits)
        if record['short_retained'] != 4*512:
            raise RuntimeError('incorrect total of retained candidates')
        record['per_step'] = []
        for step in range(1, 6):
            length_file = directory/f'rollout_length/length_{step}.txt'
            tokens = sum(int(n) for n in length_file.read_text().split())
            local = [a for a in audits if a['step'] == step]
            if local and (sum(a['retained'] for a in local) != 512
                          or sum(a['retained_tokens'] for a in local) != tokens):
                raise RuntimeError('raw kept-token audit disagrees with trainer response lengths')
            seconds = record['step_seconds'][step-1]
            peak = [row['peak_local_full_decode'] for row in runtime
                    if row['step'] == step and 'peak_local_full_decode' in row]
            record['per_step'].append(dict(step=step, kind='short' if local else 'long',
                scheduler_cap=schedule[step-1], full_decode_rank_peaks=sorted(peak),
                seconds=seconds, response_tokens=tokens, response_tokens_s=tokens/seconds,
                aborted=sum(a['aborted'] for a in local),
                discarded_tokens=sum(a['discarded_partial_tokens']+a['discarded_finished_tokens'] for a in local)))
        epochs.append(record)
    tokens = sum(e['response_tokens'] for e in epochs)
    seconds = sum(e['rollout_s'] for e in epochs)
    reference = {}
    for arm in ('vanilla', 'lengthsort_guard', 'planned_f4'):
        src = json.loads((REFERENCE/f'seed_{seed}'/arm/'ARM_PASS.json').read_text())
        reference[arm] = {k: src[k] for k in ('rollout_s', 'response_tokens_s', 'reward', 'response_tokens')}
    result = dict(seed=seed, epochs=epochs, response_tokens=tokens, rollout_s=seconds,
                  response_tokens_s=tokens/seconds, occupied_rank_s=seconds*16,
                  response_tokens_per_occupied_rank_s=tokens/(seconds*16),
                  reward=sum(e['reward'] for e in epochs)/len(epochs), references=reference)
    if cold_start:
        result.update(cold_start=True, cumulative=[])
        for i, e in enumerate(epochs, 1):
            wall = sum(sum(x['training_step_s']) for x in epochs[:i])
            roll = sum(x['rollout_s'] for x in epochs[:i])
            work = sum(x['response_tokens'] for x in epochs[:i])
            result['cumulative'].append(dict(updates=5*i, training_steps_s=wall,
                launch_wall_s=e['cumulative_launch_wall_s'], rollout_s=roll,
                response_tokens=work, response_tokens_s=work/roll,
                response_tokens_per_occupied_rank_s=work/(16*roll)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('dry-run', 'run', 'validate'))
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=0, choices=fig6.SEEDS)
    parser.add_argument('--short-cap', type=int, choices=(32, 50), default=50)
    parser.add_argument('--cold-start', action='store_true')
    parser.add_argument('--after-fig6', type=Path, help='require the completed matched Figure 6 run before cold start')
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_relative_to(Path('/data/adafloor_graph_results')):
        parser.error('output must be beneath /data/adafloor_graph_results')
    out, cmd, env = setup(root, args.seed, args.short_cap)
    env.pop('ROLLPACKER_COLD_START', None)
    if args.cold_start:
        if not root.name.startswith('rollpacker_tail_batching_cold_') or args.short_cap != 50:
            parser.error('cold study requires a dedicated rollpacker_tail_batching_cold_* root and cap50')
        env.update(ROLLPACKER_COLD_START='1', DYNAMIC_START_EPOCH='0',
                   DISTCP_PATH='/data/Qwen3-30B-A3B_megatron',
                   MODEL_PATH='/data/Qwen3-30B-A3B')
    spec = dict(seed=args.seed, content='four short rounds plus one long round in each of two epochs',
                dataset=str(TRAIN), dataset_fraction=0.005, common_epoch0=str(fig6.COMMON),
                reference=str(REFERENCE), ep=16, batch_size=32, responses=16, short=[40, 20],
                max_num_seqs_by_step=[args.short_cap]*4+[32],
                graph='FULL_DECODE_ONLY', native_sleep=2, task_queue=1, max_response_length=16384,
                graph_buckets='K8 minimum predicted padding, historical lengths and actual static placement; no forecast-based scheduling',
                hccl_base_port=env['VERL_HCCL_IF_BASE_PORT_START'], ray_tmp=env['RAY_TMPDIR'],
                may_release_ranks=False, command=cmd,
                settings={k: v for k, v in env.items() if k.startswith(('FAIR_', 'DYNAMIC_', 'VERL_', 'VLLM_'))})
    if args.cold_start:
        spec.update(cold_start=True, epochs=[0,1,2], common_epoch0=None,
                    content='four short rounds plus one long round in each of three epochs',
                    initial_distcp=env['DISTCP_PATH'],
                    graph_buckets='static K8 in epoch 0, history-adaptive K8 from this run only thereafter')
    if args.action == 'dry-run':
        print(json.dumps(spec, indent=2))
        return
    if args.action == 'run':
        if not args.cold_start and args.seed != 0 and not (root/f'seed_{fig6.SEEDS[fig6.SEEDS.index(args.seed)-1]}'/'PASS.json').is_file():
            raise RuntimeError('finish and validate the previous seed before launching this seed')
        if args.after_fig6:
            from continue_rollpacker_tail_batching import room_for_next_seed
            previous = args.after_fig6.resolve(strict=True)
            summary = json.loads((previous/'comparison.json').read_text())
            if (not args.cold_start or not previous.is_relative_to(Path('/data/adafloor_graph_results'))
                    or not previous.name.startswith('rollpacker_tail_batching_')
                    or not summary['complete'] or summary['seeds'] != list(fig6.SEEDS)):
                raise RuntimeError('Figure 6 comparison is not complete')
            room_for_next_seed(previous, fig6.SEEDS[-1])
        if shutil.disk_usage(root.parent).free < 70 * 1024**3:
            raise RuntimeError('insufficient free space for the one intermediate checkpoint')
        npu = subprocess.check_output(['npu-smi', 'info'], text=True)
        if npu.count('No running processes found in NPU') != 8:
            raise RuntimeError('expected all eight dual-die NPU cards idle')
        if not args.cold_start and not (fig6.COMMON/'DO_NOT_DELETE_COMMON_EPOCH0_CHECKPOINT').is_file():
            raise RuntimeError('missing protected common epoch0')
        if args.cold_start and not Path(env['DISTCP_PATH']).is_dir():
            raise RuntimeError('missing initial pretrained Megatron weights')
        out.mkdir(parents=True, exist_ok=False)
        for path in (TRAIN, TEST):
            spec[str(path)+'_sha256'] = fig6.digest(path)
        for rel in ('tools/run_rollpacker_tail_batching.py', 'tools/aclgraph_bucket_plan.py',
                    'vllm_ascend/worker/model_runner_v1.py', 'run_baseline_vanilla_epoch1_2_from_common_epoch0.sh',
                    'verl/workers/config/rollout.py',
                    'tools/build_vanilla_aclgraph_bucket_plan.py',
                    'verl/trainer/ppo/ray_trainer.py', 'verl/utils/rollpacker_tail_batching.py',
                    'verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py', 'vllm/v1/engine/llm_engine.py'):
            spec[rel+'_sha256'] = fig6.digest(fig6.REPO/rel)
        fig6.write_json(out/'launch.json', spec)
        print(f'RollPacker seed={args.seed} logs under {out}', flush=True)
        subprocess.run(cmd, cwd=fig6.REPO, env=env, check=True)
    result = validate(out, args.seed)
    fig6.write_json(out/'PASS.json', result)
    print(f"PASS seed={args.seed} Q={result['response_tokens_s']:.2f}; see {out/'PASS.json'}", flush=True)


if __name__ == '__main__':
    main()
