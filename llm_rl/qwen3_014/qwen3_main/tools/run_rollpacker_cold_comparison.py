#!/usr/bin/env python3
"""Run matched seed-0 cold trajectories after the Figure 6 experiments."""
import argparse
from datetime import datetime
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time

import run_rollpacker_tail_batching as rp
from continue_rollpacker_tail_batching import room_for_next_seed
from run_mlsys_fig6 import digest, parse_epoch, tailguard_caps, validate_response_lengths, write_json


REPO = rp.fig6.REPO
SEED = 0


def run_logged(cmd, env, log):
    print(f'Launching {log.stem}', flush=True)
    with log.open('x') as f:
        f.write(f'# {shlex.join(map(str, cmd))}\n')
        f.flush()
        start = time.monotonic()
        subprocess.run(cmd, cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
        return time.monotonic() - start


def config(root, role):
    policy = 'planned_f4' if role in ('planned_f4', 'rollpacker_then_planned_f4') else 'vanilla'
    env = rp.fig6.arm_env(root, SEED, policy)
    env.update(TRAIN_FILE=str(rp.TRAIN), TRAIN_FILE_ORIG=str(rp.TRAIN), TEST_FILE=str(rp.TEST),
               COMMON_EPOCH0_ROOT=str(root/'common_v014'),
               FAIR_DATASET_FRACTION='0.005', DYNAMIC_DATASET_FRACTION='0.005',
               RAY_TMPDIR=f'/data/rc_{role[:3]}_{os.getpid()}',
               HCCL_IF_BASE_PORT='12000', VERL_HCCL_IF_BASE_PORT_START='12000',
               VERL_HCCL_IF_BASE_PORT_BLOCK='16384', COLD_CONTROLS_NO_FINAL_CHECKPOINT='1')
    for key in ('ROLLPACKER_COLD_START', 'SAVE_DRAFT_HIDDEN_ENABLE', 'FAIR_DRY_RUN'):
        env.pop(key, None)
    if role == 'rollpacker_then_planned_f4':
        arm = root/f'seed_{SEED}'/role
        env.update(COMMON_EPOCH0_ROOT=str(root/'rollpacker_v014'), FAIR_OUTPUT_ROOT=str(arm),
                   RAY_TMPDIR=f'/data/rc_hyb_{os.getpid()}')
        for key, subdir in [('XDG_CACHE_HOME','xdg'),('TORCHAIR_CACHE_HOME','torchair'),
                            ('TRITON_CACHE_DIR','triton'),('ASCEND_CACHE_PATH','ascend'),
                            ('ASCEND_WORK_PATH','work')]:
            env[key] = str(arm/'cache'/subdir)
    cmd = rp.fig6.arm_command(SEED, policy)
    if role in ('common', 'vanilla'):
        cmd[1:3] = [str(REPO/('run_mode0_no_shrink_baseline.sh' if role == 'common'
                               else 'run_baseline_vanilla_epoch1_2_from_common_epoch0.sh'))]
        cmd.remove('trainer.save_freq=5')
        cmd += ['actor_rollout_ref.rollout.temperature=0.9', 'actor_rollout_ref.rollout.top_p=0.9',
                'actor_rollout_ref.rollout.top_k=50']
    if role == 'common':
        epoch = root/'common_v014'/'epoch_000_mode0_probe'
        env.update(OUTPUT_ROOT=str(root), OUTPUT_SUBDIR=str(epoch.relative_to(root)), RECORD_DIR=str(epoch),
                   TRAINER_TOTAL_EPOCHS='1', DATA_SHUFFLE='False', DATASET_FRACTION='0.005',
                   TRAIN_BATCH_SIZE='32', MAX_PROMPT_LENGTH='1024', MAX_RESPONSE_LENGTH='16384',
                   MAX_RESPONSE_LEN='16384', ROLLOUT_MAX_NUM_SEQS='32', ROLLOUT_N='16',
                   ROLLOUT_MAX_NUM_BATCHED_TOKENS='17408', ROLLOUT_GPU_MEMORY_UTILIZATION='0.9',
                   SAVE_CKPT_ENABLE='1')
        cmd += ['trainer.total_training_steps=5', 'trainer.resume_mode=disable', 'trainer.save_freq=5',
                '++actor_rollout_ref.rollout.rollpacker_static_buckets=true',
                '++actor_rollout_ref.rollout.aclgraph_bucket_count=8',
                '+actor_rollout_ref.rollout.engine_kwargs.vllm.num_gpu_blocks_override=2975']
    return cmd, env


def epoch_metrics(record, *, expected_resume=None, verify_resume=False):
    directory = Path(record['epoch_dir'])
    logs = [p.read_text(errors='replace') for p in (directory/'logs').glob('*.txt')]
    text, = [t for t in logs if '=> rollout_output_time_s:' in t]
    if verify_resume:
        resumed = re.findall(r'Load from checkpoint folder: (\S+)', text)
        if resumed != ([] if expected_resume is None else [str(expected_resume)]):
            raise RuntimeError(f'incorrect checkpoint chain in {directory}: {resumed}')
    begin, = re.findall(r'^\[run\] start_time=(\S+)', text, re.M)
    end, = re.findall(r'^\[run\] end_time=(\S+) exit_code=0', text, re.M)
    steps = [float(t) for t in re.findall(r'(?<!\S)timing_s/step:([\d.]+)', text)]
    if len(steps) != 5 or any(t <= 0 for t in steps):
        raise RuntimeError(f'invalid end-to-end timing in {directory}')
    return dict(record, training_step_s=steps, launch_wall_s=(
        datetime.fromisoformat(end)-datetime.fromisoformat(begin)).total_seconds())


def occupy(record, planned):
    if not planned:
        return [16*record['rollout_s']]*2
    p = REPO/'analysis_eval/mlsys2027_two_metrics_v2/analyze_rank_time.py'
    spec = importlib.util.spec_from_file_location('cold_rank_time', p)
    analyzer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analyzer)
    path = Path(record['epoch_dir'])
    caps = tailguard_caps(path)
    config = json.loads(Path('/data/Qwen3-30B-A3B/generation_config.json').read_text())
    eos = config['eos_token_id']
    first_pad_is_eos = config.get('pad_token_id') in (eos if isinstance(eos, list) else [eos])
    audits = rp.fig6.json_records(path, 'MODE1_STEP_RUNTIME_AUDIT ')
    quality = {}
    for s, cap in caps.items():
        lengths = list(map(int, (path/f'rollout_length/length_{s}.txt').read_text().split()))
        tokens, _ = validate_response_lengths(lengths, cap, first_pad_is_eos)
        members = [r for r in audits if r['step'] == s]
        quality[s] = dict(responses=len(lengths), response_tokens=tokens,
                          no_nonfull_decode_verified=all(r['full_iterations'] > 0 and
                              r['eager_iterations'] == r['global_prefill_iterations'] for r in members),
                          preemptions=sum(r['preemptions'] for r in members))
    accounting = analyzer.parse_epoch(record, quality)
    return [sum(s['occupied_rank_s_bounds'][i] for s in accounting['steps']) for i in (0, 1)]


def summarize(epochs, occupied, driver_seconds):
    result = []
    for i in range(1, 4):
        part = epochs[:i]
        work = sum(e['response_tokens'] for e in part)
        roll = sum(e['rollout_s'] for e in part)
        held = [sum(e[j] for e in occupied[:i]) for j in (0, 1)]
        result.append(dict(updates=i*5, training_step_s=sum(sum(e['training_step_s']) for e in part),
                           trainer_launch_s=sum(e['launch_wall_s'] for e in part), rollout_s=roll,
                           response_tokens=work, response_tokens_s=work/roll,
                           occupied_rank_s_bounds=held,
                           efficiency_tokens_per_rank_s_bounds=[work/held[1],work/held[0]],
                           mean_reward=sum(e['reward'] for e in part)/i))
    return dict(epochs=epochs, cumulative=result, driver_wall_s=driver_seconds)


def checkpoint(path):
    located = path/'checkpoints/qwen3moe_for_eagle3/global_step_5'
    if not (located/'actor/dist_ckpt/.metadata').is_file() or len(list((located/'actor/dist_ckpt').glob('*.distcp'))) != 32:
        raise RuntimeError(f'missing complete 32-shard checkpoint: {located}')
    return located


def clear(path, root):
    if path.resolve() != path or not path.is_relative_to(root) or path.name != 'global_step_5':
        raise RuntimeError(f'refusing to clean {path}')
    shutil.rmtree(path)
    print(f'Cleaned consumed study checkpoint {path}', flush=True)


def stage_branch(source, destination):
    root = source.parents[5]
    expected = root/'seed_0/rollpacker/epoch_000_mode0_vanilla'
    if (root.parent != Path('/data/adafloor_graph_results')
            or not root.name.startswith('rollpacker_tail_batching_cold_')
            or source != checkpoint(expected)
            or destination.parent != Path('/dev/shm')
            or not destination.name.startswith('adafloor_cold_hybrid_')
            or not destination.is_dir() or any(destination.iterdir())):
        raise RuntimeError('refusing unexpected cold branch checkpoint paths')
    size = sum(p.stat().st_size for p in source.rglob('*') if p.is_file())
    if shutil.disk_usage(destination).free < size + 8*1024**3:
        raise RuntimeError('insufficient host buffer for the hybrid checkpoint')
    target = destination/'checkpoints/qwen3moe_for_eagle3/global_step_5'
    shutil.copytree(source, target)
    checkpoint(destination)
    print(f'Staged RollPacker epoch-0 checkpoint at {target}', flush=True)


def publish_shared(common, history, shared):
    common.mkdir(exist_ok=True)
    history_file = history/'offline_planning_history.json'
    payload = json.loads(history_file.read_text())
    if payload['prompt_count'] != 160 or payload['responses_per_prompt'] != 16 or payload['steps'] != 5:
        raise RuntimeError(f'incomplete source history: {history_file}')
    (shared/'.PRESERVE_COMMON_EPOCH0').touch()
    (common/'DO_NOT_DELETE_COMMON_EPOCH0_CHECKPOINT').write_text('Shared only by the cold comparison arms.\n')
    (common/'reuse.env').write_text(''.join(f'export {name}={shlex.quote(str(path))}\n' for name,path in
        [('DYNAMIC_INITIAL_BASELINE_DIR',history),('DYNAMIC_INITIAL_RESUME_CKPT',shared),
         ('BASELINE_INITIAL_RESUME_CKPT',shared)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run','dry-run','stage-branch'])
    parser.add_argument('--root', type=Path)
    parser.add_argument('--after-fig6', type=Path)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--destination', type=Path)
    args = parser.parse_args()
    if args.action == 'stage-branch':
        if args.source is None or args.destination is None:
            parser.error('stage-branch requires source and destination')
        stage_branch(args.source.resolve(strict=True), args.destination.resolve(strict=True))
        return
    if args.root is None or args.after_fig6 is None:
        parser.error('run and dry-run require root and after-fig6')
    root, fig6_run = args.root.resolve(), args.after_fig6.resolve()
    if root.parent != Path('/data/adafloor_graph_results') or not root.name.startswith('rollpacker_tail_batching_cold_'):
        parser.error('expected a separate cold experiment root')
    commands = {r:config(root,r) for r in ('common','vanilla','planned_f4','rollpacker_then_planned_f4')}
    rollpacker_cmd = [sys.executable, '-u', 'tools/run_rollpacker_tail_batching.py', 'run',
                      '--root', str(root), '--cold-start']
    protocol = dict(seed=SEED, updates=[5,10,15], cold_backend='v0.14 FULL_DECODE_ONLY/TQ1/native sleep2',
                    initial_distcp='/data/Qwen3-30B-A3B_megatron',
                    cold_history='static eight graph sizes in epoch 0, own measured history thereafter',
                    first_epoch='shared measured verl EP16 epoch for verl and Ada-P4',
                    hybrid='RollPacker epoch 0 shared with its pure arm, then Ada-P4 epochs 1 and 2',
                    figure6=str(fig6_run), commands={**{r:c for r,(c,_) in commands.items()},
                                                      'rollpacker_tail_batching':rollpacker_cmd})
    if args.action == 'dry-run':
        print(json.dumps(protocol, indent=2))
        return
    report = json.loads((fig6_run/'comparison.json').read_text())
    if not report['complete'] or report['seeds'] != list(rp.fig6.SEEDS):
        raise RuntimeError('waiting for all Figure 6 seeds to pass')
    room_for_next_seed(fig6_run, rp.fig6.SEEDS[-1])
    root.mkdir(exist_ok=True)
    if (root/'protocol.json').exists():
        raise RuntimeError('refusing to overwrite an existing cold experiment')
    for f in (rp.TRAIN, rp.TEST):
        protocol[f'{f}_sha256'] = digest(f)
        for seed in rp.fig6.SEEDS:
            matched = json.loads((fig6_run/f'seed_{seed}/launch.json').read_text())
            if matched[f'{f}_sha256'] != protocol[f'{f}_sha256']:
                raise RuntimeError(f'cold dataset differs from Figure 6: {f}')
    protocol['code_sha256'] = {str(p):digest(REPO/p) for p in map(Path, (
        'tools/run_rollpacker_cold_comparison.py', 'tools/run_rollpacker_tail_batching.py',
        'run_baseline_vanilla_epoch1_2_from_common_epoch0.sh',
        'run_mode1_dynamic_length_aware_adaptive_floor4_epochs.sh',
        'run_paper_fair_epoch1_2_from_common_epoch0.sh', 'verl/trainer/ppo/ray_trainer.py',
        'verl/utils/rollpacker_tail_batching.py',
        'analysis_eval/mlsys2027_two_metrics_v2/analyze_rank_time.py'))}
    write_json(root/'protocol.json', protocol)
    hybrid_stage = Path('/dev/shm')/f'adafloor_cold_hybrid_{os.getpid()}'
    hybrid_stage.mkdir(mode=0o700)
    rp_wall = run_logged(rollpacker_cmd, {**os.environ, 'ROLLPACKER_COLD_BRANCH_STAGE':str(hybrid_stage)},
                         root/'rollpacker.driver.log')
    r = json.loads((root/'seed_0/PASS.json').read_text())
    if not r.get('cold_start') or len(r['epochs']) != 3:
        raise RuntimeError('invalid cold RollPacker receipt')
    arms = {'rollpacker_tail_batching':summarize(
        r['epochs'], [occupy(e, False) for e in r['epochs']], rp_wall)}
    write_json(root/'rollpacker_tail_batching.PASS.json', arms['rollpacker_tail_batching'])
    rp_first = Path(r['epochs'][0]['epoch_dir'])
    hybrid_shared = checkpoint(hybrid_stage)
    publish_shared(root/'rollpacker_v014', rp_first, hybrid_shared)
    for n in (0,1):
        d = root/'seed_0/rollpacker'/f'epoch_{n:03d}_mode0_vanilla'
        local = d/'checkpoints/qwen3moe_for_eagle3/global_step_5'
        if local.exists():
            clear(checkpoint(d),root)
    study_ckpt = Path('/dev/shm')/f'adafloor_cold_{os.getpid()}'
    study_ckpt.mkdir(mode=0o700)
    common = root/'common_v014'
    first = common/'epoch_000_mode0_probe'
    cmd, env = commands['common']
    env['PYTHONPATH'] = str(REPO)
    try:
        init_wall = run_logged(cmd, env, root/'common.driver.log')
        initial = epoch_metrics(parse_epoch(first), verify_resume=True)
        if initial['prompt_hash'] != r['epochs'][0]['prompt_hash']:
            raise RuntimeError('cold arms do not use the same prompt set')
        # Save on the same disk as other measured intermediate checkpoints;
        # stage the consumed file outside measured training to leave room for each branch.
        source = checkpoint(first)
        staged = study_ckpt/'checkpoints/qwen3moe_for_eagle3'
        staged.mkdir(parents=True)
        checkpoint_bytes = sum(p.stat().st_size for p in source.rglob('*') if p.is_file())
        if shutil.disk_usage(staged).free < checkpoint_bytes + 8*1024**3:
            raise RuntimeError('insufficient tmpfs space to stage the shared control checkpoint')
        shutil.move(str(source), str(staged/source.name))
        shared = checkpoint(study_ckpt)
        run_logged([sys.executable, 'tools/build_offline_planning_history.py', '--baseline-dir', str(first),
                    '--steps', '5', '--responses-per-prompt', '16'], env, root/'initial_history.log')
        publish_shared(common, first, shared)
        for role in ('vanilla','planned_f4','rollpacker_then_planned_f4'):
            cmd, env = commands[role]
            arm = root/f'seed_{SEED}'/role/'fig6'
            wall = run_logged(cmd, env, root/f'{role}.driver.log')
            planned = role != 'vanilla'
            hybrid = role == 'rollpacker_then_planned_f4'
            suffix = 'mode1_planned' if planned else 'mode0_vanilla'
            paths = [arm/f'epoch_{j:03d}_{suffix}' for j in (1,2)]
            expected = [hybrid_shared if hybrid else shared, paths[0]/'checkpoints/qwen3moe_for_eagle3/global_step_5']
            epochs = [r['epochs'][0] if hybrid else initial] + [
                epoch_metrics(parse_epoch(p, require_tailguard=planned),
                              verify_resume=True, expected_resume=resume)
                for p, resume in zip(paths, expected)]
            for i,e in enumerate(epochs):
                if e['prompt_hash'] != r['epochs'][i]['prompt_hash']:
                    raise RuntimeError(f'{role} epoch {i} has a different prompt set')
            arms[role] = summarize(epochs,[occupy(e, planned and i>0) for i,e in enumerate(epochs)],
                                   (r['epochs'][0]['launch_wall_s'] if hybrid else init_wall)+wall)
            write_json(root/f'{role}.PASS.json', arms[role])
            if role == 'vanilla':
                clear(checkpoint(paths[0]),root)
        write_json(root/'comparison.json', dict(protocol=protocol, arms=arms, complete=True))
    except Exception:
        print(f'Checkpoints retained for inspection: {study_ckpt}, {hybrid_stage}',flush=True)
        raise
    shutil.rmtree(study_ckpt)
    shutil.rmtree(hybrid_stage)
    print(f'Complete: {root/"comparison.json"}',flush=True)


if __name__ == '__main__':
    main()

