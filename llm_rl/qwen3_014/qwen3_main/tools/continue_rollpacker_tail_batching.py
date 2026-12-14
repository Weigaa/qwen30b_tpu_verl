#!/usr/bin/env python3
"""Review one completed seed before starting the next; never overlap NPU runs."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from report_rollpacker_tail_batching import fig6, summary, verified


def room_for_next_seed(root, previous):
    if shutil.disk_usage(root).free >= 70 * 1024**3:
        return
    verified(root, previous)
    epoch = root/f'seed_{previous}'/'rollpacker'/'epoch_001_mode0_vanilla'
    local = epoch/'checkpoints'/'qwen3moe_for_eagle3'/'global_step_5'
    # Only discard this finished run's own consumed intermediate checkpoint.
    # No logs, future resume points, common checkpoint, or preexisting results.
    if (local.resolve() != local or not (local/'actor').is_dir()
            or (local/'.PRESERVE_COMMON_EPOCH0').exists()):
        raise RuntimeError(f'cannot safely clear a study-only checkpoint: {local}')
    shutil.rmtree(local)
    fig6.write_json(epoch/'consumed_checkpoint_removed.json', dict(
        checkpoint=str(local), after_two_epoch_validation=True, only_for_next_seed_disk_budget=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--wait-pid', type=int, required=True, help='seed-0 launcher process ID')
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if (not root.is_relative_to(Path('/data/adafloor_graph_results'))
            or not root.name.startswith('rollpacker_tail_batching_') or args.wait_pid <= 1):
        parser.error('expected an isolated RollPacker experiment root and a launcher PID')
    process_cmd = Path(f'/proc/{args.wait_pid}/cmdline')
    try:
        initial = process_cmd.read_bytes().split(b'\0')
    except FileNotFoundError:
        initial = []
    if initial and (b'tools/run_rollpacker_tail_batching.py' not in initial
                    or os.fsencode(root) not in initial):
        parser.error('launcher PID is not running the study root')
    while initial and process_cmd.exists():
        time.sleep(20)
        try:
            if process_cmd.read_bytes().split(b'\0') != initial:
                break
        except FileNotFoundError:
            break
    for previous, seed in zip(fig6.SEEDS, fig6.SEEDS[1:]):
        record = verified(root, previous)
        fig6.write_json(root/'comparison.json', summary(root))
        print(f'validated seed {previous}: Q={record["response_tokens_s"]:.3f}, '
              f'reward={record["reward"]:.6f}; next seed is {seed}', flush=True)
        if (root/f'seed_{seed}'/'PASS.json').exists():
            continue
        room_for_next_seed(root, previous)
        with (root/f'seed{seed}.driver.log').open('x') as log:
            subprocess.run([sys.executable, '-u', 'tools/run_rollpacker_tail_batching.py', 'run',
                            '--root', str(root), '--seed', str(seed)], cwd=fig6.REPO,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    fig6.write_json(root/'comparison.json', summary(root))
    print(f'complete: {root / "comparison.json"}', flush=True)


if __name__ == '__main__':
    main()
