#!/usr/bin/env python3
"""Combine the RollPacker results with same-seed, audited paper results."""

import argparse
import json
import math
from pathlib import Path
import statistics

from run_rollpacker_tail_batching import fig6


LEDGER = fig6.REPO/'analysis_eval/mlsys2027_two_metrics_v2/evidence/rank_time_accounting.json'
ARMS = ('vanilla', 'lengthsort_guard', 'planned_f4', 'rollpacker_tail_batching')


def verified(root, seed):
    out = root/f'seed_{seed}'
    record = json.loads((out/'PASS.json').read_text())
    if (record['seed'] != seed or len(record['epochs']) != 2
            or not 0 <= record['reward'] <= 1 or not 0 < record['response_tokens_s']
            or not math.isfinite(record['response_tokens_s'])):
        raise RuntimeError(f'invalid seed-{seed} receipt')
    for epoch in record['epochs']:
        if ([r['kind'] for r in epoch['per_step']] != ['short']*4+['long']
                or epoch['short_submitted'] != 3200 or epoch['short_retained'] != 2048
                or epoch['full_graph_audits'] != 80 or epoch['released_rank_s'] != 0
                or any(not 0 < r['response_tokens'] for r in epoch['per_step'])):
            raise RuntimeError(f'incomplete seed-{seed} epoch receipt')
    return record


def summary(root):
    reference = {(t['seed'], t['policy']): t for t in json.loads(LEDGER.read_text())['trials']}
    by_seed = {}
    for seed in fig6.SEEDS:
        if not (root/f'seed_{seed}'/'PASS.json').exists():
            continue
        record = verified(root, seed)
        rows = {}
        for arm in ARMS[:-1]:
            src, ref = record['references'][arm], reference[seed, arm]
            if not math.isclose(src['response_tokens_s'], ref['throughput_tokens_s']):
                raise RuntimeError(f'reference and paper ledger disagree: seed={seed}, method={arm}')
            rows[arm] = dict(tokens_s=src['response_tokens_s'], rollout_s_per_epoch=src['rollout_s'],
                             reward=src['reward'], efficiency=ref['efficiency_tokens_per_rank_s_bounds'])
        e = record['response_tokens_per_occupied_rank_s']
        rows[ARMS[-1]] = dict(tokens_s=record['response_tokens_s'], rollout_s_per_epoch=record['rollout_s']/2,
                              reward=record['reward'], efficiency=[e, e])
        by_seed[seed] = rows
    combined = {}
    for arm in ARMS if by_seed else ():
        rows = [r[arm] for r in by_seed.values()]
        combined[arm] = {k: statistics.mean(r[k] for r in rows)
                         for k in ('tokens_s', 'rollout_s_per_epoch', 'reward')}
        combined[arm]['efficiency'] = [statistics.mean(r['efficiency'][i] for r in rows) for i in (0, 1)]
    gaps = {}
    pair = 'planned_f4'
    if combined:
        a, r = combined[pair], combined[ARMS[-1]]
        gaps = dict(rollout_throughput_gain_pct=(a['tokens_s']/r['tokens_s']-1)*100,
                    rollout_walltime_reduction_pct=(1-a['rollout_s_per_epoch']/r['rollout_s_per_epoch'])*100,
                    resource_efficiency_gain_pct=[(e/r['efficiency'][0]-1)*100 for e in a['efficiency']],
                    reward_delta_percentage_points=(a['reward']-r['reward'])*100)
    return dict(seeds=list(by_seed), complete=tuple(by_seed) == fig6.SEEDS,
                by_seed=by_seed, aggregate=combined, planned_f4_relative_to_rollpacker=gaps)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    result = summary(args.root)
    fig6.write_json(args.root/'comparison.json', result)
    print(json.dumps(result, indent=2))
