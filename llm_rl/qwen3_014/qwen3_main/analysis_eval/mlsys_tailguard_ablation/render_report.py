#!/usr/bin/env python3
"""Render completed paired seeds only; no benchmark launches or approvals."""
import argparse
import json
from pathlib import Path

REFERENCE=Path('/data/adafloor_graph_results/mlsys_fig6_v014_graph_calibrated_20261017T134200Z')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();r=a.root
    s=json.loads((r/'analysis_eval/summary.json').read_text())
    seeds=s['completed_seeds']
    if not seeds:raise ValueError('No completed two-epoch seed; do not publish partial-step means')
    old_quality=json.loads((REFERENCE/'analysis_eval/INCREMENTAL_OUTPUT_QUALITY.json').read_text())['steps']
    new_quality=json.loads((r/'analysis_eval/INCREMENTAL_OUTPUT_QUALITY.json').read_text())['steps']
    lines=['# Ada-P4 TailGuard ablation', '',
        f"Status: {'COMPLETE' if s['complete'] else 'PARTIAL — not the final three-seed result'}. "
        f"Completed paired seeds: {seeds}; two sequential updated-policy epochs per seed.", '',
        'Only dynamic response caps and the auxiliary short-step cap are disabled. '
        'Both configurations retain global max_response=16384, EOS stopping, '
        'v0.14 FULL_DECODE_ONLY/TQ1/native sleep2, the same public epoch0 and KV matrix. '
        'E1 prompt/rank/floor/bucket assignment identity is checked. E2 follows '
        'each arm’s own updated checkpoint/history, matching the Figure6 protocol.', '',
        '| Ada-P4 configuration | Epoch rollout seconds | Response tokens/s | Rollout reward | Mean generated length | At active cap (proxy) | KV preemptions |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for mode,label,q in [('with_tailguard','+ TailGuard',old_quality),('without_tailguard','No TailGuard',new_quality)]:
        agg=s['aggregate'][mode]
        def fmt(key,digits):
            v=agg[key];sd=v['sample_sd']
            return f"{v['mean']:.{digits}f}"+(f" ± {sd:.{digits}f}" if sd is not None else ' (n=1; SD unavailable)')
        selected=[x for x in q if x['seed'] in seeds and x['policy']=='planned_f4']
        assert len(selected)==10*len(seeds)
        boundary=sum(x['mask_at_or_above_raw_cap'] for x in selected)
        total=sum(x['responses'] for x in selected)
        preemptions=sum(x[mode]['preemptions'] for x in s['paired'])
        lines.append(f"| {label} | {fmt('rollout_s',2)} | {fmt('response_tokens_s',2)} | "
            f"{fmt('reward',6)} | {fmt('mean_length',2)} | {boundary}/{total} ({100*boundary/total:.3f}%) | {preemptions} |")
    lines += ['', 'Values average epochs within seed, then report cross-seed mean±sampleSD '
        '(ddof1). TPS is generated response work/summed rollout time within seed, '
        'not prompt-inclusive console speed. Proven synthetic first padding EOS at '
        'short caps is excluded from generated work. Cap-boundary counts are '
        'proxies, not guaranteed actual truncation counts; the two configurations '
        'have different active caps. Reward is task scoring on training rollouts, '
        'not an independent held-out generalization evaluation.', '']
    if s['complete']:
        old=s['aggregate']['with_tailguard'];new=s['aggregate']['without_tailguard']
        lines += [f"TailGuard rollout-time reduction: {100*(1-old['rollout_s']['mean']/new['rollout_s']['mean']):.2f}%.", '']
        for key in ('rollout_s','reward'):
            x=s['paired_seed_intervals'][key];scale=100 if key=='reward' else 1
            unit='percentage points of reward' if key=='reward' else 'seconds of epoch rollout'
            lines += [f"Paired +TG minus no-TG: {scale*x['with_minus_without_mean']:.6f} {unit}; "
                f"95% t interval [{scale*x['ci95'][0]:.6f}, {scale*x['ci95'][1]:.6f}] "
                '(3 seed pairs, df2).', '']
    lines += ['## Recommended placement', '',
        'Use a dedicated TailGuard ablation subsection/table and refer to it from '
        'Figure6. The main figure compares systems using rollout time and released '
        'rank-time; an extra timing bar alone cannot answer the reward-quality '
        'question. Its LS/LS+TG comparison is not a substitute for this paired '
        'Ada-P4 ablation. Do not claim equivalence from a small mean reward delta '
        'or select favorable seeds; preserve slower/preempting results as observed.', '']
    path=r/'analysis_eval/ABLATION_RESULTS.md'
    path.write_text('\n'.join(lines))
    print(path)


if __name__=='__main__':main()
