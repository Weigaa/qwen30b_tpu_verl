#!/usr/bin/env python3
"""Compact read-only summaries of audited results, never optimistic exit markers."""
import json
from pathlib import Path

from run_correctness import ROOT,HERE


def write(root=ROOT):
    lines=['# Audited supplement results','',
        'Only completed output audits enter the tables below. A running or merely exit0 arm is not a finished result.','']
    path=root/'CORRECTNESS_RESULT.json'
    if path.exists():
        report=json.loads(path.read_text())
        lines+=['## Main-model correctness','',f'Overall status {report["status"]}','',
            '| Arm | Consecutive steps | Matched responses | Token differences | Original observed floors |',
            '| --- | ---: | ---: | ---: | --- |']
        for pair in report['pairs']:
            lines.append(f'| {pair["policy"]} | {pair["steps"]} | {pair["requests"]} | {pair["token_mismatches"]} | {pair["shadow_floors"]} |')
        lines+=['','The configured minimum floor is not a required realized outcome. Planned-F4 reachingF8 is reported as observed and is not a failure or an unmet experiment requirement. No additional run is triggered to forceF4.']
        supplement=report.get('planned_f4_coverage_supplement')
        if supplement:
            lines+=['',f'Controlled Planned-F4 role-permutation supplement has{supplement["requests"]} responses, '
                f'{supplement["token_mismatches"]} token differences and actual floors{supplement["shadow_floors"]}. '
                'This is correctness coverage only, not production placement or a speedup point.']
    lines+=['','## Frozen forecast robustness','',
        'Q uses generated response tokens divided by rollout seconds. E uses response tokens divided by confirmed occupied rank-seconds. Restore reoccupation and clock-resolution bounds are retained.','',
        '| Forecast | Steps | Q tokens/s | E tokens/rank-s bounds | Reward | Planned floors | Actual minimum floors | Preemptions | Short-cap / global hits |',
        '| --- | ---: | ---: | --- | ---: | --- | --- | ---: | --- |']
    for name in ('normal','under_0p7','over_1p3','mixed'):
        path=root/'prediction'/name/'RESULT.json'
        if not path.exists():continue
        row=json.loads(path.read_text());steps=[row['step_results'][str(step)] for step in range(1,6)]
        if row['status']!='COMPLETE_AUDITED':continue
        bounds=', '.join(f'{value:.2f}' for value in row['E_bounds'])
        lines.append(f'| {name} | 5 | {row["Q"]:.2f} | [{bounds}] | {row["mean_reward"]:.4f} | '
            f'{[s["planned_floor"] for s in steps]} | {[s["actual_min_floor"] for s in steps]} | '
            f'{row["preemptions"]} | {sum(s["short_guard_boundary_hits"] for s in steps)} / {sum(s["global_limit_hits"] for s in steps)} |')
    lines+=['','## Real-update memory diagnostics','',
        'Observed synchronized physical HBM peaks are not continuous device-peak measurements. Diagnostic throughput is not a production comparison.','',
        '| Policy | Consecutive real-update steps | Physical ranks | Observed maximum used GiB | Boundary checks | Preemptions |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name in ('natural_f2','planned_f4'):
        path=root/'memory'/name/'RESULT.json'
        if not path.exists():continue
        row=json.loads(path.read_text())
        if row['status']!='COMPLETE_AUDITED':continue
        ranks=row['physical_memory_by_rank']
        peak=max(value['observed_peak_used_bytes'] for value in ranks.values())/(1024**3)
        lines.append(f'| {name} | {row["steps"]} | {len(ranks)} | {peak:.3f} | {row["boundary_shadow_checks"]} | {row["preemptions"]} |')
    lines+=['','## Frozen sensitivity','',
        'Center Ada-N2 reuses the frozen normal forecast arm. Other entries require their own completed five-step audit.','',
        '| Point | Method | Responses | Q tokens/s | E tokens/rank-s bounds | Reward | Preemptions |',
        '| --- | --- | ---: | ---: | --- | ---: | ---: |']
    for point in ('center','n8','8k'):
        for method in ('vanilla','natural_f2'):
            path=(root/'prediction/normal/RESULT.json' if point=='center' and method=='natural_f2'
                else root/'sensitivity'/point/method/'RESULT.json')
            if not path.exists():continue
            row=json.loads(path.read_text())
            if row['status']!='COMPLETE_AUDITED':continue
            bounds=', '.join(f'{value:.2f}' for value in row['E_bounds'])
            lines.append(f'| {point} | {method} | {row["responses"]} | {row["Q"]:.2f} | [{bounds}] | {row["mean_reward"]:.4f} | {row["preemptions"]} |')
    lines+=['','## Live markers','']
    for name in ('EXTENSION_STATUS.json','SENSITIVITY_STATUS.json'):
        path=root/name
        if path.exists():lines.append(f'{name} '+json.dumps(json.loads(path.read_text()),ensure_ascii=False))
    target=HERE/'RESULTS.md'
    temporary=target.with_suffix('.tmp')
    temporary.write_text('\n'.join(lines)+'\n');temporary.replace(target)
    return target


if __name__=='__main__':print(write())
