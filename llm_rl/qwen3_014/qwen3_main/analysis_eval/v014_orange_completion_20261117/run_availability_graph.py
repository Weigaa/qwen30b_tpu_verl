#!/usr/bin/env python3
"""Independent FULL_DECODE_ONLY candidate queue. Never overwrites eager data."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys

import run_availability as base

EAGER_ROOT = base.ROOT
ROOT = Path('/data/adafloor_graph_results/v014_expert_availability_full_graph_20261124')
original_launch = base.launch_config
original_analyze = base.analyze


def prepare():
    frozen = json.loads((EAGER_ROOT/'inputs/manifest.json').read_text())
    if not (ROOT/'inputs/manifest.json').exists():
        target = ROOT/'inputs'
        target.mkdir(parents=True, exist_ok=True)
        for name in frozen['files']:
            shutil.copyfile(EAGER_ROOT/'inputs'/name, target/name)
        frozen['execution'] = 'FULL_DECODE_ONLY/TQ1 common to every arm'
        frozen['eager_input_manifest_sha256'] = base.digest(EAGER_ROOT/'inputs/manifest.json')
        frozen['cpu_swap_graph_schedule'] = 'Exhaustive static 8-expert waves, not host route-selected waves'
        frozen['remote_control'] = 'Host requests per replay; payload receives inside the FULL compute graph'
        frozen['not_a_pure_graph_toggle_comparison'] = True
        base.save(target/'manifest.json', frozen)
    return base.verify_inputs()


def launch(name, stage, repeat=0):
    out, env, command = original_launch(name, stage, repeat)
    env.update(ADAFLOOR_EXPERT_AVAILABILITY_FULL_GRAPH='1',
               ROLLOUT_ENFORCE_EAGER='False', TASK_QUEUE_ENABLE='1',
               VLLM_ROLLOUT_TASK_QUEUE_ENABLE='1',
               VLLM_ASCEND_ELASTIC_ACLGRAPH='1',
               VLLM_ASCEND_ELASTIC_ACLGRAPH_DYNAMIC_DISABLE='0',
               VLLM_ASCEND_ALLOW_LAZY_ACLGRAPH_CAPTURE='0',
               VLLM_QWEN3_MOE_SKIP_INVALID_TOPK_CHECK='1',
               VLLM_ASCEND_CUSTOM_FUSED_MOE_FORWARD_DEBUG='0',
               VLLM_ASCEND_MODE1_PARITY_ALLTOALL_HOST_METADATA='0',
               ADAFLOOR_AVAILABILITY_ARM_TIMEOUT_S='1200' if stage=='correctness' else '3600')
    command = [arg for arg in command if 'rollout.cudagraph_mode=' not in arg]
    command.extend(['actor_rollout_ref.rollout.cudagraph_mode=FULL_DECODE_ONLY',
                    'actor_rollout_ref.rollout.cudagraph_capture_sizes=[32]'])
    return out, env, command


def analyze(out, name, stage):
    result = original_analyze(out, name, stage, expected_graph=True)
    log = next((out/'epoch_001/logs').glob('*.txt'))
    coverage = set()
    for line in log.read_text(errors='replace').splitlines():
        marker = 'EXPERT_FULL_GRAPH_REPLAY_AUDIT '
        if marker in line:
            value = json.JSONDecoder().raw_decode(line.split(marker, 1)[1])[0]
            if value.get('replayed'):
                coverage.add((value['rank'], value['layer'], value['floor']))
    floors = (16,) if name == 'reference' else (16, 8, 4)
    for floor in floors:
        ranks = range(16) if floor == 16 else range(16-floor, 16)
        expected = {(rank, layer, floor) for rank in ranks for layer in range(48)}
        if not expected.issubset(coverage):
            raise RuntimeError(f'Missing actual full-model graph replay coverage at F{floor}')
    result['full_graph_floor_layer_rank_coverage'] = len(coverage)
    if name in ('remote_npu', 'dual_source'):
        sessions = []
        actual = set()
        for line in log.read_text(errors='replace').splitlines():
            for marker in ('EXPERT_REMOTE_GRAPH_SESSION ', 'EXPERT_REMOTE_GRAPH_SOURCE_AUDIT '):
                if marker not in line:continue
                value = json.JSONDecoder().raw_decode(line.split(marker, 1)[1])[0]
                if marker.startswith('EXPERT_REMOTE_GRAPH_SESSION'):
                    sessions.append(value)
                elif value.get('replayed') and value.get('live_decode'):
                    actual.add((value['floor'], value['rank']))
        expected = {(session['floor'], source) for session in sessions for source in session['sources']}
        if {session['floor'] for session in sessions}!={8,4} or not expected or not expected.issubset(actual):
            raise RuntimeError('Missing actual live producer-graph replay coverage')
        result['remote_producer_floor_rank_coverage'] = len(actual)
    # Compare graph outputs to the existing eager reference too, not only
    # between graph arms. A common graph error must not become its own oracle.
    if stage == 'correctness':
        reference = json.loads((EAGER_ROOT/'correctness/reference/RESULT.json').read_text())
        mismatches = [k for k, v in result['token_hashes'].items()
                      if reference['token_hashes'].get(k) != v]
        if mismatches:
            base.save(out/'EAGER_TOKEN_MISMATCH.json', dict(requests=mismatches))
            raise RuntimeError(f'Graph differs from independent eager reference on {len(mismatches)} requests')
        result['independent_eager_parity'] = True
    result['execution'] = 'FULL_DECODE_ONLY/TQ1'
    return result


def freeze():
    protocol = dict(source_sha256={n:base.digest(base.REPO/n) for n in base.RUNTIME_SOURCES},
        input_manifest_sha256=base.digest(ROOT/'inputs/manifest.json'),
        same_common_backend='FULL_DECODE_ONLY/TQ1, sleep2, KV-first',
        response_tokens_per_run=262144, kv_tokens_per_rank=133120,
        repetition_orders=base.ORDERS, static_cpu_swap_waves=True,
        remote_host_control_per_replay=True)
    target = ROOT/'PERFORMANCE_PROTOCOL.json'
    if target.exists() and json.loads(target.read_text()) != protocol:
        raise RuntimeError('Frozen graph runtime changed during timing')
    base.save(target, protocol)
    return protocol


def configure():
    base.ROOT = ROOT
    base.prepare = prepare
    base.launch_config = launch
    base.analyze = analyze
    base.freeze_performance_runtime = freeze
    base.RUNTIME_SOURCES = base.RUNTIME_SOURCES + (
        'vllm_ascend/ops/availability_graph.py',
        'vllm_ascend/worker/availability_graph_service.py',
        'vllm_ascend/ops/availability_graph_storage.py',
        'vllm_ascend/ops/availability_graph_streams.py',
        'verl/utils/device.py',
        'vllm_ascend/ops/fused_moe_legacy.py',
        'vllm_ascend/compilation/acl_graph.py',
        'analysis_eval/v014_orange_completion_20261117/run_availability.py',
        'analysis_eval/v014_orange_completion_20261117/run_availability_graph.py')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'dry-run', 'gate', 'run'))
    parser.add_argument('--arm', choices=('reference', *base.ARMS), default='reference')
    args = parser.parse_args()
    configure()
    prepare()
    if args.action == 'dry-run':
        for name in ('reference', *base.ARMS):
            out, env, command = launch(name, 'correctness')
            print(json.dumps(dict(arm=name, output=str(out), command=command,
                  env={k:env[k] for k in ('TASK_QUEUE_ENABLE', 'ROLLOUT_ENFORCE_EAGER',
                       'VLLM_ASCEND_ELASTIC_ACLGRAPH_DYNAMIC_DISABLE',
                       'ADAFLOOR_EXPERT_AVAILABILITY_FULL_GRAPH')})))
    elif args.action == 'gate':
        base.execute(args.arm, 'correctness')
    elif args.action == 'run':
        # All correctness gates precede all timings. base.run stops on the
        # first runtime, execution-path or exact-output audit failure.
        original_summary = base.summary
        def summary():
            original_summary()
            report = ROOT/'REPORT.md'
            report.write_text(report.read_text().replace('eager/TQ2', 'FULL_DECODE_ONLY/TQ1') +
                '\nCPU swap uses static exhaustive waves. Remote host controls remain outside the graph.\n')
        base.summary = summary
        base.run()


if __name__ == '__main__':
    main()
