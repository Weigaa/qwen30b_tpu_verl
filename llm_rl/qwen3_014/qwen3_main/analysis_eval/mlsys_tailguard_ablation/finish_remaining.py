#!/usr/bin/env python3
"""Finish seeds2/3 serially, with complete-result review between launches."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime,timezone

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('tailguard_finish_controller',HERE/'run_p4_no_tailguard.py')
m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_common():
    p=m.suite.COMMON/'epoch_000_mode0_probe/checkpoints/qwen3moe_for_eagle3/global_step_5'
    assert (p/'.PRESERVE_COMMON_EPOCH0').is_file()
    shards=list((p/'actor/dist_ckpt').glob('*.distcp'))
    assert len(shards)==32 and all(x.stat().st_size>0 for x in shards)
    assert (p/'actor/dist_ckpt/.metadata').stat().st_size>0
    assert (p.parent/'latest_checkpointed_iteration.txt').read_text().strip()=='5'


def verify_sources(snapshot):
    for row in snapshot['steps']:
        for source in row['sources']:
            raw=Path(source['path']).read_bytes()
            assert len(raw)==source['bytes'] and hashlib.sha256(raw).hexdigest()==source['sha256']
        source=row['trainer_log_prefix'];raw=Path(source['path']).read_bytes()
        assert len(raw)>=source['bytes'] and hashlib.sha256(raw[:source['bytes']]).hexdigest()==source['sha256']


def review(root,seed):
    m.pin(root);check_common()
    result=m.audit_arm(root,seed)
    receipt=root/f'seed_{seed}/planned_f4/ARM_PASS.json'
    retained=m.read(receipt)
    assert result['record']==retained['record'] and result['reference']==retained['reference']
    record=result['record']
    assert record['release2']==0 and 0<=record['released_rank_s']<=12*record['rollout_s']
    q=m.read(root/'analysis_eval/INCREMENTAL_OUTPUT_QUALITY.json')
    selected=[x for x in q['steps'] if x['seed']==seed]
    assert len(selected)==10 and sum(x['responses'] for x in selected)==5120
    assert all(x['raw_cap']==16384 and x['actual_full_rank_audits']==16 and
               x['no_nonfull_decode_verified'] and x['actor_lr']==1e-6 and
               x['actor_grad_norm']>0 and not x['quality_review_needed'] for x in selected)
    launch=m.read(root/f'seed_{seed}/planned_f4/launch.json')
    assert all(launch['env'].get(k)==v for k,v in m.OVERRIDES.items())
    for key,value in dict(TASK_QUEUE_ENABLE='1',ADAFLOOR_ACLGRAPH_MODE='FULL_DECODE_ONLY',
        VLLM_ROLLOUT_SLEEP_LEVEL='2',VLLM_ROLLOUT_NATIVE_SLEEP_GRAPH_LIFECYCLE='1',
        VLLM_ROLLOUT_NATIVE_SLEEP_GRAPH_KV_FIRST='1',VLLM_ROLLOUT_MANUAL_FREE_CACHE_ENGINE='0').items():
        assert launch['env'][key]==value,(key,launch['env'].get(key))
    for epoch in record['epochs']:
        p=Path(epoch['epoch_dir'])
        assert len(list((p/'rollout_data').glob('*.jsonl.gz')))==5
        assert not (p/'checkpoints/qwen3moe_for_eagle3/global_step_5').exists()
    snapshot=dict(q,steps=selected,completed_steps_checked=10,quality_review_needed=False)
    verify_sources(snapshot)
    qp=root/f'seed_{seed}/COMPLETE_OUTPUT_QUALITY_REVIEW.json'
    report=root/f'seed_{seed}/COMPLETE_REVIEW.json'
    if report.exists():
        old=m.read(report)
        assert old['protocol_sha256']==digest(root/'protocol.json')
        assert old['receipt_sha256']==digest(receipt) and old['quality_sha256']==digest(qp)
        verify_sources(m.read(qp))
    else:
        assert not qp.exists(),'Retain unexpected existing review artifacts'
        m.suite.write_json(qp,snapshot)
        m.suite.write_json(report,dict(status='PASS',seed=seed,steps=10,responses=5120,
            full_rank_step_audits=160,actual_checkpoint_loads=32,
            observed_at_utc=datetime.now(timezone.utc).isoformat(),
            protocol_sha256=digest(root/'protocol.json'),receipt_sha256=digest(receipt),
            quality_sha256=digest(qp),record=record,reference=result['reference'],
            review_type='Complete-result automated audit with retained raw-source hashes; not an approval inferred from a completion marker, partial progress, or favorable reward delta.',
            tests=['independent raw receipt reparse','all10 canonical output/actor/runtime checks',
                   'all160 actual sampling caps16384','actual E1common/E2own checkpoint loads on16ranks',
                   'E1 prompt/rank/floor/KV/K8 identity except TailGuard',
                   'frozen source/protocol','protected epoch0','post-validation private checkpoint cleanup'],
            statistical_claim='One seed only, no equivalence/significance claim; preemptions and slower timings retained.'))
    print(f'REVIEW_PASS seed={seed} rollout_s={record["rollout_s"]:.6f} '
          f'tps={record["response_tokens_s"]:.6f} reward={record["reward"]:.9f}',flush=True)


def approve(root,seed):
    p=root/f'seed_{seed}/SEED_REVIEW_PASS.json'
    if p.exists():
        a=m.read(p)
        assert a['approved'] and a['reviewed_seed']==seed
        assert a['next_seed']==m.SEEDS[m.SEEDS.index(seed)+1]
        assert a['protocol_sha256']==digest(root/'protocol.json')
        assert a['evidence_sha256']==digest(root/f'seed_{seed}/planned_f4/ARM_PASS.json')
    else:
        m.approve(root,seed)


def execute(root,seed):
    arm=root/f'seed_{seed}/planned_f4'
    if (arm/'ARM_PASS.json').exists():
        print(f'NO_RERUN completed seed={seed}',flush=True)
        return
    if (arm/'fig6').exists():raise RuntimeError('Partial experiment retained; no automatic retry')
    stdout=root/f'driver_seed{seed}.log'
    observer_stdout=root/f'resource_observer_seed{seed}.log'
    if stdout.exists() or observer_stdout.exists():raise RuntimeError('Prior launch artifacts retained; inspect before continuation')
    command=['python3','-u','analysis_eval/mlsys_tailguard_ablation/run_p4_no_tailguard.py',
             'run','--root',str(root),'--seed',str(seed)]
    with stdout.open('x') as log,observer_stdout.open('x') as observer_log:
        child=subprocess.Popen(command,cwd=m.REPO,stdout=log,stderr=subprocess.STDOUT)
        m.suite.write_json(root/f'CONTROLLER_SEED{seed}.json',dict(pid=child.pid,command=command,
            started_at_utc=datetime.now(timezone.utc).isoformat(),supervisor_pid=__import__('os').getpid()))
        observer=subprocess.Popen(['python3','-u',str(HERE/'observe.py'),'--root',str(root),
            '--seed',str(seed),'--pid',str(child.pid)],cwd=m.REPO,stdout=observer_log,stderr=subprocess.STDOUT)
        print(f'START seed={seed} pid={child.pid} observer={observer.pid}',flush=True)
        code=child.wait()
        # An observer problem does not cancel/restart a live NPU experiment.
        # Inspect it only after the experiment's own process is terminal.
        try:observer_code=observer.wait(timeout=40)
        except subprocess.TimeoutExpired:
            raise RuntimeError('Experiment terminal; observer still alive, inspect separately')
        if code:raise RuntimeError(f'seed{seed} child/validation exit={code}; no automatic retry')
        if observer_code:raise RuntimeError(f'seed{seed} experiment completed; observer exit={observer_code} needs inspection')
        assert m.read(root/f'resource_monitor_seed{seed}/observer_exit.json')['sampler_exit_code']==0


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();root=a.root
    m.pin(root)
    manifest=root/'REMAINING_SUPERVISOR_MANIFEST.json'
    assert not manifest.exists(),'Supervisor already recorded; inspect its live PID/artifacts, do not duplicate'
    m.suite.write_json(manifest,dict(pid=__import__('os').getpid(),source=str(Path(__file__)),
        source_sha256=digest(Path(__file__)),remaining_seeds=[2,3],
        protocol_sha256=digest(root/'protocol.json'),automatic_retry=False,
        handoff='Only after complete preceding-seed raw-output/runtime/checkpoint/source review; no parallel seeds, no new +TG trials.'))
    review(root,0);approve(root,0)
    for seed in (2,3):
        execute(root,seed)
        review(root,seed)
        m.summarize(root)
        subprocess.run([sys.executable,str(HERE/'render_report.py'),'--root',str(root)],cwd=m.REPO,check=True)
        if seed==2:approve(root,seed)
    # Final proof is all3 original seeds, not just the last successful run.
    for seed in m.SEEDS:review(root,seed)
    m.summarize(root)
    subprocess.run([sys.executable,str(HERE/'render_report.py'),'--root',str(root)],cwd=m.REPO,check=True)
    q=m.read(root/'analysis_eval/INCREMENTAL_OUTPUT_QUALITY.json')
    assert len(q['steps'])==30 and not q['quality_review_needed']
    assert sum(x['responses'] for x in q['steps'])==15360
    assert sum(x['actual_full_rank_audits'] for x in q['steps'])==480
    assert not list(root.glob('seed_*/**/FAILED.json'))
    assert m.read(root/'analysis_eval/summary.json')['complete'] is True
    check_common()
    m.suite.write_json(root/'FINAL_ABLATION_REVIEW_PASS.json',dict(status='PASS',
        observed_at_utc=datetime.now(timezone.utc).isoformat(),seeds=[0,2,3],new_trajectories=3,
        new_epochs=6,steps=30,responses=15360,full_rank_step_audits=480,actual_checkpoint_loads=96,
        original_TG_controls_reused=True,common_epoch0_preserved=True,
        source_protocol_unchanged=True,protocol_sha256=digest(root/'protocol.json'),
        summary_sha256=digest(root/'analysis_eval/summary.json'),
        report_sha256=digest(root/'analysis_eval/ABLATION_RESULTS.md'),
        quality_sha256=digest(root/'analysis_eval/INCREMENTAL_OUTPUT_QUALITY.json'),
        no_automatic_retry_or_budget_change=True))
    print('FINAL_ABLATION_REVIEW_PASS: all3 seeds /6 epochs /30 steps',flush=True)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        # Never relabel an observer/auditor failure as an NPU failure.
        args=argparse.ArgumentParser();args.add_argument('--root',type=Path,required=True)
        root=args.parse_args().root
        m.suite.write_json(root/'REMAINING_NEEDS_INSPECTION.json',dict(error=repr(exc),
            observed_at_utc=datetime.now(timezone.utc).isoformat(),automatic_retry=False,
            note='Inspect actual child status/logs; host supervision failure is not proof of an NPU failure.'))
        raise
