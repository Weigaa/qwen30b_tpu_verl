#!/usr/bin/env python3
"""Compare actual saved greedy tokens and boundary records, not just exit status."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from run_correctness import ROOT, SOURCES


def parity_status(pairs,supplement=None):
    failed=any(not row['pass'] for row in pairs)
    if supplement is not None:
        failed=failed or not supplement['pass_token_parity']
    return 'TOKEN_PARITY_MISMATCH' if failed else 'PASS'


def parse_arm(directory,steps=3):
    if json.loads((directory/'exit.json').read_text())['exit_code']!=0:
        raise ValueError(f'Arm did not finish successfully {directory}')
    logs=list((directory/'epoch_001/logs').glob('*.txt'))
    if len(logs)!=1:raise ValueError('Ambiguous correctness log')
    text=re.sub(r'\x1b\[[0-9;]*[mK]','',logs[0].read_text(errors='replace'))
    if re.search(r'OutOfMemoryError|NPU out of memory|RayTaskError|Main MoE FULL/eager boundary shadow mismatch',text):
        raise ValueError('Fatal runtime failure in correctness arm')
    from analyze_worker_composition import classify_tracebacks
    shutdown_diagnostics=classify_tracebacks(text)
    audits=[];shadows=[];memory=[]
    for line in text.splitlines():
        for marker,target in (('MODE1_STEP_RUNTIME_AUDIT ',audits),
                ('MAIN_MOE_BOUNDARY_SHADOW ',shadows),('NPU_MEMORY_OWNERSHIP ',memory)):
            if marker in line:
                target.append(json.JSONDecoder().raw_decode(line.split(marker,1)[1])[0])
    expected={(step,rank) for step in range(1,steps+1) for rank in range(16)}
    if {(r['step'],r['rank']) for r in audits}!=expected or len(audits)!=16*steps:
        raise ValueError(f'Missing exact{16*steps} rank-step audits')
    if not all(r['complete'] and r['full_iterations']>0 for r in audits):
        raise ValueError('Missing actual FULL execution')
    if any(r['global_failed'] or r['mismatch_count'] for r in shadows):
        raise ValueError('Failed same-input boundary parity')
    if not shadows:raise ValueError('No direct main-model shadow observations')
    result={}
    for step in range(1,steps+1):
        path=directory/f'epoch_001/rollout_data/{step}.jsonl'
        rows=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if len(rows)!=512:raise ValueError('Incorrect number of saved requests')
        counts=Counter()
        for row in rows:
            prompt=hashlib.sha256(row['input'].encode()).hexdigest()
            key=(step,int(row['rollout_rank']),prompt,counts[prompt])
            counts[prompt]+=1
            raw=int(row['vllm_raw_response_len'])
            if raw<=0 or not row['output'].strip():raise ValueError('Empty output')
            result[key]=dict(tokens=row['response_token_ids'][:raw],answer=row['output'])
        if len(counts)!=32 or set(counts.values())!={16}:raise ValueError('Prompt/sample coverage differs')
    return dict(outputs=result,shadows=shadows,memory=memory,
        min_shadow_floor=min(len(r['active_ranks']) for r in shadows),
        shadow_floors=sorted({len(r['active_ranks']) for r in shadows}),
        preemptions=sum(r['preemptions'] for r in audits),
        shutdown_diagnostics=shutdown_diagnostics,
        log=str(logs[0]),log_sha256=hashlib.sha256(logs[0].read_bytes()).hexdigest())


def analyze(root=ROOT):
    pairs=[]
    for policy in SOURCES:
        reference=parse_arm(root/'correctness'/(policy+'_reference'))
        elastic=parse_arm(root/'correctness'/policy)
        if reference['outputs'].keys()!=elastic['outputs'].keys():
            raise ValueError('Different actual prompt/rank/sample identities')
        differences=[];answer_differences=0
        for key,a in reference['outputs'].items():
            b=elastic['outputs'][key]
            if a['answer']!=b['answer']:answer_differences+=1
            if a['tokens']!=b['tokens']:
                offset=next((i for i,(x,y) in enumerate(zip(a['tokens'],b['tokens'])) if x!=y),min(len(a['tokens']),len(b['tokens'])))
                differences.append(dict(step=key[0],rank=key[1],prompt_sha256=key[2],sample=key[3],
                    first_divergent_token=offset,reference_length=len(a['tokens']),elastic_length=len(b['tokens']),
                    reference_tokens=a['tokens'][max(0,offset-4):offset+5],
                    elastic_tokens=b['tokens'][max(0,offset-4):offset+5]))
        floor=2 if policy=='natural_f2' else 4
        row=dict(policy=policy,requests=len(reference['outputs']),steps=3,
            token_mismatches=len(differences),answer_mismatches=answer_differences,
            divergences=differences,shadow_floors=elastic['shadow_floors'],
            configured_min_floor=floor,configured_min_floor_observed=floor in elastic['shadow_floors'],
            shadow_checks=len(elastic['shadows']),reference_shadow_checks=len(reference['shadows']),
            physical_memory_ranks=sorted({r['rank'] for r in elastic['memory']}),
            sources=[{k:arm[k] for k in ('log','log_sha256')} for arm in (reference,elastic)])
        row['pass']=not differences
        pairs.append(row)
    supplement=None
    coverage=root/'planned_coverage/correctness'
    if all((coverage/name/'exit.json').exists() for name in ('planned_f4_reference','planned_f4')):
        reference=parse_arm(coverage/'planned_f4_reference',steps=1)
        elastic=parse_arm(coverage/'planned_f4',steps=1)
        if reference['outputs'].keys()!=elastic['outputs'].keys():
            raise ValueError('Supplementary coverage prompt/rank identities differ')
        differences=[key for key in reference['outputs']
            if reference['outputs'][key]['tokens']!=elastic['outputs'][key]['tokens']]
        supplement=dict(requests=len(elastic['outputs']),steps=1,
            token_mismatches=len(differences),
            answer_mismatches=sum(reference['outputs'][key]['answer']!=elastic['outputs'][key]['answer']
                for key in reference['outputs']),
            shadow_floors=elastic['shadow_floors'],shadow_checks=len(elastic['shadows']),
            pass_token_parity=not differences,configured_min_floor_observed=4 in elastic['shadow_floors'],
            diagnostic_only=True,
            workload='Controlled role permutation of the original first-step prompt pairs using previously observed greedy lengths. Not production scheduling or a performance point.',
            sources=[{key:arm[key] for key in ('log','log_sha256')} for arm in (reference,elastic)])
    status=parity_status(pairs,supplement)
    result=dict(status=status,
        pairs=pairs,planned_f4_coverage_supplement=supplement,within_arm_actor_updates=False,
        floor_reporting_policy='Report configured minimum and actual observed floors separately. Reaching the configured minimum is not a validity requirement and does not trigger additional runs.',
        updated_weight_handoff='Tested separately by instrumented real-update lifecycle arms. Not inferred from these frozen runs.')
    (root/'CORRECTNESS_RESULT.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    report=analyze();print(json.dumps(report,indent=2))
    raise SystemExit(0 if report['status']=='PASS' else 1)
