#!/usr/bin/env python3
"""Inventory existing evidence without treating old smoke as new paired proof."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    pilots=[]
    for p in sorted((REPO/'validation_results').glob('*/ADAFLOOR*SUMMARY.json')):
        record=json.loads(p.read_text())
        if not isinstance(record,dict):continue
        boundary=record.get('claim_boundary','')
        pilots.append(dict(path=str(p),sha256=sha(p),status=record.get('status'),
            claim_boundary=boundary,qualifies_as_new_full_workload_parity=False,
            reason='Historical short n1 gate, serialized outputs rather than retained token IDs, earlier sleep/graph lifecycle.'))
    report=dict(status='ARCHIVE_AUDIT_COMPLETE',historical_main_model_gates=pilots,
        reusable_current_results=['Three-seed two-epoch primary matrix','P4 no-TailGuard control',
            'Frozen quota/MinSkew pair','Code task controls','Three N4 graph sidecar service runs',
            'Configured graph/eager controls','Short-training heldout quality','Dual EP8 worker composition'],
        no_rerun_for_completed_results=True,
        current_evidence_boundaries=dict(sidecar_shadow='Qwen2.5 sidecar only, not primary MoE',
            native_shadow_launcher='Short-response one-step Full16, not cross-floor multi-step proof',
            memory_ownership_default_ranks=[0,4,7],all_rank_peak_proven_by_default=False),
        remaining_hardware_gates=['Main MoE matched token parity across actual floors and native lifecycle',
            'Four frozen prediction perturbation windows','Ten consecutive N2 real actor-update steps with16-rank memory audit',
            'Planned F4 memory instrumentation if archived boundaries are insufficient'],
        batch16_code_support=dict(present=True,branch='singleton_prompts',hardware_validated_here=False),
        source_sha256={name:sha(REPO/name) for name in ('tools/build_mode1_length_sorted_e2e_plan.py',
            'run_native_sleep_graph_shadow_parity.sh','verl/utils/npu_memory_audit.py')})
    (HERE/'ARCHIVE_AUDIT.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(status=report['status'],historical_pilots=len(pilots),equivalent_full_protocol_pilots=0)))


if __name__=='__main__':main()
