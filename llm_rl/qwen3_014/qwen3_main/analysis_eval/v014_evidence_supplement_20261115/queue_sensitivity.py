#!/usr/bin/env python3
"""Wait without using NPUs until the core queue has finished all result audits."""
import hashlib
import json
import time
from run_correctness import ROOT,save


def main():
    expected=[ROOT/'prediction'/mode/'RESULT.json' for mode in ('normal','under_0p7','over_1p3','mixed')]
    expected += [ROOT/'memory'/policy/'RESULT.json' for policy in ('natural_f2','planned_f4')]
    try:
        while True:
            status=json.loads((ROOT/'EXTENSION_STATUS.json').read_text())
            if status['status'].startswith('STOPPED_'):
                raise RuntimeError('Core queue stopped. Sensitivity NPUs were not started.')
            if status['status'] in ('CORE_COMPLETE_AUDITED','CORE_RUNS_COMPLETE_WITH_COVERAGE_GAP'):
                break
            save(ROOT/'SENSITIVITY_STATUS.json',dict(status='WAITING_FOR_CORE_AUDITS',time=time.time()))
            time.sleep(20)
        if not all(path.exists() and json.loads(path.read_text())['status']=='COMPLETE_AUDITED' for path in expected):
            raise RuntimeError('Core completion marker has missing or invalid arm audits')
        save(ROOT/'CORE_AUDIT_PASS.json',dict(status='CORE_ARMS_COMPLETE_AUDITED',
            results={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in expected},time=time.time()))
        from run_sensitivity import run
        run(ROOT)
        save(ROOT/'SENSITIVITY_STATUS.json',dict(status='COMPLETE_AUDITED',time=time.time()))
        save(ROOT/'EXTENSION_STATUS.json',dict(status='CORE_AND_N8_8K_COMPLETE_AUDITED',time=time.time()))
    except Exception as exc:
        save(ROOT/'SENSITIVITY_STATUS.json',dict(status='STOPPED_AT_RUNTIME_OR_AUDIT_ERROR',
            error=f'{type(exc).__name__}: {exc}',time=time.time()))
        raise


if __name__=='__main__':main()
