#!/usr/bin/env python3
"""Sequential, restartable remaining core evidence without rerunning finished arms."""
import json
import time
from run_correctness import ROOT,save
from run_extensions import await_correctness,execute,MODES


def main():
    try:
        await_correctness(ROOT)
        for name in MODES:execute(ROOT,'prediction',name)
        for name in ('natural_f2','planned_f4'):execute(ROOT,'memory',name)
        from analyze_correctness import analyze
        report=analyze(ROOT)
        if report['status']!='PASS':raise RuntimeError('Final correctness audit failed')
        save(ROOT/'EXTENSION_STATUS.json',dict(
            status='CORE_COMPLETE_AUDITED',
            correctness=report['status'],sensitivity='Not yet executed',time=time.time()))
    except Exception as exc:
        save(ROOT/'EXTENSION_STATUS.json',dict(status='STOPPED_AT_RUNTIME_OR_AUDIT_ERROR',
            error=f'{type(exc).__name__}: {exc}',time=time.time()))
        raise


if __name__=='__main__':main()
