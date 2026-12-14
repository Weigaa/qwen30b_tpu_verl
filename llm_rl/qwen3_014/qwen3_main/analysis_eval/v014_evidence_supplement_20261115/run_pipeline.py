#!/usr/bin/env python3
"""Wait for the two running preparation gates, then run only the core arms."""
import argparse
import json
from pathlib import Path
import time

from run_correctness import ROOT,save
from run_extensions import await_correctness,execute,MODES


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--prepare-pid',type=int,required=True)
    args=parser.parse_args();root=args.root.resolve()
    try:
        # Never race or silently repeat a CPU planner whose output is still
        # being written by the independently running preparation process.
        while not (root/'extension_protocol.json').exists():
            command=Path(f'/proc/{args.prepare_pid}/cmdline')
            if not command.exists() or b'run_extensions.py' not in command.read_bytes():
                raise RuntimeError('CPU preparation ended without a complete protocol. Inspect preserved planner logs, do not silently retry.')
            status=json.loads((root/'STATUS.json').read_text())
            if status.get('status')=='FAILED':
                raise RuntimeError('Correctness runtime failed. Additional NPU arms were not started.')
            save(root/'EXTENSION_STATUS.json',dict(status='WAITING_FOR_CPU_PREPARATION_AND_CORRECTNESS',time=time.time()))
            time.sleep(20)
        await_correctness(root)
        for name in MODES:execute(root,'prediction',name)
        for name in ('natural_f2','planned_f4'):execute(root,'memory',name)
        save(root/'EXTENSION_STATUS.json',dict(status='COMPLETE_AUDITED',time=time.time()))
    except Exception as exc:
        save(root/'EXTENSION_STATUS.json',dict(status='STOPPED_AT_GATE_OR_RUNTIME_FAILURE',
            error=f'{type(exc).__name__}: {exc}',time=time.time()))
        raise


if __name__=='__main__':main()
