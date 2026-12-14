#!/usr/bin/env python3
"""Read-only DCMI observer; no NPU contexts, model changes or job launches."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HELPER=Path('/data/adafloor_graph_results/mlsys_v014_hbm_diagnostic_20261017/control/probe_memory.py')


def state(pid):
    p=Path(f'/proc/{pid}')
    try:
        fields=(p/'stat').read_text().rsplit(')',1)[1].split()
        return fields[0],fields[19],(p/'cmdline').read_bytes()
    except FileNotFoundError:return None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--seed',type=int,choices=(0,2,3),required=True)
    p.add_argument('--pid',type=int,required=True)
    a=p.parse_args();initial=state(a.pid)
    if (not initial or initial[0]=='Z' or b'run_p4_no_tailguard.py' not in initial[2]
            or str(a.root).encode() not in initial[2]):raise RuntimeError('Live scoped controller required')
    out=a.root/f'resource_monitor_seed{a.seed}';out.mkdir(exist_ok=False)
    write=lambda name,value:(out/name).write_text(json.dumps(value,indent=2)+'\n')
    write('manifest.json',dict(pid=a.pid,seed=a.seed,start_ticks=initial[1],
        started_utc=datetime.now(timezone.utc).isoformat(),helper=str(HELPER),
        helper_sha256=hashlib.sha256(HELPER.read_bytes()).hexdigest(),creates_npu_context=False,
        internal_npu_synchronization=False,automatic_training_launch_or_retry=False))
    env=dict(os.environ,HBM_DIAG_ROOT=str(out),HBM_DIAG_PHASE_MEMORY_LOG='0')
    with (out/'sampler.log').open('x') as log:
        sampler=subprocess.Popen([sys.executable,str(HELPER),'sample'],env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            while True:
                current=state(a.pid)
                if current is None or current[0]=='Z' or current[1]!=initial[1]:break
                if sampler.poll() is not None:raise RuntimeError('Sampler exited prematurely')
                time.sleep(5)
        finally:
            (out/'STOP_SAMPLING').touch()
            try:sampler.wait(timeout=15)
            except subprocess.TimeoutExpired:
                sampler.terminate();sampler.wait(timeout=5)
            write('observer_exit.json',dict(ended_utc=datetime.now(timezone.utc).isoformat(),
                sampler_exit_code=sampler.returncode,controller_terminal=True))


if __name__=='__main__':main()
