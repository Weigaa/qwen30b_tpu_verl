#!/usr/bin/env python3
"""Passive timestamped AICore/HBM and16-endpoint HCCS observations."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import threading
import time

OLD=Path('/workspace/cann-recipes-train/llm_rl/qwen3_011/qwen3_shrink_aware')


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


class Sampler:
    def __init__(self,directory):
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        self.stop=threading.Event();self.threads=[]
    def start(self):
        for target in (self.util,self.hccs):
            thread=threading.Thread(target=target,daemon=True);thread.start();self.threads.append(thread)
    def finish(self):
        self.stop.set()
        for thread in self.threads:thread.join(timeout=45)
        if any(thread.is_alive() for thread in self.threads):raise RuntimeError('Device sampler did not terminate')
    def util(self):
        parser=module('legacy_passive_util',OLD/'internal/sample_npu_util.py')
        with (self.directory/'util_samples.jsonl').open('x') as stream:
            while not self.stop.is_set():
                start=time.time()
                result=subprocess.run(['npu-smi','info'],capture_output=True,text=True,timeout=30)
                end=time.time();rows=[]
                for line in result.stdout.splitlines():
                    match=parser.DEVICE_RE.search(line)
                    if match:rows.append({key:(int(value) if key!='bus' else value) for key,value in match.groupdict().items()})
                processes=[dict(card=int(card),chip=int(chip),driver_pid=int(pid))
                    for card,chip,pid in re.findall(r'\|\s*(\d+)\s+(\d+)\s*\|\s*(\d+)\s*\|',result.stdout)]
                stream.write(json.dumps(dict(begin=start,end=end,returncode=result.returncode,
                    devices=rows,processes=processes,complete=len(rows)==16))+'\n');stream.flush()
                self.stop.wait(1.)
    def hccs(self):
        sampler=module('legacy_passive_hccs',OLD/'analysis_eval/sample_hccs_bw.py')
        def sample(endpoint):
            begin=time.time()
            try:row=sampler.sample_endpoint(*endpoint,1);return dict(begin=begin,end=time.time(),**row)
            except Exception as exc:return dict(begin=begin,end=time.time(),card=endpoint[0],chip=endpoint[1],error=str(exc))
        with (self.directory/'hccs_samples.jsonl').open('x') as stream,ThreadPoolExecutor(max_workers=16) as pool:
            while not self.stop.is_set():
                rows=list(pool.map(sample,[(card,chip) for card in range(8) for chip in range(2)]))
                complete=not any('error' in row for row in rows)
                stream.write(json.dumps(dict(begin=min(row['begin'] for row in rows),end=max(row['end'] for row in rows),
                    endpoints=rows,complete=complete,
                    fabric_GB_s=sum(row.get('tx_gbps',0)+row.get('rx_gbps',0) for row in rows)/2 if complete else None))+'\n')
                stream.flush();self.stop.wait(.25)
