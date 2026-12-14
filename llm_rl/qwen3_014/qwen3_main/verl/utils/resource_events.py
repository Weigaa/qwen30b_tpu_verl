"""Opt-in host-visible phase intervals. No synchronization or model mutation."""
from contextlib import contextmanager
import json
import os
import time

@contextmanager
def resource_phase(stage,rank,step):
    if os.getenv('VLLM_ROLLOUT_RESOURCE_PROFILE')!='1':
        yield
        return
    start=time.time()
    print('RESOURCE_PHASE_EVENT '+json.dumps(dict(stage=stage,rank=rank,step=step,event='begin',time=start)),flush=True)
    try:yield
    finally:
        end=time.time()
        print('RESOURCE_PHASE_EVENT '+json.dumps(dict(stage=stage,rank=rank,step=step,event='end',time=end,duration_s=end-start)),flush=True)
