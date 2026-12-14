"""Opt-in host event timestamps for fixed-world offline DP/EP diagnostics.

No device synchronization, collectives, sampling, or scheduling changes.
The caller reuses its existing output processor's unfinished-request predicate.
"""
import json
import logging
import os
import time


class DummyTailAudit:
    def __init__(self, step, rank, emit=None, clock=time.time):
        self.step, self.rank = int(step), int(rank)
        self.clock = clock
        self.emit = emit or logging.getLogger(__name__).warning
        self.seen_active = False
        self.local_done = None
        self.worker_done = None

    def record(self, event, now):
        row = dict(event=event, step=self.step, rank=self.rank,
                   worker=self.rank // 8, time=now,
                   source='output_processor_has_unfinished_requests_after_output')
        self.emit('BASELINE_DUMMY_TAIL %s', json.dumps(row, sort_keys=True))

    def after_local_step(self, local_unfinished, model_executed):
        if local_unfinished or model_executed:
            if not self.seen_active:
                self.seen_active = True
                self.record('local_active', self.clock())
            if local_unfinished and self.local_done is not None:
                self.record('local_resumed', self.clock())
                self.local_done = None
        if self.seen_active and not local_unfinished and self.local_done is None:
            self.local_done = self.clock()
            self.record('local_done', self.local_done)

    def after_global_step(self, engines_running):
        if self.seen_active and not engines_running and self.worker_done is None:
            self.worker_done = self.clock()
            self.record('worker_done', self.worker_done)


def audit_for(core):
    if os.environ.get('VLLM_BASELINE_DUMMY_TAIL_AUDIT', '0') != '1':
        return None
    step = int(os.environ.get('VLLM_BASELINE_DUMMY_TAIL_STEP', '-1'))
    if step < 1:
        return None
    audit = getattr(core, '_baseline_dummy_tail_audit', None)
    if audit is None or audit.step != step:
        audit = DummyTailAudit(step, int(os.environ['RANK']))
        core._baseline_dummy_tail_audit = audit
    return audit
