import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


trace=load('pure_baseline_tail_trace',ROOT/'vllm/v1/engine/dummy_tail_audit.py')
runner=load('pure_baseline_dp2_runner',ROOT/'tools/run_baseline_dp2ep8_dummy.py')


class BaselineTailTests(unittest.TestCase):
    def test_one_record_per_local_and_global_boundary(self):
        rows=[];now=[1.]
        def emit(fmt,payload):rows.append(json.loads(payload))
        audit=trace.DummyTailAudit(1,9,emit=emit,clock=lambda:now[0])
        audit.after_local_step(False,False)
        audit.after_local_step(True,False)
        now[0]=3.;audit.after_local_step(False,False)
        audit.after_local_step(False,False)
        now[0]=6.;audit.after_global_step(False);audit.after_global_step(False)
        self.assertEqual([r['event'] for r in rows],['local_active','local_done','worker_done'])
        self.assertEqual([r['time'] for r in rows],[1.,3.,6.])
        self.assertTrue(all(r['rank']==9 and r['worker']==1 for r in rows))

    def test_disabled_probe_does_not_access_rank_or_create_state(self):
        core=SimpleNamespace()
        with patch.dict(os.environ,{'VLLM_BASELINE_DUMMY_TAIL_AUDIT':'0'},clear=True):
            self.assertIsNone(trace.audit_for(core))
        self.assertFalse(hasattr(core,'_baseline_dummy_tail_audit'))

    def test_step_state_is_reset(self):
        core=SimpleNamespace()
        with patch.dict(os.environ,{'VLLM_BASELINE_DUMMY_TAIL_AUDIT':'1',
                'VLLM_BASELINE_DUMMY_TAIL_STEP':'1','RANK':'0'},clear=True):
            first=trace.audit_for(core)
            os.environ['VLLM_BASELINE_DUMMY_TAIL_STEP']='2'
            self.assertIsNot(first,trace.audit_for(core))
            self.assertEqual(core._baseline_dummy_tail_audit.step,2)

    def test_disjoint_decomposition_identity(self):
        local={r:2. if r<8 else 3. for r in range(16)}
        finished={r:10. if r<8 else 12. for r in range(16)}
        row=runner.decompose(local,finished)
        self.assertEqual(row['intra_worker_rank_s'],136.)
        self.assertEqual(row['inter_worker_rank_s'],16.)
        self.assertEqual(row['total_completed_local_tail_rank_s'],152.)

    def test_pure_baseline_contract(self):
        env,command=runner.build_launch(Path('/tmp/baseline_dp2ep8_unit_only'))
        self.assertEqual(env['ROLLOUT_DP_SIZE_OVERRIDE'],'8')
        self.assertEqual(env['VLLM_ASCEND_ENABLE_ELASTIC_PARALLEL_SHRINK'],'0')
        self.assertEqual(env['VLLM_ASCEND_SHRINK_AWARE_ENABLE'],'0')
        self.assertEqual(env['VLLM_ROLLOUT_SHRINK_AWARE_SHORT_STEP_CAP_ENABLE'],'0')
        self.assertEqual(env['VLLM_ROLLOUT_FORCE_ELASTIC_MOE_POLICY'],'0')
        self.assertEqual(env['VLLM_ROLLOUT_DEBUG_GENERATE_ONLY'],'1')
        self.assertEqual(env['DATA_SHUFFLE'],'False')
        self.assertEqual(env['TRAINER_TOTAL_TRAINING_STEPS'],'5')
        self.assertEqual(env['VLLM_ROLLOUT_SLEEP_LEVEL'],'2')
        self.assertFalse(any(k.startswith('ADAFLOOR_') for k in env))
        self.assertIn('run_mode0_no_shrink_baseline.sh',command[1])
        self.assertIn('actor_rollout_ref.rollout.cudagraph_mode=FULL_DECODE_ONLY',command)
        self.assertIn('actor_rollout_ref.actor.optim.lr=0',command)

    def test_queue_waits_for_predecessor_and_two_idle_checks(self):
        states=[]
        idle='No running processes found\n'*8
        with patch.object(runner,'controller_alive',side_effect=[True,False,False]), \
                patch.object(runner.subprocess,'check_output',return_value=idle), \
                patch.object(runner,'save',side_effect=lambda path,row:states.append(row)), \
                patch.object(runner.time,'sleep') as pause:
            runner.wait_for_devices(Path('/tmp/unused_baseline_queue'),True,123)
        self.assertEqual(pause.call_count,2)
        self.assertTrue(states[0]['preceding_controller_alive'])
        self.assertEqual(states[0]['consecutive_idle_checks'],0)
        self.assertEqual(states[1]['consecutive_idle_checks'],1)

    def test_nonqueued_run_refuses_occupied_devices(self):
        with patch.object(runner,'controller_alive',return_value=False), \
                patch.object(runner.subprocess,'check_output',return_value='occupied'), \
                patch.object(runner.time,'sleep') as pause:
            with self.assertRaisesRegex(RuntimeError,'NPUs are occupied'):
                runner.wait_for_devices(Path('/tmp/unused_baseline_queue'),False,None)
        pause.assert_not_called()


if __name__=='__main__':unittest.main()
