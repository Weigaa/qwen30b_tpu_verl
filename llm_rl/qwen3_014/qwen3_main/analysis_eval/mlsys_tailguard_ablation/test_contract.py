import importlib.util
from pathlib import Path
import tempfile
import unittest

spec=importlib.util.spec_from_file_location('p4_tailguard_test',Path(__file__).with_name('run_p4_no_tailguard.py'))
runner=importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def plans(cap=16384):
    return [dict(step=s,tail_guard_enabled=cap<16384,tail_guard_response_cap=cap,
                 selected_floor=4 if s<3 else 8 if s<5 else 16,
                 rank_to_source_idx={'0':[s,s+5]},aclgraph_capture_sizes=[1,4,8,13,17,25,29,32])
            for s in range(1,6)]


class ContractTests(unittest.TestCase):
    def test_disabled_and_global_limit(self):
        runner.validate_disabled(plans())
        with self.assertRaises(ValueError):runner.validate_disabled(plans(8192))

    def test_duplicate_or_missing_step_rejected(self):
        p=plans();p[-1]['step']=4
        with self.assertRaises(ValueError):runner.validate_disabled(p)
        with self.assertRaises(ValueError):runner.validate_disabled(plans()[:-1])

    def test_cap_only_plan_difference_allowed(self):
        runner.compare_initial_plan(plans(),plans(8192))

    def test_assignment_floor_bucket_changes_rejected(self):
        for key,value in [('selected_floor',16),('rank_to_source_idx',{'0':[777,888]}),
                          ('aclgraph_capture_sizes',[16,32])]:
            p=plans();p[0][key]=value
            with self.assertRaises(ValueError):runner.compare_initial_plan(p,plans(8192))

    def test_runtime_environment_only_intervention(self):
        root=Path(tempfile.gettempdir())/'not_launched_tailguard_contract'
        base=runner.suite.arm_env(root,0,'planned_f4')
        actual=runner.arm_env(root,0)
        changed={k for k in set(base)|set(actual) if base.get(k)!=actual.get(k)}
        self.assertLessEqual(changed,set(runner.OVERRIDES)|{'RAY_TMPDIR','MODE1_PLAN_ONLY'})
        for key in ('TASK_QUEUE_ENABLE','ADAFLOOR_ACLGRAPH_MODE',
                    'VLLM_ROLLOUT_SLEEP_LEVEL','HCCL_BUFFSIZE',
                    'VLLM_ASCEND_MODE1_PARITY_MAX_KV_TOKENS_FLOOR4',
                    'VLLM_ASCEND_MODE1_PARITY_MAX_KV_TOKENS_FLOOR8'):
            self.assertEqual(actual[key],base[key])
        self.assertEqual(actual['DYNAMIC_DISABLE_TAIL_GUARD'],'1')
        self.assertEqual(actual['DYNAMIC_SHORT_STEP_CAP_ENABLE'],'0')
        self.assertEqual(actual['DYNAMIC_EXPECT_NO_RESPONSE_CAPS'],'1')


if __name__=='__main__':unittest.main()
