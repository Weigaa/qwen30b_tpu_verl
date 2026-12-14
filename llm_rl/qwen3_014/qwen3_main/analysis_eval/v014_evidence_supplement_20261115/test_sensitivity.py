from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_sensitivity import arm_launch,POINTS,replace_values
from run_correctness import ROOT


class SensitivityTests(unittest.TestCase):
    def test_both_methods_are_frozen_and_use_one_parameter_point(self):
        for point,(n,cap) in POINTS.items():
            for method in ('vanilla','natural_f2'):
                out,env,command=arm_launch(ROOT,point,method)
                self.assertEqual(env['ROLLOUT_N'],str(n))
                self.assertEqual(env['MAX_RESPONSE_LENGTH'],str(cap))
                self.assertEqual(env['TRAIN_BATCH_SIZE'],'16' if point=='batch16' else '32')
                self.assertEqual(env['VLLM_ROLLOUT_DEBUG_GENERATE_ONLY'],'1')
                self.assertEqual(env['VLLM_ROLLOUT_SLEEP_LEVEL'],'2')
                self.assertEqual(env['TASK_QUEUE_ENABLE'],'1')
                self.assertIn('actor_rollout_ref.actor.optim.lr=0',command)
                self.assertIn('actor_rollout_ref.rollout.temperature=0.9',command)
                if method=='vanilla':
                    self.assertTrue(command[1].endswith('run_mode0_no_shrink_baseline.sh'))
                    self.assertNotIn('ADAFLOOR_PREBUILT_PLAN_DIR',env)
                    self.assertIn('++actor_rollout_ref.rollout.engine_kwargs.vllm.num_gpu_blocks_override=2975',command)
                    self.assertEqual(env['VLLM_ASCEND_ENABLE_ELASTIC_PARALLEL_SHRINK'],'0')
                else:
                    self.assertIn('ADAFLOOR_PREBUILT_PLAN_DIR',env)

    def test_option_replacement_rejects_unknown_flags(self):
        self.assertEqual(replace_values(['tool','--n','16'],{'--n':8}),['tool','--n','8'])
        with self.assertRaises(ValueError):replace_values(['tool'],{'--n':8})


if __name__=='__main__':unittest.main()
