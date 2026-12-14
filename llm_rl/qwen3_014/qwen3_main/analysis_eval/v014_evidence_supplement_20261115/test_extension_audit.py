"""Synthetic parser tests only. These files are not experimental evidence."""
from datetime import datetime,timedelta
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from analyze_extensions import analyze_arm,parse_rollout_seconds


class ExtensionAuditTests(unittest.TestCase):
    def test_concatenated_ray_prefix_does_not_change_numeric_duration(self):
        self.assertEqual(parse_rollout_seconds(
            '=> rollout_output_time_s: 465.082060(TaskRunner pid=352936)'),465.082060)
        self.assertEqual(parse_rollout_seconds('=> rollout_output_time_s: 3.000000'),3.)
        for value in ('nan','-1','0','3oops','1e999'):
            with self.subTest(value=value),self.assertRaises(ValueError):
                parse_rollout_seconds('=> rollout_output_time_s: '+value)

    def test_preemption_and_shallower_actual_floor_remain_valid(self):
        with tempfile.TemporaryDirectory(prefix='synthetic_evidence_parser_') as directory:
            root=Path(directory);epoch=root/'epoch_001'
            for name in ('logs','oracle','rollout_data'):(epoch/name).mkdir(parents=True)
            (root/'exit.json').write_text(json.dumps(dict(exit_code=0)))
            (epoch/'oracle/length_sorted_rank_plan.json').write_text(json.dumps([
                dict(step=s,selected_floor=2) for s in range(1,6)]))
            logs=[]
            for step in range(1,6):
                begin=datetime(2026,11,15,0,0)+timedelta(seconds=step*10)
                for rank in range(16):
                    prefix=f'(WorkerDict pid={1000+rank}) '+(begin+timedelta(seconds=1)).strftime('%Y-%m-%d %H:%M:%S,000')
                    audit=dict(step=step,rank=rank,complete=True,full_iterations=10,
                        eager_iterations=1,global_prefill_iterations=1,preemptions=int(step==1 and rank==0))
                    logs.append(prefix+' => MODE1_STEP_RUNTIME_AUDIT '+json.dumps(audit))
                    logs.append(prefix+' => TAILGUARD_CAP_AUDIT '+json.dumps(dict(step=step,rank=rank,max_tokens=4096)))
                end=(begin+timedelta(seconds=3)).strftime('%Y-%m-%d %H:%M:%S,000')
                logs.append('(TaskRunner pid=999) '+end+' => rollout_output_time_s: 3.000000')
                if step==3:logs[-1]+='(TaskRunner pid=999) Training Progress: 60%'
                rows=[dict(input=f'synthetic_prompt_{(step-1)*32+p}',output='synthetic answer',score=1.,
                    vllm_raw_response_len=5) for p in range(32) for _ in range(16)]
                (epoch/f'rollout_data/{step}.jsonl').write_text('\n'.join(map(json.dumps,rows))+'\n')
            (epoch/'logs/synthetic.txt').write_text('\n'.join(logs)+'\n')
            report=analyze_arm(root,'prediction','normal')
            self.assertEqual(report['status'],'COMPLETE_AUDITED')
            self.assertEqual(report['preemptions'],1)
            self.assertTrue(all(row['planned_floor']==2 and row['actual_min_floor']==16
                for row in report['step_results'].values()))
            self.assertEqual(report['occupied_rank_s_bounds'],[240.,240.])
            self.assertEqual(report['response_tokens'],12800)


if __name__=='__main__':unittest.main()
