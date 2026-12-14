import importlib.util
import math
from pathlib import Path
import sys
import unittest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import offline_analysis as analysis


class OfflineEvidenceTests(unittest.TestCase):
    def test_censored_pairs_excluded_from_error_ratio(self):
        rows=[dict(predicted_max=100,actual_max=120,actual_global_censored=False,history_global_censored=False),
              dict(predicted_max=200,actual_max=180,actual_global_censored=False,history_global_censored=False),
              dict(predicted_max=300,actual_max=16384,actual_global_censored=True,history_global_censored=False),
              dict(predicted_max=16384,actual_max=15000,actual_global_censored=False,history_global_censored=True)]
        result=analysis.prediction_metrics(rows)
        self.assertEqual(result['uncensored_both'],2)
        self.assertEqual(result['underestimation_fraction'],.5)
        self.assertEqual(result['actual_over_predicted']['count'],2)

    def test_canonical_chat_wrappers(self):
        self.assertEqual(analysis.prompt_key('user\nx\nassistant\n'),'x')
        self.assertEqual(analysis.prompt_key('User: x\n\nAssistant:'),'x')

    def test_release_components_do_not_credit_floor16(self):
        from types import SimpleNamespace
        values=dict(rank_loads={i:i+1 for i in range(16)},feasible=True,
            rank_matching_objective='unit_test',rank_to_prompt_indices={i:[2*i,2*i+1] for i in range(16)})
        full=analysis.result_for_plan(SimpleNamespace(**values,selected_floor=16))
        small=analysis.result_for_plan(SimpleNamespace(**values,selected_floor=2))
        self.assertEqual(full['release_area'],0)
        self.assertEqual(small['release_area'],8*8+4*4+2*2)

    def test_real_histories_map_all_steps_without_positional_alias(self):
        directory=analysis.epoch_path(analysis.NOGUARD,0,'planned_f4',1)
        plans=analysis.json.loads((directory/'oracle/length_sorted_rank_plan.json').read_text())
        observed=analysis.history(directory)
        sources=set()
        for step in range(1,6):
            group=analysis.trace_group(directory,step,plans[step-1],observed)
            self.assertEqual(len(group),32)
            self.assertTrue(all(s.prompt_token_length>0 for s in group))
            self.assertFalse(sources.intersection(s.source_idx for s in group))
            sources.update(s.source_idx for s in group)
        self.assertEqual(len(sources),160)


if __name__=='__main__':unittest.main()
