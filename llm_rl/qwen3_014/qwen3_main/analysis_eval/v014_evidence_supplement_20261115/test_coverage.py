import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_planned_coverage import permute_plan,role_permutation
from run_correctness import ROOT
from analyze_correctness import parity_status
from frozen_graph_inputs import verify


class CoverageTests(unittest.TestCase):
    def test_configured_floor_is_not_a_pass_requirement(self):
        rows=[dict(pass_value=True,shadow_floors=[8,16],configured_min_floor=4,
            configured_min_floor_observed=False)]
        rows[0]['pass']=rows[0].pop('pass_value')
        self.assertEqual(parity_status(rows),'PASS')
        rows[0]['pass']=False
        self.assertEqual(parity_status(rows),'TOKEN_PARITY_MISMATCH')

    def test_whole_pairs_are_permuted_without_mutating_source(self):
        original=dict(rank_to_dataset_item_idx={str(r):[2*r,2*r+1] for r in range(16)},
            rank_loads={str(r):float(r+100) for r in range(16)},
            final_survivor_ranks=[12,13,14,15],kv_cap=133120,release_area=999,
            tail_guard_response_cap=5120,aclgraph_capture_sizes=[1,4,8,13,17,25,29,32])
        result=permute_plan(original,role_permutation({r:16-r for r in range(16)}))
        self.assertEqual(result['rank_to_dataset_item_idx']['15'],[0,1])
        self.assertEqual(result['rank_loads']['15'],100.)
        self.assertEqual(original['rank_to_dataset_item_idx']['0'],[0,1])
        self.assertIsNone(result['release_area'])
        for key in ('kv_cap','tail_guard_response_cap','aclgraph_capture_sizes','final_survivor_ranks'):
            self.assertEqual(result[key],original[key])

    def test_real_prepared_pair_has_matching_requests_and_resources(self):
        directory=ROOT/'planned_coverage/inputs'
        if not directory.exists():self.skipTest('Prepared diagnostic bundle absent')
        values=[]
        for name in ('planned_f4_reference','planned_f4'):
            bundle=directory/name;verify(bundle)
            values.append(json.loads((bundle/'length_sorted_rank_plan.json').read_text())[0])
        for key in ('rank_to_dataset_item_idx','rank_to_source_idx','kv_cap',
                'tail_guard_response_cap','aclgraph_capture_sizes'):
            self.assertEqual(values[0][key],values[1][key])
        self.assertEqual(values[0]['selected_floor'],16)
        self.assertEqual(values[1]['selected_floor'],4)
        pairs=values[1]['rank_to_dataset_item_idx'].values()
        self.assertEqual(sorted(i for pair in pairs for i in pair),list(range(32)))


if __name__=='__main__':unittest.main()
