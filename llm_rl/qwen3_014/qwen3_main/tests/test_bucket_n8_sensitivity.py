import itertools
from pathlib import Path
import sys
import pytest
import ast

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from aclgraph_bucket_plan import optimal_capture_sizes,predicted_global_occupancy


def test_n8_uses_sixteen_actual_local_responses():
    ranks={rank:[2]*8+[4]*8 for rank in range(16)}
    histogram=predicted_global_occupancy(ranks,response_cap=10,max_local_batch_size=16)
    assert histogram=={16:2,8:2}
    sizes,padding=optimal_capture_sizes(histogram,8,max_local_batch_size=16)
    assert len(sizes)==8 and sizes[-1]==16 and padding==0


def test_default_n16_output_is_preserved():
    ranks={rank:[2]*16+[4]*16 for rank in range(16)}
    histogram=predicted_global_occupancy(ranks,response_cap=10)
    assert histogram=={32:2,16:2}
    assert optimal_capture_sizes(histogram,8)==optimal_capture_sizes(histogram,8,max_local_batch_size=32)


def test_dynamic_solver_matches_small_bruteforce():
    histogram={1:3,2:1,3:5,4:2}
    sizes,padding=optimal_capture_sizes(histogram,2,max_local_batch_size=4)
    def cost(buckets):return sum((min(b for b in buckets if b>=size)-size)*rounds for size,rounds in histogram.items())
    assert padding==min(cost([first,4]) for first in range(1,4))
    assert cost(sizes)==padding


def test_wrong_response_count_fails_instead_of_padding_with_dummies():
    with pytest.raises(ValueError):
        predicted_global_occupancy({rank:[1]*16 for rank in range(16)},response_cap=10)


def test_runtime_accepts_actual_n8_and_singleton_response_count():
    path=Path(__file__).resolve().parents[1]/'verl/experimental/dataset/shrink_aware_assignment.py'
    fn=next(node for node in ast.parse(path.read_text()).body
        if isinstance(node,ast.FunctionDef) and node.name=='_validate_capture_sizes')
    env={};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),env)
    validate=env['_validate_capture_sizes']
    validate([8,9,10,11,12,13,15,16],8,16)
    validate([1,4,8,13,17,25,29,32],8,32)
    with pytest.raises(ValueError):validate([8,9,10,11,12,13,15,16],8,32)
