import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import pytest

path=Path(__file__).resolve().parents[1]/'vllm_ascend/compilation/step_buckets.py'
spec=importlib.util.spec_from_file_location('step_bucket_shape_test',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

@pytest.mark.parametrize('sizes',[[8,9,10,11,12,13,15,16],[1,4,8,13,17,25,29,32]])
def test_real_workload_bucket_maximum_without_padding(sizes):
    runner=NS(max_num_reqs=32,compilation_config=NS(cudagraph_capture_sizes=sizes))
    assert not module.configure_step_buckets(runner,sizes)

def test_buckets_cannot_exceed_runner_capacity():
    with pytest.raises(ValueError):module.configure_step_buckets(NS(max_num_reqs=16),[1,32])
