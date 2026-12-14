import ast
from pathlib import Path
from types import SimpleNamespace as NS


def test_highwater_json_options_belong_to_serializer_not_logger():
    path=Path(__file__).resolve().parents[1]/'verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py'
    calls=[node for node in ast.walk(ast.parse(path.read_text()))
           if isinstance(node,ast.Call) and node.args
           and isinstance(node.args[0],ast.Constant)
           and node.args[0].value=='RESOURCE_HIGHWATER %s']
    assert len(calls)==1
    call=calls[0]
    assert not call.keywords
    payload=call.args[1]
    assert isinstance(payload,ast.Call)
    assert any(kw.arg=='sort_keys' for kw in payload.keywords)


def test_highwater_tracks_true_pool_usage_without_changing_pool():
    path=Path(__file__).resolve().parents[1]/'vllm/v1/core/block_pool.py'
    cls=next(x for x in ast.parse(path.read_text()).body if isinstance(x,ast.ClassDef) and x.name=='BlockPool')
    fn=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='_record_live_block_peak')
    env={};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),env)
    pool=NS(num_gpu_blocks=1024,get_num_free_blocks=lambda:1000)
    env['_record_live_block_peak'](pool);assert pool._adafloor_peak_used_blocks==24
    pool.get_num_free_blocks=lambda:800
    env['_record_live_block_peak'](pool);assert pool._adafloor_peak_used_blocks==224
    pool.get_num_free_blocks=lambda:1023
    env['_record_live_block_peak'](pool);assert pool._adafloor_peak_used_blocks==224
    assert pool.num_gpu_blocks==1024
