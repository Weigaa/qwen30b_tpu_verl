"""CPU-only topology/protocol checks, no accelerator initialization."""
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import torch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('composition',ROOT/'tools/run_mlsys_worker_composition.py')
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)


def worker_method(name):
    tree=ast.parse((ROOT/'vllm_ascend/worker/worker_v1.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='NPUWorker')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name==name)
    env={'torch':torch}
    exec(compile(ast.Module(body=[method],type_ignores=[]),'<worker-method>','exec'),env)
    return env[name]


def test_original_ep_groups_are_two_independent_worlds():
    obj=SimpleNamespace(_elastic_original_dp_size=8,_elastic_original_tp_size=1,
                        _elastic_original_pp_size=1)
    for name in ('_build_original_dp_group_ranks','_build_original_ep_group_ranks','_build_original_mc2_group_ranks'):
        assert worker_method(name)(obj,16)==[list(range(8)),list(range(8,16))]


def test_initial_shrink_source_is_local_ep_world(monkeypatch):
    monkeypatch.setattr(torch.distributed,'get_rank',lambda:11)
    obj=SimpleNamespace(_build_original_ep_group_ranks=lambda _: [list(range(8)),list(range(8,16))])
    assert worker_method('_original_local_elastic_group_ranks')(obj,16)==list(range(8,16))
    obj._original_local_elastic_group_ranks=lambda _:list(range(8,16))
    assert worker_method('_get_previous_active_ranks_for_shrink')(obj,16)==list(range(8,16))
    obj._elastic_current_active_ranks=[12,13,14,15]
    assert worker_method('_get_previous_active_ranks_for_shrink')(obj,16)==[12,13,14,15]


def test_full16_default_source_is_unchanged(monkeypatch):
    monkeypatch.setattr(torch.distributed,'get_rank',lambda:11)
    obj=SimpleNamespace(_build_original_ep_group_ranks=lambda _: [list(range(16))])
    assert worker_method('_original_local_elastic_group_ranks')(obj,16)==list(range(16))


def test_capture_and_sleep_are_real_and_protocol_is_bounded(tmp_path):
    env,command=runner.build_launch(tmp_path)
    assert env['VLLM_DP_SIZE']=='8'
    assert env['ROLLOUT_DP_SIZE_OVERRIDE']=='8'
    assert env['VLLM_ASCEND_ELASTIC_LOCAL_GROUP_CREATION']=='1'
    assert env['VLLM_ROLLOUT_DEBUG_GENERATE_ONLY']=='1'
    assert env['TASK_QUEUE_ENABLE']=='1'
    assert env['ADAFLOOR_ACLGRAPH_MODE']=='FULL_DECODE_ONLY'
    assert env['VLLM_ASCEND_ELASTIC_ACLGRAPH_DYNAMIC_DISABLE']=='0'
    assert env['VLLM_ROLLOUT_NATIVE_SLEEP_MODE']=='1'
    assert env['VLLM_ROLLOUT_MANUAL_FREE_CACHE_ENGINE']=='0'
    assert env['VLLM_ROLLOUT_SLEEP_LEVEL']=='2'
    assert env['TRAINER_TOTAL_TRAINING_STEPS']=='5'
    assert env['SAVE_CKPT_ENABLE']=='0'
    assert int(env['HCCL_IF_BASE_PORT'])+8192<32768
    assert env['VERL_SIDECAR_ENABLE']=='0'
    assert any(str(runner.suite.COMMON) in x for x in command)


def test_group_creation_is_local_only_when_requested():
    source=(ROOT/'vllm/distributed/parallel_state.py').read_text()
    assert 'use_local_synchronization: bool = False' in source
    assert 'if use_local_synchronization and self.rank not in ranks:' in source
    assert 'self.unique_name+":device"' in source
    assert 'self.unique_name+":cpu"' in source
    patched=(ROOT/'vllm_ascend/patch/worker/patch_distributed.py').read_text()
    assert 'use_local_synchronization: bool = False' in patched
    assert 'if use_local_synchronization and self.rank not in ranks:' in patched
    assert 'self.unique_name+":device"' in patched
    assert 'self.unique_name+":cpu"' in patched


def test_local_group_hash_uses_kind_and_creation_identity_not_live_pg_count(monkeypatch):
    import hashlib,threading
    from unittest.mock import patch
    import torch.distributed.distributed_c10d as c10d
    tree=ast.parse((ROOT/'vllm/distributed/parallel_state.py').read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_new_group_with_stable_local_name')
    env={'torch':torch,'hashlib':hashlib,'patch':patch,
         '_local_group_creation_lock':threading.Lock()}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<stable-local-pg>','exec'),env)
    def fake(ranks,**kwargs):
        assert kwargs['use_local_synchronization']
        return c10d._hash_ranks_to_str(ranks)
    monkeypatch.setattr(torch.distributed,'new_group',fake)
    fn=env['_new_group_with_stable_local_name']
    dp=fn([4,5,6,7],'gloo','dp:0')
    assert dp==fn([4,5,6,7],'gloo','dp:0')
    assert dp!=fn([4,5,6,7],'gloo','ep:0')
    assert dp!=fn([4,5,6,7],'gloo','dp:1')


def test_disjoint_physical_reuse_decomposition():
    path=ROOT/'tools/analyze_worker_composition.py'
    spec=importlib.util.spec_from_file_location('decomposition',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    ready={r:(80 if r<8 else 100) for r in range(16)}
    ready[0]=20;ready[8]=50
    result=module.decompose(ready,{0,8})
    assert result['inter_worker_rank_s']==160
    assert result['intra_worker_rank_s']==110
    assert result['total_reusable_rank_s']==270
    assert result['multiplier_over_worker_only']==270/160


def test_no_shrink_has_no_intra_worker_credit_for_cleanup_jitter():
    path=ROOT/'tools/analyze_worker_composition.py'
    spec=importlib.util.spec_from_file_location('decomposition',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    result=module.decompose({r:float(r) for r in range(16)},set())
    assert result['intra_worker_rank_s']==0
    assert result['total_reusable_rank_s']==result['inter_worker_rank_s']


def test_traceback_classifier_only_accepts_specific_tbe_shutdown_race():
    import pytest
    spec=importlib.util.spec_from_file_location('decomposition',ROOT/'tools/analyze_worker_composition.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    known='Traceback (most recent call last):\n File "/usr/local/Ascend/cann-8.5.0/python/site-packages/tbe/common/repository_manager/utils/common.py", line 110, in daemon_process\n os.kill(mgr_pid, signal.SIGKILL)\nProcessLookupError: [Errno 3] No such process\n'
    assert len(module.classify_tracebacks(known))==1
    with pytest.raises(RuntimeError):
        module.classify_tracebacks('Traceback (most recent call last):\n File "model.py", line 1\nRuntimeError: broken graph\n')
