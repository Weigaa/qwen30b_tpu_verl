import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

import torch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('boundary_shadow',ROOT/'vllm_ascend/worker/boundary_shadow.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def setup_shadow(monkeypatch):
    monkeypatch.setenv('VLLM_ASCEND_BOUNDARY_SHADOW','1')
    monkeypatch.setenv('VLLM_ASCEND_BOUNDARY_SHADOW_CHECKS','1')
    context=NS(cudagraph_runtime_mode='full',capturing=False,attn_metadata={})
    group=NS(ranks=[0],unique_name='test')
    config=ModuleType('vllm.config');config.CUDAGraphMode=NS(FULL='full',NONE='none')
    distributed=ModuleType('vllm.distributed');distributed.get_dp_group=lambda:group
    forward=ModuleType('vllm.forward_context');forward.get_forward_context=lambda:context
    for name,value in [('vllm.config',config),('vllm.distributed',distributed),('vllm.forward_context',forward)]:
        monkeypatch.setitem(sys.modules,name,value)
    monkeypatch.setattr(torch.npu,'synchronize',lambda:None)
    monkeypatch.setattr(torch.distributed,'get_rank',lambda:0)
    return context,group


def test_disabled_shadow_has_no_extra_forward(monkeypatch):
    monkeypatch.delenv('VLLM_ASCEND_BOUNDARY_SHADOW',raising=False)
    hidden=object()
    assert module.check_boundary(None,hidden,{},0,'dummy') is hidden


def test_one_check_per_step_and_topology_including_dummy(monkeypatch):
    context,group=setup_shadow(monkeypatch)
    hidden=torch.tensor([[1.,2.],[3.,4.]])
    calls=[]
    class Model:
        def __call__(self,**kwargs):calls.append(context.cudagraph_runtime_mode);return hidden.clone()
        def compute_logits(self,value):return value
        def named_modules(self):return []
    runner=NS(model=Model(),_mode1_forward_audit={},_boundary_shadow_step=1,
        input_batch=NS(req_ids=['a','b']))
    module.check_boundary(runner,hidden,{},2,'live')
    module.check_boundary(runner,hidden,{},2,'live')
    assert calls==['none'] and context.cudagraph_runtime_mode=='full'
    runner._boundary_shadow_step=2
    module.check_boundary(runner,hidden,{},0,'dummy')
    group.ranks=[1]
    module.check_boundary(runner,hidden,{},0,'dummy')
    assert calls==['none']*3


def test_capture_and_non_generation_are_never_shadowed(monkeypatch):
    context,_=setup_shadow(monkeypatch)
    hidden=torch.tensor([[1.,2.]])
    runner=NS(_mode1_forward_audit={})
    context.capturing=True
    assert module.check_boundary(runner,hidden,{},1,'live') is hidden
    context.capturing=False;runner._mode1_forward_audit=None
    assert module.check_boundary(runner,hidden,{},1,'live') is hidden


def test_live_and_dummy_runner_paths_both_call_same_diagnostic():
    source=(ROOT/'vllm_ascend/worker/model_runner_v1.py').read_text()
    assert 'self.input_batch.num_reqs, "live")' in source
    assert 'model_kwargs, 0, "dummy")' in source


def test_padded_negative_infinity_is_not_a_nan_logit_difference(monkeypatch,capsys):
    setup_shadow(monkeypatch)
    hidden=torch.tensor([[1.,2.]])
    class Model:
        def __call__(self,**kwargs):return hidden.clone()
        def compute_logits(self,value):
            return torch.cat((value,torch.full((value.shape[0],1),float('-inf'))),dim=1)
        def named_modules(self):return []
    runner=NS(model=Model(),_mode1_forward_audit={},_boundary_shadow_step=1,
        input_batch=NS(req_ids=['a']))
    module.check_boundary(runner,hidden,{},1,'live')
    row=json.loads(capsys.readouterr().out.split('MAIN_MOE_BOUNDARY_SHADOW ',1)[1])
    assert row['logit_max_abs']==0. and row['mismatch_count']==0
    assert not row['global_failed']
