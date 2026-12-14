"""One-device correctness diagnostic, not an expert-availability performance result."""
import ast
import logging
import os
from pathlib import Path
from types import SimpleNamespace as NS

import torch
import torch_npu


def main():
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=os.getenv('SLOT_COPY_ALLOW_INTERNAL','0')=='1'
    source=(Path(__file__).resolve().parents[2]/'vllm_ascend/ops/availability_experiment.py').read_text()
    cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='AscendFusedMoE')
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='materialize_hybrid_resident_experts')
    namespace=dict(torch=torch,torch_npu=torch_npu,logger=logging.getLogger('slot_copy'),_maybe_pin_cpu_tensor=lambda x:x)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'<actual materialize>','exec'),namespace)
    original=ast.unparse(fn)
    variants=dict(current=namespace[fn.name])
    # Reconstruct the superseded row-copy statements only inside this
    # diagnostic, so the reported failing baseline remains reproducible.
    loop_start=original.index("        for name, storage, source in")
    loop_end=original.index("    new_expert_map =",loop_start)
    legacy=original[:loop_start]+'''        runtime_w13_storage[slot_idx].copy_(source_w13, non_blocking=True)
        runtime_w2_storage[slot_idx].copy_(source_w2, non_blocking=True)
'''+original[loop_end:]
    scope=dict(namespace);exec(compile(ast.parse(legacy),'<superseded row copy>','exec'),scope)
    variants['superseded_2D_copy']=scope[fn.name]
    def alias_copy(base,slot,source):
        view=base[slot:slot+1]
        alias=torch.empty(tuple(view.shape),device=base.device,dtype=base.dtype)
        alias=torch_npu.npu_format_cast(alias,torch_npu.get_npu_format(base))
        torch_npu.npu_change_data_ptr(alias,base,view.storage_offset())
        alias.copy_(source.unsqueeze(0).to(device=base.device),non_blocking=False)
    text=legacy
    for weight in ('w13','w2'):
        text=text.replace(f'runtime_{weight}_storage[slot_idx].copy_(source_{weight}, non_blocking=True)',
            f'alias_copy(runtime_{weight}_storage,slot_idx,source_{weight})')
    scope=dict(namespace,alias_copy=alias_copy);exec(compile(ast.parse(text),'<zero offset copy>','exec'),scope)
    variants['alias_copy']=scope[fn.name]
    for name,blocking in [('slice_async',False),('slice_blocking',True)]:
        text=legacy
        for weight in ('w13','w2'):
            text=text.replace(f'runtime_{weight}_storage[slot_idx].copy_(source_{weight}, non_blocking=True)',
                f'runtime_{weight}_storage[slot_idx:slot_idx + 1].copy_(source_{weight}.unsqueeze(0), non_blocking={blocking})')
        scope=dict(namespace);exec(compile(ast.parse(text),'<3D row copy>','exec'),scope)
        variants[name]=scope[fn.name]
    target=[1,0,3,2,5,4,7,6]
    cpu13=torch.arange(1,9,dtype=torch.bfloat16).view(8,1,1).expand(8,1536,2048).clone().pin_memory()
    cpu2=torch.arange(1,9,dtype=torch.bfloat16).view(8,1,1).expand(8,2048,768).clone().pin_memory()
    for name,method in variants.items():
        layer=NS(lossless_hybrid_active=True,lossless_hybrid_resident_capacity=8,
            moe_config=NS(num_local_experts=8),
            _lossless_p2p_alias_for_range=lambda base,slot,rows,**kw:make_alias(base,slot,rows),
            lossless_hybrid_resident_expert_ids=list(range(8)),lossless_hybrid_owned_expert_ids=list(range(8)),
            lossless_cpu_w13_weight=cpu13,lossless_cpu_w2_weight=cpu2,
            w13_weight=torch.nn.Parameter(cpu13.npu(),requires_grad=False),
            w2_weight=torch.nn.Parameter(cpu2.npu(),requires_grad=False),
            lossless_mode5_cpu_shadow_row_by_expert={},lossless_cpu_shadow_local_slots={i:i for i in range(8)},
            ensure_lossless_cpu_shadow=lambda:None,_can_reuse_loaded_prefix_for_hybrid=lambda *a:True,
            lossless_hybrid_reuse_log_budget=0,layer_idx=0,elastic_original_num_experts=128,
            _set_lossless_expert_map_cpu_from_active=lambda x:None,
            lossless_hybrid_active_rank_index=0,lossless_hybrid_rank_resident_expert_ids=[list(range(8))],
            lossless_hybrid_rank_lru=[list(range(8))])
        requested_format=int(os.getenv('SLOT_COPY_FORMAT','2'))
        layer.w13_weight.data=torch_npu.npu_format_cast(layer.w13_weight.data,requested_format)
        layer.w2_weight.data=torch_npu.npu_format_cast(layer.w2_weight.data,requested_format)
        method(layer,target)
        torch.npu.synchronize()
        actual=layer.runtime_w13_weight.cpu()
        expected=cpu13[target]
        print(name,'correct=',torch.equal(actual,expected),
              'format=',torch_npu.get_npu_format(layer.w13_weight),
              'heads=',actual[:,0,0].float().tolist(),'metadata=',layer.lossless_hybrid_resident_expert_ids,flush=True)
        del layer,actual,expected
        torch.npu.empty_cache()


def make_alias(base,slot,rows):
    view=base[slot:slot+rows]
    alias=torch.empty(tuple(view.shape),device=base.device,dtype=base.dtype)
    alias=torch_npu.npu_format_cast(alias,torch_npu.get_npu_format(base))
    torch_npu.npu_change_data_ptr(alias,base,view.storage_offset())
    return alias


if __name__=='__main__':main()
