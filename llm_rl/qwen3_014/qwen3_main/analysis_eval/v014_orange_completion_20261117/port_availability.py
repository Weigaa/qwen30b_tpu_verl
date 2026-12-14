"""Mechanical, isolated migration of the existing expert retrieval algorithms.

This generator copies licensed source through AST spans, records provenance,
and makes the small v0.14 API adaptations explicit. It never launches NPUs.
Production MoE/worker implementations are not overwritten.
"""
import ast
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
OLD=REPO.parents[1]/'qwen3_011/qwen3_shrink_aware'

NZ_CPU_COPY_METHOD='''    def _copy_formatted_cpu_assignment_runs(self,slot,assignments,cpu_w13,cpu_w2):
        aliases=getattr(self,'_availability_cpu_copy_aliases',None)
        if aliases is None:aliases=self._availability_cpu_copy_aliases={}
        for dst_start,src_start,length in self._assignment_runs(assignments):
            for name,base,source in (('w13',slot.w13,cpu_w13),('w2',slot.w2,cpu_w2)):
                view=base[dst_start:dst_start+length]
                key=(name,base.data_ptr(),dst_start,length,tuple(base.shape))
                alias=aliases.get(key)
                if alias is None:
                    alias=torch.empty(tuple(view.shape),device=base.device,dtype=base.dtype)
                    alias=torch_npu.npu_format_cast(alias,torch_npu.get_npu_format(base))
                    torch_npu.npu_change_data_ptr(alias,base,view.storage_offset())
                    aliases[key]=alias
                staged=source[src_start:src_start+length].to(device=base.device,non_blocking=True)
                alias.copy_(staged,non_blocking=True)

'''


def spans(source,node):
    start=min([node.lineno]+[d.lineno for d in getattr(node,'decorator_list',[])])
    return '\n'.join(source.splitlines()[start-1:node.end_lineno])


def klass(tree,name):
    return next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==name)


def generate():
    old_moe=OLD/'vllm_ascend/ops/fused_moe.py'
    old_worker=OLD/'vllm_ascend/worker/worker_v1.py'
    current=REPO/'vllm_ascend/ops/fused_moe_legacy.py'
    source=old_moe.read_text();tree=ast.parse(source)
    modern=current.read_text();mt=ast.parse(modern)
    # Keep v0.14's expert-map property adapter and host-only restore logic.
    cls=klass(tree,'AscendFusedMoE');mc=klass(mt,'AscendFusedMoE')
    init=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
    lines=source.splitlines()
    edits=[]
    # Accept only explicitly handled v0.14 kwargs in the compatibility wrapper.
    old_init=spans(source,init)
    adapted=old_init.replace('        layer_idx: Optional[int] = -1,\n',
        '        layer_idx: Optional[int] = -1,\n        **v014_kwargs,\n',1)
    adapted=adapted.replace('        torch.nn.Module.__init__(self)',
        '''        unsupported={key:value for key,value in v014_kwargs.items()
            if value is not None and value is not False and value!=0
            and not (key=='routed_scaling_factor' and value==1.0)
            and not (key=='is_act_and_mul' and value is True)
            and key not in ('expert_mapping','routing_method_type','router_logits_dtype')}
        if unsupported:
            raise ValueError(f'Unsupported availability-study features: {unsupported}')
        torch.nn.Module.__init__(self)
        self._lossless_primary_prefix_row_count_host = num_experts // get_ep_group().world_size
        if layer_idx < 0:
            from vllm.model_executor.models.utils import extract_layer_index
            layer_idx = extract_layer_index(prefix)''',1)
    adapted=adapted.replace('            tp_size_=(tp_size if tp_size is not None else',
        '            pcp_size_=1,\n            tp_size_=(tp_size if tp_size is not None else',1)
    edits.append((init.lineno-1,init.end_lineno,adapted))
    for name in ('_get_lossless_primary_prefix_row_count','restore_lossless_full_world_primary_layout'):
        target=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name==name)
        replacement=next(n for n in mc.body if isinstance(n,ast.FunctionDef) and n.name==name)
        edits.append((target.lineno-1,target.end_lineno,spans(modern,replacement)))
    for start,end,value in sorted(edits,reverse=True):lines[start:end]=value.splitlines()
    text='\n'.join(lines)+'\n'
    text=text.replace('        self.moe_quant_config = None\n','')
    start=text.index('    def _get_cached_dispatch_remap(')
    end=text.index('    @staticmethod\n    def _copy_row(',start)
    remap=text[start:end].replace(
        '        cache_key = (str(device), topology_signature)',
        '''        grouped_dual=(int(getattr(layer,'elastic_execution_mode',0))==5
                      and _mode5_group_cpu_remote_slot_order())
        cache_key = (str(device), topology_signature,
                     int(layer.layer_idx) if grouped_dual else None)''',1)
    remap=remap.replace('''        if cached is None:
            dispatch_log2phy''','''        if cached is None:
            if grouped_dual:
                local_order=self._ordered_mode3_slot_expert_ids(layer)
                gathered=[None]*active_rank_count
                torch.distributed.all_gather_object(gathered,local_order,group=layer.ep_group.cpu_group)
                if any(len(order)!=owned_per_rank for order in gathered):
                    raise RuntimeError('Dual-source runtime slot counts disagree with ownership')
                rank_owned=gathered
            dispatch_log2phy''',1)
    text=text[:start]+remap+text[end:]
    start=text.index('    def _copy_npu_assignment_runs(')
    end=text.index('    def _copy_cpu_assignments_to_stage(',start)
    copy_npu=text[start:end].replace('''        if not assignments:
            return''','''        if not assignments:
            return
        if dst.device.type=='npu' and torch_npu.get_npu_format(dst)==29:
            from vllm_ascend.ops.availability_storage import copy_formatted_run
            for dst_start,src_start,rows in self._assignment_runs(assignments):
                copy_formatted_run(self,dst,dst_start,src,src_start,rows,async_copy=async_copy)
            return''',1)
    text=text[:start]+copy_npu+text[end:]
    start=text.index('    def _copy_cpu_assignments_to_runtime_direct(')
    end=text.index('    @staticmethod\n    def _copy_rows',start)
    direct=text[start:end].replace('''        if not cpu_assignments:
            return''','''        if not cpu_assignments:
            return
        if (slot.w13.device.type=='npu'
                and (torch_npu.get_npu_format(slot.w13)==29
                     or torch_npu.get_npu_format(slot.w2)==29)):
            self._copy_formatted_cpu_assignment_runs(slot,cpu_assignments,cpu_w13,cpu_w2)
            return''',1)
    text=text[:start]+direct+NZ_CPU_COPY_METHOD+text[end:]
    text=text.replace('''        if self.elastic_moe_mode != "lossless" or not expert_ids:
            return {}
        safe_mode1_cpu_export''',
        '''        if self.elastic_moe_mode != "lossless" or not expert_ids:
            return {}
        if (int(getattr(self,'elastic_execution_mode',0)) in (2,3,5)
                and getattr(self,'lossless_hybrid_active',False)):
            return {int(expert):self._get_lossless_cpu_pair_for_expert(int(expert))
                    for expert in expert_ids}
        safe_mode1_cpu_export''',1)
    text=text.replace('''        target.lossless_runtime_activated = False
        return had_runtime''',
        '''        target.lossless_runtime_activated = False
        if reason == 'Qwen3MoeModel.load_weights':
            target._clear_lossless_cpu_shadow_state(drop_buffers=True)
        return had_runtime''',1)
    text=text.replace('''            runtime_w13_storage[slot_idx].copy_(
                source_w13, non_blocking=True)
            runtime_w2_storage[slot_idx].copy_(
                source_w2, non_blocking=True)''',
        '''            for name,storage,source in (('w13',runtime_w13_storage,source_w13),
                                        ('w2',runtime_w2_storage,source_w2)):
                if storage.device.type=='npu' and torch_npu.get_npu_format(storage)==29:
                    target_view=self._lossless_p2p_alias_for_range(
                        storage,slot_idx,1,cache_kind=f'availability_cpu_{name}')
                    target_view.copy_(source.unsqueeze(0).to(device=storage.device),
                                      non_blocking=False)
                else:
                    storage[slot_idx].copy_(source,non_blocking=True)''',1)
    text=text.replace('''        dispatch_topk_ids = (
            logical_topk_ids if ids_already_runtime_remapped else
            dispatch_log2phy[logical_topk_ids])''',
        '        dispatch_topk_ids = dispatch_log2phy[logical_topk_ids]',1)
    text=text.replace('ids_already_runtime_remapped=True)',
                      'ids_already_runtime_remapped=False)')
    text=text.replace('''        with marker_ctx:
            return self._execute_single_wave(
                layer=layer,
                hidden_states=x,
                logical_topk_ids=logical_topk_ids,''',
        '''        with marker_ctx:
            return self._execute_single_wave(
                layer=layer,
                hidden_states=x,
                logical_topk_ids=topk_ids,''',1)
    text=text.replace('                _log_reload_diag("after_weight_format_cast")',
        '                # Rebind prefix views after format conversion replaces storage.\n'
        '                layer.set_lossless_runtime_prefix_views()\n'
        '                _log_reload_diag("after_weight_format_cast")',1)
    text=text.replace('        self.dynamic_eplb = get_ascend_config().dynamic_eplb\n',
        '        self.dynamic_eplb = get_ascend_config().dynamic_eplb\n'
        '        self.use_aclgraph = False  # Common eager path for all study arms.\n',1)
    text=text.replace('    def _restore_stashed_lossless_primary_prefix(self, *, force: bool = False) -> None:\n',
        '    def _restore_stashed_lossless_primary_prefix(self, *, force: bool = False) -> None:\n'
        '        if getattr(self,"_availability_native_sleep_unmapped",False):\n'
        '            self.lossless_saved_primary_prefix_w13=None\n'
        '            self.lossless_saved_primary_prefix_w2=None\n'
        '            return  # Current-source reload restores values after weights wake.\n',1)
    props='\n\n'.join(spans(modern,n) for n in mc.body
        if isinstance(n,ast.FunctionDef) and n.name=='expert_map')
    text=text.replace('    moe_counter = -1','    moe_counter = -1\n\n'+props,1)
    # Map the changed vLLM expert-map API without importing production legacy
    # (which registers an opaque op and would create a duplicate class path).
    text=text.replace('FusedMoE, UnquantizedFusedMoEMethod, determine_expert_map)',
        'FusedMoE, UnquantizedFusedMoEMethod, determine_expert_map as _vllm_determine_expert_map)')
    adapter=next(n for n in mt.body if isinstance(n,ast.FunctionDef) and n.name=='determine_expert_map')
    text=text.replace('_MODE3_TIMING_COUNTS = defaultdict(int)',
        '_MODE3_TIMING_COUNTS = defaultdict(int)\n\n'+spans(modern,adapter),1)
    # Retain this backend's v0.14 replica placement, not the optional v0.11
    # balanced-cyclic API extension absent from the current placement helper.
    text=text.replace('self.global_redundant_expert_num,\n                        prefer_balanced_cyclic=(\n                            self.elastic_execution_mode == 1)))',
        'self.global_redundant_expert_num))')
    text=text.replace('self.global_redundant_expert_num,\n                prefer_balanced_cyclic=(self.elastic_execution_mode == 1))',
        'self.global_redundant_expert_num)')
    text=text.replace('                    logger.warning(\n                        "Mode3 fallback to mode2 wave path:',
        '                    raise RuntimeError("Availability study forbids mode3 fallback") from err\n'
        '                    logger.warning(\n                        "Mode3 fallback to mode2 wave path:',1)
    text=text.replace('        slot.prefetch_cpu_path = cpu_path',
        '        layer._availability_cpu_h2d_bytes = getattr(layer,"_availability_cpu_h2d_bytes",0) + len(cpu_assignments) * (layer.w13_weight[0].numel()*layer.w13_weight.element_size()+layer.w2_weight[0].numel()*layer.w2_weight.element_size())\n'
        '        slot.prefetch_cpu_path = cpu_path',1)
    text=text.replace('            source_w2 = self.lossless_cpu_w2_weight[cpu_slot]',
        '            source_w2 = self.lossless_cpu_w2_weight[cpu_slot]\n'
        '            self._availability_cpu_h2d_bytes = getattr(self,"_availability_cpu_h2d_bytes",0) + source_w13.numel()*source_w13.element_size()+source_w2.numel()*source_w2.element_size()',1)
    text='''# Generated by analysis_eval/v014_orange_completion_20261117/port_availability.py
# Experimental eager-only comparison. Production implementation is unchanged.
'''+text
    dest=REPO/'vllm_ascend/ops/availability_experiment.py'
    text+='\nfrom vllm_ascend.ops.availability_instrumentation import install\ninstall(globals())\n'
    ast.parse(text);dest.write_text(text)

    ws=old_worker.read_text();wt=ast.parse(ws)
    base=(REPO/'vllm_ascend/worker/worker_v1.py').read_text();bt=ast.parse(base)
    methods={n.name:n for n in klass(wt,'NPUWorker').body if isinstance(n,ast.FunctionDef)}
    inherited={n.name for n in klass(bt,'NPUWorker').body if isinstance(n,ast.FunctionDef)}
    selected={'_prepare_lossless_shrink_payload','_preload_lossless_shrink_import_weights',
              '_refresh_elastic_parallel_state','_stream_lossless_layer_cpu_import_weights',
              '_stream_lossless_hybrid_import_weights_p2p',
              # The native names exist but retain older signatures/storage
              # semantics than the selected retrieval implementations.
              '_iter_lossless_hybrid_import_chunks',
              '_export_lossless_expert_cpu_weight_batch'}
    selected|={name for name in methods if 'mode4' in name}
    while True:
        deps={n.attr for name in selected for n in ast.walk(methods[name])
              if isinstance(n,ast.Attribute) and isinstance(n.value,ast.Name)
              and n.value.id=='self'}
        extra=(deps&methods.keys())-inherited-selected
        if not extra:break
        selected|=extra
    functions={n.name:n for n in wt.body if isinstance(n,ast.FunctionDef)}
    names={n.id for name in selected for n in ast.walk(methods[name]) if isinstance(n,ast.Name)}
    globals_=names&functions.keys()
    while True:
        deps={n.id for name in globals_ for n in ast.walk(functions[name]) if isinstance(n,ast.Name)}
        extra=(deps&functions.keys())-globals_
        if not extra:break
        globals_|=extra
    header='''# Generated licensed algorithm migration. See PORT_PROVENANCE.json.
from __future__ import annotations
import gc
import math
import os
import threading
import time
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from typing import Any, Optional
import torch
import torch.nn as nn
import torch.distributed as dist
import torch_npu
from vllm.config import set_current_vllm_config
from vllm.logger import logger
from vllm.distributed.parallel_state import get_dp_group, get_ep_group, get_tp_group, get_world_group
from vllm_ascend import envs as envs_ascend
from vllm_ascend.distributed.parallel_state import get_mc2_group
from vllm_ascend.shrink_aware.planner import parse_rank_list, parse_stage_survivor_ranks
from vllm_ascend.worker.worker_v1 import NPUWorker as NativeWorker
'''
    body='\n\n'.join(spans(ws,n) for n in wt.body
        if isinstance(n,ast.FunctionDef) and n.name in globals_)
    body+='\n\nclass AvailabilityAlgorithms:\n\n'
    body+='\n\n'.join(spans(ws,n) for n in klass(wt,'NPUWorker').body
        if isinstance(n,ast.FunctionDef) and n.name in selected)
    # A contiguous slice can still alias native-sleep storage. The source
    # service explicitly owns its independent snapshot until stop ACK.
    body=body.replace('        for layer_idx, module in layers.items():\n',
        '        self._availability_snapshot_layers={}\n'
        '        for layer_idx, module in layers.items():\n',1)
    body=body.replace('            for remote_slot in needed_slots:\n                raw_w13 = module.w13_weight[remote_slot:remote_slot + 1]\n                raw_w2 = module.w2_weight[remote_slot:remote_slot + 1]',
        '            if not needed_slots:\n                continue\n'
        '            rows=max(needed_slots)+1\n'
        '            snapshot=SimpleNamespace(w13_weight=module.w13_weight[:rows].clone(memory_format=torch.contiguous_format),\n'
        '                w2_weight=module.w2_weight[:rows].clone(memory_format=torch.contiguous_format))\n'
        '            self._availability_snapshot_layers[int(layer_idx)]=snapshot\n'
        '            for remote_slot in needed_slots:\n'
        '                raw_w13 = snapshot.w13_weight[remote_slot:remote_slot + 1]\n'
        '                raw_w2 = snapshot.w2_weight[remote_slot:remote_slot + 1]',1)
    body=body.replace('self._mode4_remote_expert_tensor_cache = expert_cache',
        'torch.npu.synchronize()\n        layers=self._availability_snapshot_layers\n'
        '        self._mode4_remote_expert_tensor_cache = expert_cache\n'
        '        self._availability_snapshot_ready.set()')
    body=body.replace('        owner_rank_set = {int(rank) for rank in owner_ranks}',
        '        layers=self._availability_snapshot_layers\n'
        '        owner_rank_set = {int(rank) for rank in owner_ranks}',1)
    body=body.replace('                logger.exception(\n                    "%s remote cache service failed:',
        '                self._availability_remote_error=repr(exc)\n'
        '                logger.exception(\n                    "%s remote cache service failed:',1)
    body=body.replace('        execution_mode = int(envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE)\n        mode_name = f"Mode{execution_mode}" if execution_mode in (4, 5) \\\n            else "Mode4"\n        cpu_group = world_group.cpu_group',
        '        torch.npu.set_device(self.model_runner.device)\n'
        '        execution_mode = int(envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE)\n'
        '        mode_name = f"Mode{execution_mode}" if execution_mode in (4, 5) else "Mode4"\n'
        '        cpu_group = world_group.cpu_group',1)
    text='\n'.join(ws.splitlines()[:18])+'\n'+header+'\n'+body+'\n'
    dest_worker=REPO/'vllm_ascend/worker/availability_algorithms.py'
    ast.parse(text);dest_worker.write_text(text)
    provenance=dict(source_moe=str(old_moe),source_worker=str(old_worker),
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (old_moe,old_worker,current)},selected_worker_methods=sorted(selected),
        copied_global_helpers=sorted(globals_),
        generated_sha256={str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (dest,dest_worker)},
        scope='Opt-in eager experiment algorithms; inherits v0.14 native allocator/sleep and worker execution')
    (HERE/'PORT_PROVENANCE.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(json.dumps(dict(worker_methods=len(selected),worker_lines=len(text.splitlines()),
        moe_lines=len(dest.read_text().splitlines()))))


if __name__=='__main__':generate()
