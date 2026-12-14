"""Host-only executed-path counters for the opt-in eager comparison."""
from collections import Counter
from functools import wraps
import hashlib
import json
import logging
import os
import time


def install(namespace):
    logger=namespace['logger']
    # In particular, do not charge CPU-swap for a per-token wave INFO log
    # absent from the other mechanisms. Warnings and audit events stay on.
    logger.setLevel(logging.WARNING)
    cls=namespace['AscendUnquantizedFusedMoEMethod']
    def wrap(method,name):
        @wraps(method)
        def call(self,*args,**kwargs):
            layer=kwargs.get('layer')
            if layer is None:layer=args[0]
            result=method(self,*args,**kwargs)
            counts=getattr(layer,'_availability_executed_paths',None)
            if counts is None:counts=layer._availability_executed_paths=Counter()
            floor=len(getattr(layer,'lossless_hybrid_active_ranks',[]))
            key=(floor,name)
            context=namespace['get_forward_context']()
            live=bool(getattr(context,'availability_live_decode',False))
            logged=getattr(layer,'_availability_logged_signatures',None)
            if logged is None:logged=layer._availability_logged_signatures=set()
            signature=(floor,name,live)
            if signature not in logged:
                logger.warning('EXPERT_MECHANISM_AUDIT %s',json.dumps(dict(
                    time=time.time(),rank=namespace['torch'].distributed.get_rank(),
                    mode=layer.elastic_execution_mode,layer=layer.layer_idx,
                    floor=floor,path=name,executed=True,live_decode=live),sort_keys=True))
                logged.add(signature)
            counts[key]+=1
            return result
        return call
    for name in ('_execute_mode2_single_dispatch_hybrid',
                 '_execute_mode3_single_dispatch_hybrid',
                 '_execute_mode3_fused_experts_hybrid',
                 '_execute_mode3_single_rank_allgather_hybrid'):
        setattr(cls,name,wrap(getattr(cls,name),name))
    layer_cls=namespace['AscendFusedMoE']
    original_materialize=layer_cls.materialize_hybrid_resident_experts
    @wraps(original_materialize)
    def materialize(self,*args,**kwargs):
        result=original_materialize(self,*args,**kwargs)
        probe=getattr(self,'_availability_live_materialize_probe',None)
        if probe is not None and os.getenv('VLLM_ROLLOUT_WEIGHT_VALUE_AUDIT')=='1':
            probe()
        # The same operation prepares residency during a topology rebuild,
        # outside any forward context. Only audit actual live execution.
        try:
            context=namespace['get_forward_context']()
        except AssertionError:
            return result
        if (self.elastic_execution_mode==2
                and getattr(context,'availability_live_decode',False)):
            signature=(len(self.lossless_hybrid_active_ranks),'materialize_hybrid_resident_experts',True)
            logged=getattr(self,'_availability_logged_signatures',None)
            if logged is None:logged=self._availability_logged_signatures=set()
            if signature not in logged:
                logger.warning('EXPERT_MECHANISM_AUDIT %s',json.dumps(dict(
                    time=time.time(),rank=namespace['torch'].distributed.get_rank(),
                    mode=2,layer=self.layer_idx,floor=signature[0],
                    path=signature[1],executed=True,live_decode=True),sort_keys=True))
                logged.add(signature)
        return result
    layer_cls.materialize_hybrid_resident_experts=materialize
    manager_cls=namespace['Mode3DoubleBufferManager']
    original_bind=manager_cls.bind_current_layer
    @wraps(original_bind)
    def bind(self,layer,*args,**kwargs):
        result=original_bind(self,layer,*args,**kwargs)
        if (os.getenv('VLLM_ROLLOUT_WEIGHT_VALUE_AUDIT')=='1'
                and layer.elastic_execution_mode in (3,5)):
            signature=tuple(layer.lossless_hybrid_active_ranks)
            checked=getattr(layer,'_availability_bound_sample_checks',None)
            if checked is None:checked=layer._availability_bound_sample_checks=set()
            if signature not in checked:
                check_bound_samples(namespace,layer)
                checked.add(signature)
        probe=getattr(layer,'_availability_bound_weight_probe',None)
        if probe is not None and not getattr(layer,'_availability_bound_weight_probe_done',False):
            probe()
            layer._availability_bound_weight_probe_done=True
        return result
    manager_cls.bind_current_layer=bind
    if os.getenv('VLLM_ROLLOUT_WEIGHT_VALUE_AUDIT')=='1':
        install_mc2_input_audit(namespace)


def install_mc2_input_audit(namespace):
    """Correctness-only guard before CANN submission, never a timed wrapper."""
    from vllm_ascend.ops.moe.token_dispatcher import TokenDispatcherWithMC2
    original=TokenDispatcherWithMC2.token_dispatch
    if getattr(original,'_availability_input_audit',False):return
    torch=namespace['torch'];logger=namespace['logger']
    @wraps(original)
    def checked(self,*args,**kwargs):
        context=namespace['get_forward_context']()
        if not getattr(context,'availability_live_decode',False):
            return original(self,*args,**kwargs)
        names=('hidden_states','topk_weights','topk_ids','row_idx','expert_map',
               'log2phy','global_redundant_expert_num','shared_experts',
               'quantized_x_for_share','dynamic_scale_for_share','mc2_mask')
        values=dict(zip(names,args));values.update(kwargs)
        hidden=values['hidden_states'];ids=values['topk_ids'];mask=values.get('mc2_mask')
        group=namespace['get_mc2_group']()
        fields=dict(rank=torch.distributed.get_rank(),layer=getattr(context,'layer_idx',None),
            ep_world_size=self.ep_world_size,ep_rank=self.ep_rank_id,
            actual_world_size=group.world_size,actual_ep_rank=group.rank_in_group,
            expert_count=self.num_experts,hidden_shape=list(hidden.shape),
            topk_shape=list(ids.shape),mask_shape=list(mask.shape) if mask is not None else None)
        signature=(self.ep_world_size,self.num_experts)
        counts=getattr(self,'_availability_input_counts',None)
        if counts is None:counts=self._availability_input_counts=Counter()
        if counts[signature]<2:
            logger.warning('MC2_INPUT_BEFORE_SYNC %s',json.dumps(fields,sort_keys=True))
        torch.npu.synchronize()
        fields.update(topk_min=int(ids.min().item()),topk_max=int(ids.max().item()))
        if counts[signature]<2:
            logger.warning('MC2_INPUT_AUDIT %s',json.dumps(fields,sort_keys=True))
        counts[signature]+=1
        if (self.ep_world_size!=group.world_size or self.ep_rank_id!=group.rank_in_group
                or fields['topk_min']<0 or fields['topk_max']>=self.num_experts
                or (mask is not None and mask.shape[0]!=hidden.shape[0])):
            raise RuntimeError(f'Availability MC2 input/topology contract violated: {fields}')
        return original(self,*args,**kwargs)
    checked._availability_input_audit=True
    TokenDispatcherWithMC2.token_dispatch=checked


def check_bound_samples(namespace,layer):
    torch=namespace['torch'];failed=[];checked=0
    mapping=layer.expert_map.detach().cpu().tolist()
    dispatch=layer.lossless_runtime_dispatch_log2phy.detach().cpu().tolist()
    rank_index=layer.lossless_hybrid_active_rank_index
    local_count=layer.active_local_num_experts
    wrong_order=[dict(expert=expert,slot=slot,dispatch=dispatch[expert],
                      expected=rank_index*local_count+slot)
                 for expert,slot in enumerate(mapping)
                 if slot>=0 and dispatch[expert]!=rank_index*local_count+slot]
    namespace['logger'].warning('DISPATCH_SLOT_ORDER_AUDIT %s',json.dumps(dict(
        rank=namespace['torch'].distributed.get_rank(),layer=layer.layer_idx,
        floor=len(layer.lossless_hybrid_active_ranks),failed=len(wrong_order),details=wrong_order[:6]),sort_keys=True))
    if wrong_order:raise RuntimeError(f'Dispatch IDs disagree with bound expert slot order: {wrong_order[:6]}')
    expected_samples=getattr(layer,'_availability_global_sample_digests',None)
    if expected_samples:
        for expert,slot in enumerate(mapping):
            if slot<0:continue
            for projection in ('gate_proj','up_proj','down_proj'):
                wanted,shape=expected_samples[(expert,projection)]
                tensor=(layer.runtime_w2_weight if projection=='down_proj' else layer.runtime_w13_weight)[slot].detach()
                if projection=='down_proj':
                    if tuple(tensor.shape)!=shape:tensor=tensor.t()
                else:
                    width,hidden=shape
                    if tuple(tensor.shape)==(hidden,2*width):tensor=tensor.t()
                    offset=width if projection=='up_proj' else 0
                    tensor=tensor[offset:offset+width]
                flat=tensor.reshape(-1)
                indices=torch.tensor([i*(flat.numel()-1)//31 for i in range(32)],device=flat.device,dtype=torch.long)
                values=flat.index_select(0,indices).cpu().contiguous()
                digest=hashlib.sha256(values.view(torch.uint8).numpy().tobytes()).hexdigest()
                checked+=1
                if digest!=wanted:
                    failed.append(dict(expert=expert,slot=slot,projection=projection,
                                       actual_sample_sha256=digest,expected_sample_sha256=wanted,
                                       cpu_source=expert in getattr(layer,'lossless_mode5_cpu_shadow_row_by_expert',{}),
                                       remote_source=expert in getattr(layer,'lossless_mode4_remote_source_by_expert',{})))
        namespace['logger'].warning('BOUND_CHECKPOINT_SAMPLE_AUDIT %s',json.dumps(dict(
            rank=torch.distributed.get_rank(),layer=layer.layer_idx,floor=len(layer.lossless_hybrid_active_ranks),
            checked=checked,failed=len(failed),details=failed[:6]),sort_keys=True))
        if failed:raise RuntimeError(f'Bound prefetch slot differs from current checkpoint samples: {failed[:6]}')
        return
    cpu_slots=dict(layer.lossless_cpu_shadow_local_slots)
    cpu_slots.update(getattr(layer,'lossless_mode5_cpu_shadow_row_by_expert',{}))
    primary_slots=getattr(layer,'lossless_mode3_primary_prefix_local_slots',{})
    for expert,slot in enumerate(mapping):
        if slot<0:continue
        if expert not in cpu_slots and expert not in primary_slots:continue
        for name in ('w13','w2'):
            actual=getattr(layer,f'runtime_{name}_weight')[slot].detach().reshape(-1)
            if expert in cpu_slots:
                source=getattr(layer,f'lossless_cpu_{name}_weight')[cpu_slots[expert]].detach().reshape(-1)
            else:
                source=getattr(layer,f'{name}_weight')[primary_slots[expert]].detach().cpu().reshape(-1)
            indices=torch.linspace(0,actual.numel()-1,32,device=actual.device).long()
            observed=actual.index_select(0,indices).cpu()
            expected=source.index_select(0,indices.cpu())
            checked+=1
            if not torch.equal(observed,expected):
                failed.append(dict(expert=expert,slot=slot,projection=name,
                    actual=observed[:8].float().tolist(),expected=expected[:8].float().tolist()))
    namespace['logger'].warning('BOUND_SLOT_SAMPLE_AUDIT %s',json.dumps(dict(
        rank=torch.distributed.get_rank(),layer=layer.layer_idx,
        floor=len(layer.lossless_hybrid_active_ranks),checked=checked,
        failed=len(failed),details=failed[:3]),sort_keys=True))
    if failed:raise RuntimeError(f'Bound prefetch slot differs from layer CPU shadow: {failed[:3]}')
