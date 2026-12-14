"""Opt-in full-model expert availability study, using native v0.14 sleep.

The retrieval algorithms are isolated from production. Remote services retain
independent default-allocator expert snapshots until acknowledged shutdown;
native sleep2 still releases the model and KV pools normally.
"""
import json
import hashlib
import gc
import os
import threading
import time

import torch
import torch_npu
from vllm.config import set_current_vllm_config
from vllm.distributed.parallel_state import get_world_group
from vllm.logger import logger
from vllm_ascend import envs as envs_ascend
from vllm_ascend.worker.availability_algorithms import AvailabilityAlgorithms
from vllm_ascend.worker.availability_algorithms import _mode5_single_control_message_remote
from vllm_ascend.worker.worker_v1 import NPUWorker as NativeWorker


class NPUWorker(AvailabilityAlgorithms,NativeWorker):
    def __init__(self,*args,**kwargs):
        if os.getenv('ADAFLOOR_EXPERT_AVAILABILITY_STUDY')!='1':
            raise RuntimeError('Experimental expert worker requires explicit opt-in')
        super().__init__(*args,**kwargs)
        if (not self.model_config.enforce_eager and
                os.getenv('ADAFLOOR_EXPERT_AVAILABILITY_FULL_GRAPH') != '1'):
            raise RuntimeError('All availability arms require the common eager path')
        if os.getenv('ADAFLOOR_EXPERT_AVAILABILITY_FULL_GRAPH') == '1':
            from vllm.config import CompilationMode, CUDAGraphMode
            config = self.vllm_config.compilation_config
            if self.model_config.enforce_eager or config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY:
                raise RuntimeError('Availability graph study requires native FULL_DECODE_ONLY')
            # Native model_runner wraps the model in ACLGraphWrapper for
            # FULL even with compilation mode NONE. This disables Dynamo,
            # not ACLGraph. Host request orchestration is explicitly retained.
            config.mode = CompilationMode.NONE
        self._mode4_remote_recv_buffer_cache={}
        self._mode4_remote_send_buffer_cache={}
        self._mode4_remote_prepacked_payload_cache={}
        self._mode4_owned_cache_ranks=[]
        self._mode4_cache_owner_ranks=[]
        self._availability_snapshot_ready=threading.Event()
        self._availability_shrink_context=None

    def load_model(self):
        self._availability_event('model_load_begin')
        if os.getenv('ADAFLOOR_EXPERT_AVAILABILITY_FULL_GRAPH') == '1':
            from vllm_ascend.ops import availability_experiment
            from vllm_ascend.ops.availability_graph import install
            install(vars(availability_experiment))
            from vllm_ascend.worker.availability_graph_service import install as install_service
            install_service()
        super().load_model()
        stream=torch.npu.Stream(device=self.model_runner.device)
        self.model_runner.moe_prefetch_stream=stream
        self.model_runner.model._availability_moe_prefetch_stream=stream
        import ray
        devices=ray.get_runtime_context().get_accelerator_ids().get('NPU',[])
        if list(map(int,devices))!=[self.rank]:
            raise RuntimeError(f'Frozen physical placement requires rank {self.rank} on NPU {self.rank}, got {devices}')
        self._availability_event('device_identity',physical_npu=int(devices[0]))
        self._availability_event('model_load_end')

    def _recapture_elastic_aclgraphs(self, active_ranks, stage):
        if os.getenv('ADAFLOOR_EXPERT_AVAILABILITY_FULL_GRAPH') == '1':
            from vllm_ascend.ops.availability_graph import prepare
            prepare(self)
        return super()._recapture_elastic_aclgraphs(active_ranks, stage)

    def _warmup_post_shrink_moe_dispatch(self, active_ranks):
        # Native v0.14 warms the new dispatcher before its graph recapture
        # hook. Its first forward already needs the new ownership schedule.
        if (os.getenv('ADAFLOOR_EXPERT_AVAILABILITY_FULL_GRAPH') == '1'
                and self.rank in active_ranks):
            from vllm_ascend.ops.availability_graph import prepare
            prepare(self)
        return super()._warmup_post_shrink_moe_dispatch(active_ranks)

    def _invalidate_elastic_aclgraphs(self, stage):
        result = super()._invalidate_elastic_aclgraphs(stage)
        if os.getenv('ADAFLOOR_EXPERT_AVAILABILITY_FULL_GRAPH') == '1':
            from vllm_ascend.ops.availability_graph import retire
            retire(self)
        return result

    def wake_up(self,tags=None):
        self._availability_event('wake_begin',tags=tags)
        super().wake_up(tags=tags)
        if tags is None or 'weights' in tags:
            self._restore_availability_semantic_tensors()
            self._availability_source_digests=None
            self._availability_all_layer_samples=None
            for module in self.model_runner.model.modules():
                if hasattr(module,'elastic_execution_mode'):
                    module._availability_native_sleep_unmapped=False
        self._availability_event('wake_end',tags=tags)

    def _save_availability_semantic_tensors(self):
        # The migrated mechanisms retain placement tables as ordinary Tensor
        # attributes, not registered buffers. Native sleep2 discards their
        # CaMem contents too, but named_buffers() cannot save them. Preserve
        # only small semantic tables, never expert weights or execution slots.
        fields=('expert_map','loaded_expert_map','elastic_original_expert_map',
                'log2phy','primary_log2phy','elastic_runtime_log2phy',
                'active_expert_mask')
        snapshots=[]
        for module in self.model_runner.model.modules():
            if not hasattr(module,'elastic_execution_mode'):
                continue
            for field in fields:
                tensor=getattr(module,field,None)
                if torch.is_tensor(tensor):
                    snapshots.append((module,field,tensor,tensor.detach().cpu().clone()))
        self._availability_sleep_semantic_tensors=snapshots
        return len(snapshots)

    def _restore_availability_semantic_tensors(self):
        snapshots=getattr(self,'_availability_sleep_semantic_tensors',[])
        for module,field,tensor,saved in snapshots:
            if getattr(module,field,None) is not tensor:
                raise RuntimeError(f'Availability semantic tensor replaced during sleep: {field}')
            # Keep both the tensor object and storage address stable, so
            # host slot-map mirrors and existing views retain their identity.
            tensor.copy_(saved)
        self._availability_sleep_semantic_tensors=[]
        if snapshots:
            self._availability_event('semantic_tables_restored',count=len(snapshots))

    def _discard_superseded_native_topology_snapshots(self):
        fields={'_expert_map','expert_map','loaded_expert_map',
                'elastic_original_expert_map','log2phy','primary_log2phy',
                'elastic_runtime_log2phy','active_expert_mask'}
        saved=getattr(self,'_sleep_saved_buffers',{})
        stale=[name for name in saved if name.rsplit('.',1)[-1] in fields]
        for name in stale:saved.pop(name)
        return stale

    def mark_availability_local_release(self):
        serving=bool(getattr(self,'_mode4_remote_cache_thread',None)
            and self._mode4_remote_cache_thread.is_alive())
        self._availability_event('local_release_confirmed',compute_released=not serving)
        return True

    def _retire_local_execution_buffers(self):
        # No more local forward will run until the next wake. Retire only
        # transient execution storage, never expert maps or remote snapshots.
        torch.npu.synchronize()
        model=self.model_runner.model
        owners=[model,getattr(model,'model',None)]
        for module in model.modules():
            manager=getattr(module,'_mode3_double_buffer_manager',None)
            if manager is not None:owners.append(manager)
            if hasattr(module,'elastic_execution_mode'):
                for name in ('runtime_w13_weight','runtime_w2_weight',
                             'runtime_w13_buffer','runtime_w2_buffer'):
                    setattr(module,name,None)
                module.runtime_weight_capacity=0
                module.lossless_runtime_activated=False
        seen=set()
        for owner in owners:
            if owner is None or id(owner) in seen:continue
            seen.add(id(owner))
            slots=[]
            for name in ('slots','_mode3_cpu_npu_double_buffer_slots','_mode4_remote_npu_double_buffer_slots'):
                slots.extend(getattr(owner,name,None) or [])
            for slot in slots:
                for name in ('w13','w2','cpu_stage_w13','cpu_stage_w2'):
                    setattr(slot,name,None)
                slot.reset_runtime_state()
            for name in ('_dispatch_remap_cache','_slot_expert_map_cache'):
                cache=getattr(owner,name,None)
                if isinstance(cache,dict):cache.clear()
            aliases=getattr(owner,'_availability_cpu_copy_aliases',None)
            if isinstance(aliases,dict):aliases.clear()

    def _availability_event(self,event,**fields):
        logger.warning('EXPERT_AVAILABILITY_EVENT %s',json.dumps(dict(
            event=event,time=time.time(),rank=self.rank,
            mode=envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE,
            **fields),sort_keys=True))

    def rebuild_elastic_ep_group(self,active_global_ranks):
        active=sorted(set(active_global_ranks))
        world=get_world_group()
        _,source_cpu,_=self._get_shrink_source_group_state(world)
        self._availability_shrink_context=(active,world,source_cpu)
        if (os.getenv('VLLM_ROLLOUT_WEIGHT_VALUE_AUDIT')=='1'
                and envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE in (1,2,3,4,5)):
            self._cache_availability_source_digests(source_cpu)
            if envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE==2:
                layer=self.model_runner.model.model.layers[0].mlp.experts
                layer._availability_live_materialize_probe=lambda:self._audit_cpu_layer0_after_shrink(active,live=True)
                layer._availability_live_materialize_probe_done=False
            if envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE in (3,4,5):
                layer=self.model_runner.model.model.layers[0].mlp.experts
                layer._availability_bound_weight_probe=lambda:self._audit_cpu_layer0_after_shrink(active,live=True,bound=True)
                layer._availability_bound_weight_probe_done=False
        if self._has_mode4_remote_npu_lightweight_module():
            self._drain_mode4_double_buffer_prefetch('before_study_shrink')
        self._availability_event('shrink_begin',active_ranks=active)
        result=super().rebuild_elastic_ep_group(active)
        if (os.getenv('VLLM_ROLLOUT_WEIGHT_VALUE_AUDIT')=='1'
                and envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE==1
                and self.rank in active):
            self._audit_resident_layer0_after_shrink(active)
        if (os.getenv('VLLM_ROLLOUT_WEIGHT_VALUE_AUDIT')=='1'
                and envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE==2
                and self.rank in active):
            self._audit_cpu_layer0_after_shrink(active)
            layer=self.model_runner.model.model.layers[0].mlp.experts
            layer._availability_live_materialize_probe=lambda:self._audit_cpu_layer0_after_shrink(active,live=True)
            layer._availability_live_materialize_probe_done=False
        self._availability_event('shrink_end',active_ranks=active,
            remote_service_alive=bool(getattr(self,'_mode4_remote_cache_thread',None)
                and self._mode4_remote_cache_thread.is_alive()))
        return result

    @staticmethod
    def _availability_digest(tensor):
        data=tensor.detach().cpu().contiguous()
        return hashlib.sha256(data.view(torch.uint8).numpy().tobytes()).hexdigest()

    def _cache_availability_source_digests(self,source_cpu):
        if getattr(self,'_availability_source_digests',None) is not None:
            return
        layer=self.model_runner.model.model.layers[0].mlp.experts
        local=getattr(layer,'_availability_checkpoint_digests',None)
        if not local:
            raise RuntimeError('Missing checkpoint audit for shrink localization')
        size=torch.distributed.get_world_size(group=source_cpu)
        gathered=[None]*size
        local_samples={(int(m.layer_idx),*key):value
                       for m in self.model_runner.model.modules()
                       if hasattr(m,'elastic_execution_mode')
                       for key,value in getattr(m,'_availability_checkpoint_samples',{}).items()}
        torch.distributed.all_gather_object(gathered,(local,local_samples),group=source_cpu)
        merged={};samples={}
        for row,sample_row in gathered:
            for key,value in row.items():
                if key in merged and merged[key]!=value:
                    raise RuntimeError(f'Current-source expert disagreement: {key}')
                merged[key]=value
            for key,value in sample_row.items():
                if key in samples and samples[key]!=value:
                    raise RuntimeError(f'Current-source sample disagreement: {key}')
                samples[key]=value
        if len(merged)!=128*3:
            raise RuntimeError(f'Incomplete layer-zero source coverage: {len(merged)}')
        self._availability_source_digests=merged
        if len(samples)!=48*128*3:
            raise RuntimeError(f'Incomplete all-layer checkpoint samples: {len(samples)}')
        self._availability_all_layer_samples=samples
        for module in self.model_runner.model.modules():
            if hasattr(module,'elastic_execution_mode'):
                module._availability_global_sample_digests={
                    (expert,projection):value for (layer_id,expert,projection),value in samples.items()
                    if layer_id==module.layer_idx}

    def _audit_resident_layer0_after_shrink(self,active):
        layer=self.model_runner.model.model.layers[0].mlp.experts
        expected=self._availability_source_digests
        failed=[];checked=0
        mapping=layer.expert_map.detach().cpu().tolist()
        for expert,slot in enumerate(mapping):
            if slot<0:
                continue
            for projection in ('gate_proj','up_proj','down_proj'):
                wanted,shape=expected[(expert,projection)]
                for kind in ('canonical','runtime'):
                    parameter=getattr(layer,('runtime_' if kind=='runtime' else '')+
                        ('w2_weight' if projection=='down_proj' else 'w13_weight'))
                    actual=parameter[slot].detach().cpu()
                    if projection=='down_proj':
                        if tuple(actual.shape)!=shape:actual=actual.t()
                    else:
                        width,hidden=shape
                        if tuple(actual.shape)==(hidden,2*width):actual=actual.t()
                        offset=width if projection=='up_proj' else 0
                        actual=actual[offset:offset+width]
                    digest=self._availability_digest(actual);checked+=1
                    if digest!=wanted:
                        failed.append(dict(expert=expert,slot=slot,projection=projection,
                            kind=kind,actual_shape=list(actual.shape),expected_shape=list(shape),
                            actual_matches=[str(key) for key,(value,_) in expected.items() if value==digest]))
        self._availability_event('resident_shrink_weight_audit',active_ranks=active,
            checked=checked,failed=len(failed),details=failed[:6])
        if failed:
            raise RuntimeError(f'Resident shrink changed checkpoint expert values: {failed[:6]}')

    def _audit_cpu_layer0_after_shrink(self,active,live=False,bound=False):
        layer=self.model_runner.model.model.layers[0].mlp.experts
        expected=self._availability_source_digests
        failed=[];checked=0
        runtime_map=({expert:slot for expert,slot in enumerate(layer.expert_map.detach().cpu().tolist()) if slot>=0}
                     if bound else {expert:slot for slot,expert in enumerate(layer.lossless_hybrid_resident_expert_ids)})
        sources=[('runtime',runtime_map,layer.runtime_w13_weight,layer.runtime_w2_weight)]
        if layer.lossless_cpu_w13_weight is not None and layer.lossless_cpu_w2_weight is not None:
            sources.insert(0,('cpu_shadow',layer.lossless_cpu_shadow_local_slots,
                              layer.lossless_cpu_w13_weight,layer.lossless_cpu_w2_weight))
        for kind,mapping,w13,w2 in sources:
            for expert,slot in mapping.items():
                for projection in ('gate_proj','up_proj','down_proj'):
                    wanted,shape=expected[(int(expert),projection)]
                    actual=(w2 if projection=='down_proj' else w13)[slot].detach().cpu()
                    if projection=='down_proj':
                        if tuple(actual.shape)!=shape:actual=actual.t()
                    else:
                        width,hidden=shape
                        if tuple(actual.shape)==(hidden,2*width):actual=actual.t()
                        offset=width if projection=='up_proj' else 0
                        actual=actual[offset:offset+width]
                    digest=self._availability_digest(actual);checked+=1
                    if digest!=wanted:
                        failed.append(dict(expert=int(expert),slot=int(slot),projection=projection,
                            kind=kind,actual_matches=[str(key) for key,(value,_) in expected.items() if value==digest]))
        self._availability_event('cpu_shrink_weight_audit',active_ranks=active,
            checked=checked,failed=len(failed),details=failed[:6],live=live,bound=bound)
        if failed:
            raise RuntimeError(f'CPU mechanism changed checkpoint expert values: {failed[:6]}')

    def _mode4_fetch_remote_experts_to_slot(self,layer,assignments,dst_w13,dst_w2,**kwargs):
        result=AvailabilityAlgorithms._mode4_fetch_remote_experts_to_slot(
            self,layer,assignments,dst_w13,dst_w2,**kwargs)
        self._availability_remote_bytes=getattr(self,'_availability_remote_bytes',0)+len(assignments)*(
            dst_w13[0].numel()*dst_w13.element_size()+dst_w2[0].numel()*dst_w2.element_size())
        return result

    def _copy_mode4_remote_fetch_payload_to_slot(self,recv_flat,assignments,dst_w13,dst_w2,async_copy):
        if not (dst_w13.device.type=='npu'
                and (torch_npu.get_npu_format(dst_w13)==29 or torch_npu.get_npu_format(dst_w2)==29)):
            return AvailabilityAlgorithms._copy_mode4_remote_fetch_payload_to_slot(
                self,recv_flat,assignments,dst_w13,dst_w2,async_copy)
        from vllm_ascend.ops.availability_storage import copy_formatted_run
        rows=len(assignments)
        w13_elems=dst_w13[0].numel();w2_elems=dst_w2[0].numel()
        sources=(recv_flat[:rows*w13_elems].view((rows,)+tuple(dst_w13.shape[1:])),
                 recv_flat[rows*w13_elems:rows*(w13_elems+w2_elems)].view((rows,)+tuple(dst_w2.shape[1:])))
        begin=0
        while begin<rows:
            end=begin+1
            while end<rows and assignments[end][0]==assignments[end-1][0]+1:end+=1
            for dst,src in zip((dst_w13,dst_w2),sources):
                copy_formatted_run(self,dst,assignments[begin][0],src,begin,end-begin,async_copy=async_copy)
            begin=end

    def _has_mode3_hybrid_lossless_module(self):
        # Lazy-runtime warmup covers all cross-layer buffer mechanisms,
        # including the two ported remote variants.
        return any(getattr(m,'elastic_execution_mode',0) in (3,4,5)
                   and m._is_hybrid_cpu_swap_enabled()
                   for m in self.model_runner.model.modules()
                   if hasattr(m,'_is_hybrid_cpu_swap_enabled'))

    def _mode4_remote_cache_service_loop(self,active,world):
        try:
            AvailabilityAlgorithms._mode4_remote_cache_service_loop(self,active,world)
        except Exception as exc:
            self._availability_remote_error=repr(exc)
            logger.exception('Availability remote service failed')
        finally:
            # Also unblock the readiness waiter on an initialization error.
            self._availability_snapshot_ready.set()

    def _send_mode4_remote_cache_stop_sentinels(self,world):
        # Detached workers retain older active-rank lists. Agree on the final
        # group and live listeners globally; never let two stale leaders send
        # duplicate sentinels to the same listener.
        local=dict(rank=self.rank,active=getattr(self,'_elastic_current_active_ranks',None),
            serving=bool(getattr(self,'_mode4_remote_cache_thread',None)
                and self._mode4_remote_cache_thread.is_alive()))
        states=[None]*world.world_size
        torch.distributed.all_gather_object(states,local,group=world.cpu_group)
        active=min((s['active'] for s in states if s['active']),key=len)
        if self.rank==min(active):
            shape=(129,3) if (envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE==5
                and _mode5_single_control_message_remote()) else (2,)
            sentinel=torch.zeros(shape,device='cpu',dtype=torch.int64)
            requests=[torch.distributed.isend(sentinel,dst=s['rank'],group=world.cpu_group,tag=0)
                      for s in states if s['serving']]
            for request in requests:request.wait()

    def _release_post_shrink_staging_state(self):
        # Called by the v0.14 rebuild after layout refresh but before warmup.
        if self._has_mode4_remote_npu_lightweight_module():
            active,world,source_cpu=self._availability_shrink_context
            if self.rank not in active:
                self._reset_mode4_double_buffer_runtime_slots('before_study_cache_start')
            self._availability_snapshot_ready.clear()
            self._start_mode4_remote_cache_service(active,world)
            thread=getattr(self,'_mode4_remote_cache_thread',None)
            if (self.rank not in active and self._mode4_cache_owner_ranks
                    and thread is not None and thread.is_alive()):
                if not self._availability_snapshot_ready.wait(timeout=120):
                    raise RuntimeError('Remote expert snapshot did not become ready before native sleep')
                if getattr(self,'_availability_remote_error',None):
                    raise RuntimeError(self._availability_remote_error)
                from vllm_ascend.device_allocator.camem import CaMemAllocator
                ranges=[(data.handle[2],data.handle[2]+data.handle[1])
                    for data in CaMemAllocator.get_instance().pointer_to_data.values()]
                storages={tensor.untyped_storage().data_ptr():tensor.untyped_storage().nbytes()
                    for pair in self._mode4_remote_expert_tensor_cache.values() for tensor in pair}
                if any(start<=ptr<end for ptr in storages for start,end in ranges):
                    raise RuntimeError('Remote snapshot still aliases a native-sleep allocation')
                self._availability_event('remote_service_ready',active_ranks=active,
                    retained_expert_bytes=sum(a.numel()*a.element_size()+b.numel()*b.element_size()
                        for a,b in self._mode4_remote_expert_tensor_cache.values()),
                    physical_snapshot_storage_bytes=sum(storages.values()),
                    independent_of_native_sleep_pool=True)
            torch.distributed.barrier(group=source_cpu)
            with set_current_vllm_config(self.vllm_config):
                self._mode4_warmup_remote_payload_fetch(active,world)
                self._ensure_mode4_double_buffer_manager()
                self._mode4_prime_next_block_runtime_slot(active)
            torch.distributed.barrier(group=source_cpu)
        return NativeWorker._release_post_shrink_staging_state(self)

    def restore_elastic_parallel_groups(self):
        self._availability_event('restore_begin')
        if self._has_mode4_remote_npu_lightweight_module():
            self._drain_mode4_double_buffer_prefetch('before_study_restore')
            self._reset_mode4_double_buffer_runtime_slots('before_study_restore')
            self._stop_mode4_remote_cache_service(get_world_group())
            if getattr(self,'_availability_remote_error',None):
                raise RuntimeError(self._availability_remote_error)
            thread=getattr(self,'_mode4_remote_cache_thread',None)
            if thread is not None and thread.is_alive():
                raise RuntimeError('Remote service failed to acknowledge shutdown')
            torch.distributed.barrier(group=get_world_group().cpu_group)
            self._mode4_remote_expert_tensor_cache={}
            self._availability_snapshot_layers={}
            self._mode4_remote_prepacked_payload_cache={}
            self._mode4_remote_recv_buffer_cache={}
            self._mode4_remote_send_buffer_cache={}
            self._availability_cpu_copy_aliases={}
            gc.collect()
            torch.npu.synchronize()
            torch.npu.empty_cache()
            self._availability_event('remote_service_release_ack')
        result=super().restore_elastic_parallel_groups()
        if result:
            # Restore runs after rollout sleep and rebuilds every full-world
            # placement table from host topology. Those new tables supersede
            # the sleeping floor-specific snapshots. Replaying an old floor
            # snapshot on the next wake would undo the successful restore.
            retired=len(getattr(self,'_availability_sleep_semantic_tensors',[]))
            self._availability_sleep_semantic_tensors=[]
            # NativeWorker also snapshots registered buffers. Its saved
            # _expert_map belongs to the sleeping reduced group, not the new
            # full-world layout. Leave non-topology buffers intact, but do
            # not copy that obsolete map onto the freshly rebuilt table.
            stale=self._discard_superseded_native_topology_snapshots()
            self._availability_event('semantic_snapshots_superseded_by_full_restore',count=retired)
            self._availability_event('native_topology_snapshots_superseded',buffers=stale)
        self._availability_event('restore_end')
        return result

    def sleep(self,level=1):
        if level!=2:
            raise RuntimeError('Availability study requires native sleep2')
        model=getattr(self.model_runner,'model',None)
        if model is not None:
            modules=[m for m in model.modules() if hasattr(m,'elastic_execution_mode')]
            paths={f'{m.layer_idx}:{floor}:{path}':count for m in modules
                for (floor,path),count in getattr(m,'_availability_executed_paths',{}).items()}
            self._availability_event('mechanism_counters',executed_paths=paths,
                cpu_h2d_weight_bytes=sum(getattr(m,'_availability_cpu_h2d_bytes',0) for m in modules),
                remote_received_weight_bytes=getattr(self,'_availability_remote_bytes',0),
                expert_parameter_bytes=sum(m.w13_weight.numel()*m.w13_weight.element_size()+
                    m.w2_weight.numel()*m.w2_weight.element_size() for m in modules),
                attention_and_other_parameters_excluded=True)
        self._availability_event('native_sleep_begin')
        self._retire_local_execution_buffers()
        count=self._save_availability_semantic_tensors()
        self._availability_event('semantic_tables_saved',count=count)
        super().sleep(level=level)
        if model is not None:
            for module in model.modules():
                if hasattr(module,'elastic_execution_mode'):
                    module._availability_native_sleep_unmapped=True
        thread=getattr(self,'_mode4_remote_cache_thread',None)
        serving=bool(thread is not None and thread.is_alive())
        self._availability_event('native_sleep_end',compute_released=not serving,
            remote_service_retained=serving)
