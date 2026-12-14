"""Opt-in, metadata-only accounting; never read sleeping tensor contents."""
import json
import os
import sys
import time
from collections import defaultdict

import torch


def _graph_pool_metadata():
    """Read already-existing Python handles without creating a graph or pool."""
    module = sys.modules.get("vllm_ascend.compilation.acl_graph")
    if module is None:
        return []
    rows = []
    for wrapper in list(getattr(module, "_ACL_GRAPH_WRAPPERS", ())):
        entries = list(wrapper.concrete_aclgraph_entries.values())
        rows.append(dict(wrapper_identity=id(wrapper),
            pool_identity=repr(wrapper.graph_pool),
            cached_entries=len(entries),
            live_graph_objects=sum(entry.aclgraph is not None for entry in entries)))
    return rows


def _active_graph_world_ranks():
    module = sys.modules.get("vllm.distributed.parallel_state")
    group = getattr(module, "_DP", None) if module is not None else None
    return list(group.ranks) if group is not None else None


def log_npu_memory_ownership(stage, model=None):
    if os.getenv("VLLM_ROLLOUT_MEMORY_OWNERSHIP_LOG", "0") != "1":
        return
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    ranks = os.getenv("VLLM_ROLLOUT_MEMORY_AUDIT_RANKS", "0,4,7")
    if ranks != "all" and rank not in tuple(int(v) for v in ranks.split(",")):
        return
    from vllm_ascend.device_allocator.camem import CaMemAllocator
    allocator = CaMemAllocator.get_instance()
    torch.npu.synchronize()
    tags = defaultdict(lambda: dict(registered_capacity=0, parked_capacity=0, segments=0, allocated=0, active=0, idle=0))
    for data in allocator.pointer_to_data.values():
        tags[data.tag]["registered_capacity"] += data.handle[1]
        if getattr(data, "parked", False):
            tags[data.tag]["parked_capacity"] += data.handle[1]
    for segment in torch.npu.memory_snapshot():
        if segment.get("device", torch.npu.current_device()) != torch.npu.current_device():
            continue
        data = allocator.pointer_to_data.get(segment["address"])
        tag = data.tag if data else "non_camem"
        item = tags[tag]
        item["segments"] += 1
        item["allocated"] += segment["allocated_size"]
        item["active"] += segment["active_size"]
        item["idle"] += segment["total_size"] - segment["active_size"]
    sample = []
    if model is not None:
        import torch_npu
        for name, param in model.named_parameters():
            if ".layers.0." in name and ("w13_weight" in name or "w2_weight" in name):
                sample.append(dict(name=name, shape=list(param.shape), stride=list(param.stride()),
                                   format=str(torch_npu.get_npu_format(param)),
                                   storage_bytes=param.untyped_storage().nbytes()))
    print("NPU_MEMORY_OWNERSHIP " + json.dumps(dict(
        stage=stage, rank=rank, hccl_buffer_mib=os.getenv("HCCL_BUFFSIZE"),
        step=int(os.getenv("VLLM_ROLLOUT_MEMORY_AUDIT_STEP", "-1")),
        planned_floor=os.getenv("VLLM_ASCEND_MODE1_PARITY_CURRENT_FLOOR"),
        planned_kv_tokens=os.getenv("VLLM_ASCEND_MODE1_PARITY_CURRENT_KV_TOKENS"),
        active_graph_world_ranks=_active_graph_world_ranks(),
        time=time.time(),pid=os.getpid(),physical_free=torch.npu.mem_get_info()[0],
        physical_total=torch.npu.mem_get_info()[1],
        allocated=torch.npu.memory_allocated(),reserved=torch.npu.memory_reserved(),
        max_allocated=torch.npu.max_memory_allocated(),max_reserved=torch.npu.max_memory_reserved(),
        tags=dict(tags), expert_weight_layouts=sample,
        graph_pools=_graph_pool_metadata(),
        graph_pool_scope="Python graph/pool handles only. Physical reclamation is assessed separately using physical_free.")), flush=True)
