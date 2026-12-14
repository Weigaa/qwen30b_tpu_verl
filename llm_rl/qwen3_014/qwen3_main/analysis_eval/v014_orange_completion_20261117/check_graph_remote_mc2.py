"""Eight-device remote-prefetch + MC2 composite regression, no RL/model load.

Ranks 0..5 provide eight experts each. Ranks 6/7 consume three remote peers
and their eight local experts. Reuse the REAL Schedule.bind/receive/fetch
code and NZ aliases, then execute MC2/GMM/SwiGLU/combine. No paper timings.
"""
import argparse
import datetime
import json
import os
from types import SimpleNamespace as NS

import torch
import torch_npu
import torch.distributed as dist

import vllm_ascend.ops.availability_graph as retrieval
from vllm_ascend.ops.availability_graph_storage import raw_nz
from vllm_ascend.ops.availability_graph_streams import remember_p2p_stream, join_p2p_streams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layers', type=int, default=6)
    parser.add_argument('--hidden', type=int, default=1024)
    parser.add_argument('--intermediate', type=int, default=128)
    args = parser.parse_args()
    rank = int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(rank)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group('hccl', timeout=datetime.timedelta(seconds=90))
    cpu = dist.new_group(backend='gloo', timeout=datetime.timedelta(seconds=90))
    mc2 = dist.new_group(ranks=[6, 7], backend='hccl')
    world = NS(cpu_group=cpu, device_group=dist.group.WORLD)
    retrieval.get_world_group = lambda:world
    device = torch.device(f'npu:{rank}')
    torch.manual_seed(41+rank)
    h, intermediate = args.hidden, args.intermediate
    owned = [list(range(48, 56))+list(range(0, 8))+list(range(16, 24))+list(range(32, 40)),
             list(range(56, 64))+list(range(8, 16))+list(range(24, 32))+list(range(40, 48))]
    layers = []
    for index in range(args.layers):
        primary = torch.full((64,), -1, dtype=torch.int32)
        primary[rank*8:rank*8+8] = torch.arange(8, dtype=torch.int32)
        layer = NS(layer_idx=index, elastic_execution_mode=4,
            elastic_original_num_experts=64, elastic_original_expert_map=primary.to(device),
            lossless_hybrid_rank_owned_expert_ids=owned,
            lossless_hybrid_active_rank_index=max(0, rank-6),
            lossless_mode4_remote_source_by_expert={expert:(expert//8, expert%8)
                for expert in (owned[rank-6] if rank >= 6 else []) if expert//8 != rank},
            w13_weight=torch_npu.npu_format_cast((torch.randn(8, 2*intermediate, h)*.01).bfloat16().to(device), 29),
            w2_weight=torch_npu.npu_format_cast((torch.randn(8, h, intermediate)*.01).bfloat16().to(device), 29))
        layers.append(layer)
    owner = NS()
    a, b = layers[0].w13_weight[0].numel(), layers[0].w2_weight[0].numel()
    payload = torch.empty(8*(a+b), device=device, dtype=torch.bfloat16)
    for layer in layers:
        for name in ('w13', 'w2'):
            for row in range(8):raw_nz(owner, getattr(layer, name+'_weight'), row)
    if rank >= 6:
        def eager_fetch(layer, assignments, w13, w2, **kwargs):
            grouped = {}
            for row, source, slot, expert, index in assignments:
                grouped.setdefault(source, []).append(row)
            for source, rows in sorted(grouped.items()):
                dist.irecv(payload, src=source).wait()
                for i, row in enumerate(rows):
                    raw_nz(owner, w13, row).copy_(payload[i*a:(i+1)*a])
                    raw_nz(owner, w2, row).copy_(payload[8*a+i*b:8*a+(i+1)*b])
        worker = NS(rank=rank, model_runner=NS(device=device, model=NS(modules=lambda:iter(layers))),
                    _mode4_fetch_remote_experts_to_slot=eager_fetch)
        schedule = retrieval.Schedule(worker)
        comm = mc2._get_backend(torch.device('npu')).get_hccl_comm_name(rank-6)
        x = (torch.randn(32, h, device=device)*.1).bfloat16()
        ids = torch.rand(32, 64, device=device).argsort(dim=1)[:, :8].to(torch.int32)
        physical = schedule.plans[0][0]['mapping'][ids]
        scales = torch.full(ids.shape, 1/8, device=device)
        mask = torch.ones(32, dtype=torch.bool, device=device)
    capture = torch.npu.Stream(device=device)

    def operation():
        outputs = []
        for layer in layers:
            if rank < 6:
                first = payload[:8*a].view(8, a); second = payload[8*a:].view(8, b)
                for row in range(8):
                    first[row].copy_(raw_nz(owner, layer.w13_weight, row))
                    second[row].copy_(raw_nz(owner, layer.w2_weight, row))
                dist.isend(payload, dst=6+rank%2).wait()
                if torch.npu.is_current_stream_capturing():remember_p2p_stream(owner, dist.group.WORLD, 6+rank%2)
            else:
                slot = schedule.bind(layer)
                dispatch = torch_npu.npu_moe_distribute_dispatch_v2(
                    x=x, expert_ids=physical, group_ep=comm, ep_world_size=2, ep_rank_id=rank-6,
                    moe_expert_num=64, expert_token_nums_type=1, group_tp=comm,
                    tp_world_size=1, tp_rank_id=0, x_active_mask=mask)
                hidden = torch_npu.npu_grouped_matmul(x=[dispatch[0]], weight=[slot['w13'].transpose(1, 2)],
                    split_item=2, group_list_type=1, group_type=0, group_list=dispatch[3])[0]
                hidden = torch_npu.npu_swiglu(hidden)
                hidden = torch_npu.npu_grouped_matmul(x=[hidden], weight=[slot['w2'].transpose(1, 2)],
                    split_item=2, group_list_type=1, group_type=0, group_list=dispatch[3])[0]
                outputs.append(torch_npu.npu_moe_distribute_combine_v2(
                    expand_x=hidden, expert_ids=physical, expert_scales=scales, group_ep=comm,
                    ep_world_size=2, ep_rank_id=rank-6, moe_expert_num=64,
                    ep_send_counts=dispatch[4], assist_info_for_combine=dispatch[2],
                    tp_send_counts=dispatch[5], group_tp=comm, tp_world_size=1, tp_rank_id=0,
                    x_active_mask=mask))
        if torch.npu.is_current_stream_capturing():
            join_p2p_streams(owner if rank < 6 else schedule, None if rank < 6 else schedule.stream)
        return outputs

    reference = operation()
    torch.npu.synchronize()
    reference = [value.clone() for value in reference]
    dist.barrier(group=cpu)
    print(json.dumps(dict(rank=rank, phase='warmup_done')), flush=True)
    graph = torch.npu.NPUGraph()
    retrieval._local.capture = dict(producer_session=True, requests=[]) if rank >= 6 else None
    with torch.npu.graph(graph, stream=capture):output = operation()
    retrieval._local.capture = None
    print(json.dumps(dict(rank=rank, phase='capture_done')), flush=True)
    dist.barrier(group=cpu)
    for iteration in range(2):
        graph.replay();torch.npu.synchronize()
        if rank >= 6:
            exact = all(torch.equal(a, b) for a, b in zip(output, reference))
            print(json.dumps(dict(rank=rank, iteration=iteration, exact=exact)), flush=True)
            if not exact:raise RuntimeError('Composite remote MC2 graph differs from eager')
    dist.barrier(group=cpu);graph.reset();dist.destroy_process_group()


if __name__ == '__main__':main()
