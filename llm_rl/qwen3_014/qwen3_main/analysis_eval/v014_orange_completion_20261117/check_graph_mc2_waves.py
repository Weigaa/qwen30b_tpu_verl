"""Actual MC2/NZ/CPU-copy multi-wave replay probe, not a paper timing.

Run with torch.distributed.run. The model-facing layout matches the expert
availability candidate. Eager and captured executions use the same static
wave algorithm and exactly the same inputs/weights.
"""
import argparse
import datetime
import json
import os
from types import SimpleNamespace

import torch
import torch_npu
import torch.distributed as dist

from vllm_ascend.ops.availability_graph_storage import pack_nz_cpu, raw_nz
from vllm_ascend.ops.availability_graph import unique_wave_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--waves', type=int, default=2)
    parser.add_argument('--tokens', type=int, default=32)
    parser.add_argument('--hidden', type=int, default=2048)
    parser.add_argument('--intermediate', type=int, default=768)
    parser.add_argument('--group-list-type', type=int, default=1)
    parser.add_argument('--copies', choices=('host', 'device'), default='host')
    parser.add_argument('--trace-warmup', action='store_true')
    args = parser.parse_args()
    rank = int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(rank)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group('hccl', timeout=datetime.timedelta(seconds=120))
    control = dist.new_group(backend='gloo', timeout=datetime.timedelta(seconds=120))
    floor = dist.get_world_size()
    comm = dist.group.WORLD._get_backend(torch.device('npu')).get_hccl_comm_name(rank)
    device = torch.device(f'npu:{rank}')
    torch.manual_seed(45 + rank)
    x = (torch.randn(args.tokens, args.hidden, device=device)*0.1).bfloat16()
    def routes():
        return torch.rand(args.tokens, floor*8*args.waves, device=device).argsort(dim=1)[:, :8].to(torch.int32)
    ids = routes()
    scales = torch.full((args.tokens, 8), 1/8, dtype=torch.float32, device=device)
    mask = torch.ones(args.tokens, dtype=torch.bool, device=device)
    owner = SimpleNamespace()
    w13 = torch_npu.npu_format_cast(torch.empty((8, 2*args.intermediate, args.hidden),
                                               dtype=torch.bfloat16, device=device), 29)
    w2 = torch_npu.npu_format_cast(torch.empty((8, args.hidden, args.intermediate),
                                              dtype=torch.bfloat16, device=device), 29)
    aliases = [[raw_nz(owner, base, row) for row in range(8)] for base in (w13, w2)]
    hosts = []
    for _ in range(args.waves):
        pair = []
        for base in (w13, w2):
            values = (torch.randn(tuple(base.shape), dtype=torch.float32)*0.01).bfloat16()
            rows = [pack_nz_cpu(value).pin_memory() for value in values]
            pair.append(rows if args.copies == 'host' else [value.to(device) for value in rows])
        hosts.append(pair)
    maps = []
    for wave in range(args.waves):
        mapping = torch.full((floor*8*args.waves,), -1, dtype=torch.int32)
        for peer in range(floor):
            begin = peer*8*args.waves + wave*8
            mapping[begin:begin+8] = torch.arange(peer*8, peer*8+8, dtype=torch.int32)
        maps.append(mapping.to(device))
    stream = torch.npu.Stream(device=device)

    def trace(phase):
        if args.trace_warmup and not torch.npu.is_current_stream_capturing():
            torch.npu.synchronize()
            print(json.dumps(dict(rank=rank, phase=phase)), flush=True)

    def operation():
        result = None
        for wave, pair in enumerate(hosts):
            for projection in range(2):
                for row in range(8):
                    aliases[projection][row].copy_(pair[projection][row], non_blocking=True)
            trace('weights_ready')
            mapped = maps[wave][ids]
            active = mapped >= 0
            safe = unique_wave_ids(mapped, floor*8, rank)
            weights = scales * active.float()
            dispatch = torch_npu.npu_moe_distribute_dispatch_v2(
                x=x, expert_ids=safe, expert_shard_type=0, shared_expert_rank_num=0,
                moe_expert_num=floor*8, global_bs=0,
                expert_token_nums_type=args.group_list_type, scales=None, quant_mode=0,
                group_ep=comm, ep_world_size=floor, ep_rank_id=rank,
                group_tp=comm, tp_world_size=1, tp_rank_id=0, x_active_mask=mask)
            trace('dispatch_ready')
            hidden = torch_npu.npu_grouped_matmul(
                x=[dispatch[0]], weight=[w13.transpose(1, 2)], split_item=2,
                group_list_type=args.group_list_type, group_type=0, group_list=dispatch[3])[0]
            trace('mlp_ready')
            hidden = torch_npu.npu_swiglu(hidden)
            hidden = torch_npu.npu_grouped_matmul(
                x=[hidden], weight=[w2.transpose(1, 2)], split_item=2,
                group_list_type=args.group_list_type, group_type=0, group_list=dispatch[3])[0]
            value = torch_npu.npu_moe_distribute_combine_v2(
                expand_x=hidden, expert_ids=safe, expert_scales=weights,
                expert_shard_type=0, shared_expert_rank_num=0, moe_expert_num=floor*8,
                global_bs=0, ep_send_counts=dispatch[4], group_ep=comm,
                ep_world_size=floor, ep_rank_id=rank, assist_info_for_combine=dispatch[2],
                tp_send_counts=dispatch[5], group_tp=comm, tp_world_size=1, tp_rank_id=0,
                x_active_mask=mask)
            trace('combine_ready')
            result = value if result is None else result + value
        return result

    print(json.dumps(dict(rank=rank, phase='warmup_begin')), flush=True)
    for _ in range(2):operation()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    dist.barrier(group=control)
    with torch.npu.graph(graph, stream=stream):
        output = operation()
    print(json.dumps(dict(rank=rank, phase='capture_complete')), flush=True)
    for iteration in range(3):
        ids.copy_(routes())
        torch.npu.synchronize()
        reference = operation().clone()
        torch.npu.synchronize()
        dist.barrier(group=control)
        graph.replay()
        torch.npu.synchronize()
        equal = torch.equal(output, reference)
        print(json.dumps(dict(rank=rank, iteration=iteration, exact=equal,
                             max_abs=float((output-reference).abs().max().item()))), flush=True)
        if not equal:raise RuntimeError('Captured MC2 output differs from same-schedule eager')
    dist.destroy_process_group()


if __name__ == '__main__':main()
