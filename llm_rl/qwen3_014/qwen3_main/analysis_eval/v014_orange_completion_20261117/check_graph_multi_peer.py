"""Small multi-peer / double-buffer FULL-capture regression, not a timing.

Four processes. Rank 3 consumes one peer in phase 1 and three peers in
phase 2. Each source and consumer captures one graph, including P2P and
the consumer's cross-layer prefetch. Check every layer after each replay.
"""
import argparse
import datetime
import gc
import json
import os
from types import SimpleNamespace

import torch
import torch_npu
import torch.distributed as dist

from vllm_ascend.ops.availability_graph_streams import remember_p2p_stream, join_p2p_streams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--single-stream', action='store_true')
    parser.add_argument('--epoch-transport', action='store_true')
    args = parser.parse_args()
    rank = int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(rank)
    dist.init_process_group('hccl', timeout=datetime.timedelta(seconds=90))
    cpu = dist.new_group(backend='gloo', timeout=datetime.timedelta(seconds=90))
    device = torch.device(f'npu:{rank}')
    layers = 6
    bank = torch.stack([torch.full((256, 256), rank*10+layer, device=device)
                        for layer in range(layers)])
    capture = torch.npu.Stream(device=device)
    side = torch.npu.Stream(device=device)
    ready = [torch.npu.Event(), torch.npu.Event()]
    for sources in ((0,), (0, 1, 2)):
        transport = dist.group.WORLD
        if args.epoch_transport and (rank in sources or rank == 3):
            from vllm_ascend.worker.availability_graph_service import new_transport
            transport = new_transport(sorted(set(sources) | {3}), f'probe_{len(sources)}')
        owner = SimpleNamespace()
        payload = torch.empty_like(bank[0])
        slots = [torch.empty((len(sources),)+bank.shape[1:], device=device) for _ in range(2)]
        output = torch.empty((layers, len(sources)), device=device)
        def receive(layer, slot):
            for i, source in enumerate(sources):
                dist.irecv(payload, src=source, group=transport).wait()
                if torch.npu.is_current_stream_capturing():remember_p2p_stream(owner, transport, source)
                slot[i].copy_(payload)
        def operation():
            if rank in sources:
                for layer in range(layers):
                    payload.copy_(bank[layer])
                    dist.isend(payload, dst=3, group=transport).wait()
                    if torch.npu.is_current_stream_capturing():remember_p2p_stream(owner, transport, 3)
            elif rank == 3:
                for layer in range(layers):
                    slot = slots[layer % 2]
                    current = torch.npu.current_stream()
                    if args.single_stream or layer == 0:
                        receive(layer, slot)
                    else:current.wait_event(ready[layer % 2])
                    if not args.single_stream and layer+1 < layers:
                        side.wait_stream(current)
                        with torch.npu.stream(side):
                            receive(layer+1, slots[(layer+1) % 2])
                            ready[(layer+1) % 2].record()
                    output[layer].copy_(slot.mean(dim=(1, 2)))
            if torch.npu.is_current_stream_capturing():join_p2p_streams(owner, side if rank == 3 and not args.single_stream else None)
        operation()
        torch.npu.synchronize()
        dist.barrier(group=cpu)
        print(json.dumps(dict(rank=rank, sources=sources, phase='warmup_done')), flush=True)
        graph = None
        if rank in sources or rank == 3:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=capture):operation()
        print(json.dumps(dict(rank=rank, sources=sources, phase='capture_done')), flush=True)
        dist.barrier(group=cpu)
        for iteration in range(2):
            if graph is not None:graph.replay()
            torch.npu.synchronize()
            if rank == 3:
                expected = torch.tensor([[source*10+layer for source in sources]
                                         for layer in range(layers)], device=device)
                if not torch.equal(output, expected):raise RuntimeError('Multi-peer payload values differ')
        dist.barrier(group=cpu)
        if graph is not None:graph.reset()
        if args.epoch_transport and (rank in sources or rank == 3):
            dist.destroy_process_group(transport)
        graph = None
        del slots, payload, output, owner
        gc.collect();torch.npu.synchronize();torch.npu.empty_cache()
        dist.barrier(group=cpu)
        print(json.dumps(dict(rank=rank, sources=sources, phase='passed')), flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':main()
