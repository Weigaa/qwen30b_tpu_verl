"""Two-device HCCL graph replay diagnostic, not a model benchmark.

Run using torch.distributed.run --nproc_per_node=2. Both sides participate
in capture and replay, unlike the existing host-request service loop.
"""
import datetime
import argparse
import json
import os
import threading

import torch
import torch_npu
import torch.distributed as dist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eager-source', action='store_true')
    parser.add_argument('--prefeed-capture', action='store_true')
    args = parser.parse_args()
    rank = int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(rank)
    dist.init_process_group('hccl', timeout=datetime.timedelta(seconds=90))
    control = dist.new_group(backend='gloo', timeout=datetime.timedelta(seconds=45))
    tensor = torch.ones((256, 256), device=f'npu:{rank}')
    output = torch.empty_like(tensor)
    stream = torch.npu.Stream(device=rank)

    def transfer():
        if rank == 0:
            dist.send(tensor, dst=1)
        else:
            dist.recv(tensor, src=0)
        torch.add(tensor, 2, out=output)

    transfer()
    torch.npu.synchronize()
    dist.barrier(group=control)
    print(json.dumps(dict(rank=rank, phase='warmup_complete')), flush=True)
    graph = torch.npu.NPUGraph()
    prefeed = None
    if args.eager_source and args.prefeed_capture and rank == 0:
        def send_prefeed():
            torch.npu.set_device(rank)
            transfer()
        prefeed = threading.Thread(target=send_prefeed, daemon=True)
        prefeed.start()
    if not args.eager_source or rank == 1:
        with torch.npu.graph(graph, stream=stream):
            transfer()
    print(json.dumps(dict(rank=rank, phase='capture_complete')), flush=True)
    dist.barrier(group=control)
    if args.prefeed_capture:
        # Consume exactly one initial request that lets HCCL establish the
        # receive task during capture. This is warmup, not a measured replay.
        if rank == 1:
            graph.replay()
            torch.npu.synchronize()
        elif prefeed is not None:
            prefeed.join(timeout=30)
            if prefeed.is_alive():
                raise RuntimeError('Eager source cannot complete capture-prefeed transfer')
        dist.barrier(group=control)
    correct = []
    for value in (3, 7, 11):
        if rank == 0:
            tensor.fill_(value)
        torch.npu.synchronize()
        dist.barrier(group=control)
        if args.eager_source and rank == 0:
            transfer()
        else:
            graph.replay()
        torch.npu.synchronize()
        matches = bool(torch.all(output.cpu() == value + 2))
        correct.append(matches)
        if not matches:
            raise RuntimeError('P2P task was not replayed with current source values')
    print(json.dumps(dict(rank=rank, captured=not args.eager_source or rank == 1,
                         eager_source=args.eager_source, replay_correct=correct)), flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
