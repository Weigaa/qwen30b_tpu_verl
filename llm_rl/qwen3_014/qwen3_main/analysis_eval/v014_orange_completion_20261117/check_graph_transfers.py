"""Small ACLGraph replay capability probes, not model performance evidence.

Keep pinned CPU sources alive and modify their values between replays. A
successful capture alone is insufficient: the replay must perform the copy.
Run each case in a separate process because a failed capture can poison its
stream. No model weights or production configuration are changed.
"""
import argparse
import json

import torch
import torch_npu


def probe(case, device):
    torch.npu.set_device(device)
    if case == 'cpu_nz_raw':
        return nz_probe(device)
    torch.npu.config.allow_internal_format = False
    host = torch.ones((256, 256), dtype=torch.bfloat16).pin_memory()
    target = torch.zeros_like(host, device=f"npu:{device}")
    output = torch.empty_like(target)
    side = torch.npu.Stream(device=device)
    capture = torch.npu.Stream(device=device)

    def operation():
        if case == "cpu_async":
            target.copy_(host, non_blocking=True)
        elif case == "cpu_side_stream":
            side.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(side):
                target.copy_(host, non_blocking=True)
            torch.npu.current_stream().wait_stream(side)
        elif case == "cpu_scalar":
            # Reproduce the host branch required by the existing wave planner.
            target.fill_(float(output.sum().item()))
        else:
            raise ValueError(case)
        torch.add(target, 2, out=output)

    if case != "cpu_scalar":
        for _ in range(3):
            operation()
        torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=capture):
        operation()
    results = []
    if case != "cpu_scalar":
        for value in (3, 7, 11):
            host.fill_(value)
            graph.replay()
            torch.npu.synchronize()
            correct = torch.equal(output.cpu(), host + 2)
            results.append(dict(value=value, correct=correct))
            if not correct:
                raise RuntimeError(f"Stale or missing captured transfer: {results}")
    return dict(case=case, captured=True, replays=results)


def nz_probe(device):
    import os
    from types import SimpleNamespace
    from vllm_ascend.ops.availability_graph_storage import raw_nz, pack_nz_cpu
    torch.npu.config.allow_internal_format = True
    m = int(os.getenv('GRAPH_NZ_M', '32'))
    n = int(os.getenv('GRAPH_NZ_N', '48'))
    host = (torch.arange(m*n, dtype=torch.float32).view(m, n)/128).bfloat16()
    nz = torch_npu.npu_format_cast(torch.stack((host+17, host)).to(f'npu:{device}'), 29)
    peer = torch_npu.npu_format_cast(torch.zeros_like(host).unsqueeze(0).to(nz.device), 29)
    owner = SimpleNamespace()
    raw = raw_nz(owner, nz, 1)
    other = raw_nz(owner, peer, 0)
    packed = pack_nz_cpu(host).pin_memory()
    print(json.dumps(dict(nz_storage_size=torch_npu.get_storage_size(nz),
        raw_format=torch_npu.get_npu_format(raw),
        physical_layout_matches=torch.equal(raw.cpu(), packed))), flush=True)
    if not torch.equal(raw.cpu(), packed):
        raise RuntimeError('CPU NZ packing does not match actual device storage')
    stream = torch.npu.Stream(device=device)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        raw.copy_(packed, non_blocking=True)
        other.copy_(raw, non_blocking=True)
    matches = []
    untouched = nz[0].cpu().clone()
    for offset in (3, 7, 11):
        value = host + offset
        packed.copy_(pack_nz_cpu(value))
        graph.replay()
        torch.npu.synchronize()
        matches.append(torch.equal(nz.cpu()[1], value)
                       and torch.equal(peer.cpu()[0], value)
                       and torch.equal(nz.cpu()[0], untouched))
    if not all(matches):
        raise RuntimeError(f'Raw NZ copy replay mismatches {matches}')
    return dict(case='cpu_nz_raw', captured=True, replays=matches)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("cpu_async", "cpu_side_stream", "cpu_scalar", "cpu_nz_raw"))
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    try:
        print(json.dumps(probe(args.case, args.device)), flush=True)
    except Exception as error:
        print(json.dumps(dict(case=args.case, captured=False,
                              error=f"{type(error).__name__}: {error}")), flush=True)
        raise
