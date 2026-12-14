"""Explicit closure of P2P communication streams inside FULL capture.

At F4 a consumer receives from several peers. ProcessGroupHCCL can own a
different capture stream for each P2P communicator. Waiting on slot-ready
events alone does not necessarily join every such stream to the original
capture stream, even if the values are already ready for computation.
"""
import torch


def remember_p2p_stream(owner, group, peer):
    backend = group._get_backend(torch.device('npu'))
    group_peer = torch.distributed.get_group_rank(group, peer)
    stream_id = backend._get_stream_id(True, group_peer)
    if stream_id < 0:
        # Some HCCL configurations use one shared communicator/stream.
        stream_id = backend._get_stream_id(False, -1)
    if stream_id < 0:
        raise RuntimeError(f'Cannot identify the captured HCCL stream for peer {peer}')
    streams = getattr(owner, '_availability_p2p_streams', None)
    if streams is None:streams = owner._availability_p2p_streams = {}
    if stream_id not in streams:
        current = torch.npu.current_stream()
        streams[stream_id] = torch.npu.Stream(
            stream_id=stream_id, device_index=current.device_index,
            device_type=current.device_type)


def join_p2p_streams(owner, prefetch=None):
    current = torch.npu.current_stream()
    for stream in getattr(owner, '_availability_p2p_streams', {}).values():
        current.wait_stream(stream)
    if prefetch is not None:
        current.wait_stream(prefetch)
