"""Coordinated producer graphs for the opt-in remote expert experiment.

The existing service builds independent default-allocator expert snapshots.
Keep that exact lifetime/sleep logic and add two CPU control opcodes before
its ordinary stop-sentinel check. Producer and consumer capture together.
"""
import ast
import gc
import inspect
import json
import os
import textwrap
import threading
import datetime
import uuid
from types import SimpleNamespace

import torch
import torch_npu
from vllm.distributed.parallel_state import get_dp_group, get_world_group
from vllm.logger import logger
from vllm_ascend.ops.availability_graph_storage import raw_nz
from vllm_ascend.ops.availability_graph_streams import remember_p2p_stream, join_p2p_streams


_allocator_lock = threading.RLock()
_allocator_leases = 0
_pending_trainer_allocator = False


def new_transport(members, epoch):
    """A graph epoch owns its HCCL registrations, never the persistent world."""
    # EP survivors and exited providers have different local PG counts.
    # new_group(use_local_synchronization=True) hashes that LOCAL count into
    # its rendezvous name in torch 2.9, so it is not safe across those roles.
    # Use the same native helper/registration, with a leader-issued epoch key.
    from torch.distributed import distributed_c10d as c10d
    rank = torch.distributed.get_rank()
    group, _ = c10d._new_process_group_helper(
        len(members), members.index(rank), members, c10d.Backend('hccl'),
        c10d._get_default_store(), 'availability_graph_' + epoch,
        timeout=datetime.timedelta(seconds=120),
        group_desc='expert_availability_graph_transport')
    c10d._world.pg_group_ranks[group] = {rank:i for i, rank in enumerate(members)}
    return group


def apply_phase_allocator(enable):
    """A locally completed provider is still executing a rollout service.

    Changing the global allocator to expandable training segments while its
    graph service runs gives subsequent captures a different allocator than
    their original epoch. Restore the requested trainer setting only after
    the service graph's physical resources have been released.
    """
    global _pending_trainer_allocator
    with _allocator_lock:
        if enable and _allocator_leases:
            _pending_trainer_allocator = True
            return False
        if not enable:
            _pending_trainer_allocator = False
        torch.npu.memory._set_allocator_settings(f'expandable_segments:{enable}')
        return True


def _allocator_enter(worker):
    global _allocator_leases
    with _allocator_lock:
        torch.npu.memory._set_allocator_settings('expandable_segments:False')
        _allocator_leases += 1
        logger.warning('EXPERT_SOURCE_ALLOCATOR_LEASE %s', json.dumps(dict(
            rank=worker.rank, event='begin', leases=_allocator_leases,
            expandable_segments=False, applied=True)))


def _allocator_exit(worker):
    global _allocator_leases, _pending_trainer_allocator
    with _allocator_lock:
        if _allocator_leases <= 0:
            raise RuntimeError('Unbalanced remote-service allocator lifetime')
        _allocator_leases -= 1
        restore = _allocator_leases == 0 and _pending_trainer_allocator
        if restore:
            torch.npu.memory._set_allocator_settings('expandable_segments:True')
            _pending_trainer_allocator = False
        logger.warning('EXPERT_SOURCE_ALLOCATOR_LEASE %s', json.dumps(dict(
            rank=worker.rank, event='end', leases=_allocator_leases,
            trainer_setting_restored=restore)))


def _release(worker):
    state = getattr(worker, '_availability_source_graph', None)
    if state is not None:
        torch.npu.synchronize()
        free_before = torch.npu.mem_get_info()[0]
        state['graph'].reset()
        # Reset retires graph tasks/registrations, not just queued kernels.
        # Drain that retirement before freeing their physical allocator pages.
        torch.npu.synchronize()
        device_group = state.get('device_group')
        if device_group is not None:
            torch.distributed.destroy_process_group(device_group)
        worker._availability_source_graph = None
        del state
        gc.collect()
        torch.npu.synchronize()
        torch.npu.empty_cache()
        torch.npu.synchronize()
        logger.warning('EXPERT_REMOTE_GRAPH_POOL_RETIRED %s', json.dumps(dict(
            rank=worker.rank, physical_free_before=free_before,
            physical_free_after=torch.npu.mem_get_info()[0],
            allocator_env=os.getenv('PYTORCH_NPU_ALLOC_CONF'))))


def _control(worker, owner, opcode, floor, cpu, device, cache):
    if opcode in (-3, -4):
        state = getattr(worker, '_availability_source_graph', None)
        if state is None or state['floor'] != floor:
            raise RuntimeError('Missing or stale remote producer graph')
        state['graph'].replay()
        # The next request must not repack a send buffer still in flight.
        torch.npu.synchronize()
        if opcode == -4 and not state['logged']:
            logger.warning('EXPERT_REMOTE_GRAPH_SOURCE_AUDIT %s', json.dumps(dict(
                rank=worker.rank, floor=floor, replayed=True,
                sends=len(state['plans']), owners=state['owners'], live_decode=True)))
            state['logged'] = True
        return
    if opcode != -2:
        raise RuntimeError(f'Unknown graph service opcode {opcode}')
    message = [None]
    torch.distributed.recv_object_list(message, src=owner, group=cpu)
    description = message[0]
    if description['floor'] != floor:
        raise RuntimeError('Producer capture topology mismatch')
    _release(worker)
    device = new_transport(description['members'], description['epoch'])
    plans = description['plans']
    aliases = SimpleNamespace()
    raw_pairs = {}
    source_bases = {}
    for plan in plans:
        for layer, slot, expert in plan['rows']:
            if (layer, slot) in raw_pairs:continue
            pair = []
            for name in ('w13', 'w2'):
                key = (layer, name)
                if key not in source_bases:
                    base = getattr(worker._availability_snapshot_layers[layer], name + '_weight')
                    if torch_npu.get_npu_format(base) != 29:
                        base = torch_npu.npu_format_cast(base, 29)
                    source_bases[key] = base
                pair.append(raw_nz(aliases, source_bases[key], slot))
            raw_pairs[(layer, slot)] = pair
    # Preallocate only a reusable flat payload per destination/shape. Keeping
    # one full payload per layer would recreate a redundant resident model.
    buffers = {}
    for plan in plans:
        rows = plan['rows']
        pair = cache[(rows[0][0], rows[0][1])]
        shapes = [tuple(value.shape[1:]) for value in pair]
        count = len(rows)
        key = (plan['owner'], count, tuple(shapes))
        if key not in buffers:
            buffers[key] = torch.empty(count * sum(value.numel() for value in pair),
                                       dtype=pair[0].dtype, device=pair[0].device)
        plan['buffer_key'] = key
        plan['shapes'] = shapes
    torch.npu.synchronize()
    stream = torch.npu.Stream(device=worker.model_runner.device)
    graph = torch.npu.NPUGraph()
    # All producer pool retirement and allocation must precede ANY consumer
    # entering its next capture. Otherwise new HCCL receive capture can pin
    # the same shared virtual-memory ranges that a producer is unmapping.
    torch.distributed.send_object_list([dict(prepared=True, floor=floor)], dst=owner, group=cpu)
    warmup = [None]
    torch.distributed.recv_object_list(warmup, src=owner, group=cpu)
    if warmup[0] != dict(begin_transport_warmup=True, floor=floor):
        raise RuntimeError('Producer did not receive transport warmup commit')
    # A newly joined P2P pair must create/register its HCCL buffers OUTSIDE
    # graph capture. In particular an F8 provider may serve a new F4 owner.
    # A warmup of the old owner or the old eager-format buffer is insufficient.
    for key, payload in buffers.items():
        payload.zero_()
        torch.distributed.isend(payload, dst=key[0], group=device).wait()
    torch.npu.synchronize()
    torch.distributed.send_object_list([dict(transport_ready=True, floor=floor)], dst=owner, group=cpu)
    begin = [None]
    torch.distributed.recv_object_list(begin, src=owner, group=cpu)
    if begin[0] != dict(begin_capture=True, floor=floor):
        raise RuntimeError('Producer did not receive matching capture-epoch commit')
    with torch.npu.graph(graph, stream=stream):
        for plan in plans:
            payload = buffers[plan['buffer_key']]
            rows = plan['rows']
            count = len(rows)
            a = cache[(rows[0][0], rows[0][1])][0].numel()
            batch13 = payload[:count*a].view(count, a)
            batch2 = payload[count*a:].view(count, -1)
            for index, (layer, slot, expert) in enumerate(rows):
                pair = raw_pairs[(layer, slot)]
                batch13[index].copy_(pair[0], non_blocking=True)
                batch2[index].copy_(pair[1], non_blocking=True)
            torch.distributed.isend(payload, dst=plan['owner'], group=device).wait()
            remember_p2p_stream(aliases, device, plan['owner'])
        join_p2p_streams(aliases)
    worker._availability_source_graph = dict(graph=graph, buffers=buffers,
        aliases=aliases, raw_pairs=raw_pairs, source_bases=source_bases,
        plans=plans, stream=stream, floor=floor, logged=False,
        device_group=device,
        owners=sorted({plan['owner'] for plan in plans}))
    torch.distributed.send_object_list([dict(captured=True, floor=floor)], dst=owner, group=cpu)


def install():
    from vllm_ascend.worker.availability_algorithms import AvailabilityAlgorithms
    original = AvailabilityAlgorithms._mode4_remote_cache_service_loop
    if getattr(original, '_availability_graph_service', False):
        return
    # Reuse the tested native-sleep snapshot builder and eager/warmup service
    # verbatim. No generated source or production worker is overwritten.
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    hook = ast.parse('''
if rows < 0:
    _availability_graph_control(self, owner_rank, rows, cols, cpu_group, device_group, expert_cache)
    continue
''').body[0]
    class Insert(ast.NodeTransformer):
        count = 0
        def visit_If(self, node):
            self.generic_visit(node)
            if ast.unparse(node.test) == 'rows <= 0 or cols <= 0':
                self.count += 1
                import copy
                return [copy.deepcopy(hook), node]
            return node
    rewrite = Insert()
    tree = rewrite.visit(tree)
    if rewrite.count != 2:
        raise RuntimeError('Remote service API changed; refusing unsafe graph protocol injection')
    ast.fix_missing_locations(tree)
    scope = dict(original.__globals__, _availability_graph_control=_control)
    exec(compile(tree, '<availability graph source service>', 'exec'), scope)
    extended = scope[original.__name__]
    def service(worker, *args, **kwargs):
        _allocator_enter(worker)
        try:
            return extended(worker, *args, **kwargs)
        finally:
            _release(worker)
            _allocator_exit(worker)
    service._availability_graph_service = True
    AvailabilityAlgorithms._mode4_remote_cache_service_loop = service


def command(mode, source, opcode, floor):
    if mode == 5:
        header = torch.zeros((129, 3), dtype=torch.int64)
        header[0, :2] = torch.tensor([opcode, floor])
    else:
        header = torch.tensor([opcode, floor], dtype=torch.int64)
    torch.distributed.send(header, dst=source, group=get_world_group().cpu_group, tag=0)


def begin_capture(schedule):
    """Called on all consumers before entering the FULL model capture."""
    local = []
    for layer in schedule.layers:
        for source, rows in schedule.requests(schedule.plans[layer.layer_idx][0], layer):
            local.append(dict(source=source, owner=schedule.worker.rank,
                              rows=[[index, slot, expert] for _, slot, expert, index in rows]))
    group = get_dp_group()
    gathered = [None] * group.world_size
    torch.distributed.all_gather_object(gathered, local, group=group.cpu_group)
    by_source = {}
    for records in gathered:
        for record in records:
            by_source.setdefault(record['source'], []).append(record)
    for plans in by_source.values():
        plans.sort(key=lambda plan:(plan['rows'][0][0], plan['owner']))
    leader = min(schedule.layers[0].lossless_hybrid_active_ranks)
    session = dict(sources=sorted(by_source), leader=leader, floor=schedule.floor,
                   mode=schedule.mode)
    members = sorted(set(by_source) | set(schedule.layers[0].lossless_hybrid_active_ranks))
    epoch_message = [uuid.uuid4().hex if schedule.worker.rank == leader else None]
    torch.distributed.broadcast_object_list(epoch_message, src=leader, group=group.cpu_group)
    epoch = epoch_message[0]
    if schedule.worker.rank == leader:
        for source, plans in sorted(by_source.items()):
            command(schedule.mode, source, -2, schedule.floor)
            torch.distributed.send_object_list([dict(floor=schedule.floor, plans=plans,
                                                     members=members, epoch=epoch)],
                dst=source, group=get_world_group().cpu_group)
    schedule.remote_device_group = new_transport(members, epoch)
    if schedule.worker.rank == leader:
        for source in sorted(by_source):
            ready = [None]
            torch.distributed.recv_object_list(ready, src=source, group=get_world_group().cpu_group)
            if ready[0] != dict(prepared=True, floor=schedule.floor):
                raise RuntimeError('Remote producer did not finish old-pool retirement')
    torch.distributed.barrier(group=group.cpu_group)
    if schedule.worker.rank == leader:
        for source in sorted(by_source):
            torch.distributed.send_object_list([dict(begin_transport_warmup=True, floor=schedule.floor)],
                dst=source, group=get_world_group().cpu_group)
    schedule.prime_remote_transport()
    if schedule.worker.rank == leader:
        for source in sorted(by_source):
            ready = [None]
            torch.distributed.recv_object_list(ready, src=source, group=get_world_group().cpu_group)
            if ready[0] != dict(transport_ready=True, floor=schedule.floor):
                raise RuntimeError('Remote transport was not initialized outside capture')
    torch.distributed.barrier(group=group.cpu_group)
    if schedule.worker.rank == leader:
        for source in sorted(by_source):
            torch.distributed.send_object_list([dict(begin_capture=True, floor=schedule.floor)],
                dst=source, group=get_world_group().cpu_group)
    return session


def finish_capture(schedule, session):
    if schedule.worker.rank == session['leader']:
        for source in session['sources']:
            reply = [None]
            torch.distributed.recv_object_list(reply, src=source, group=get_world_group().cpu_group)
            if reply[0] != dict(captured=True, floor=schedule.floor):
                raise RuntimeError('Remote producer did not acknowledge current graph capture')
        logger.warning('EXPERT_REMOTE_GRAPH_SESSION %s', json.dumps(session))
    torch.distributed.barrier(group=get_dp_group().cpu_group)


def replay(schedule, session, *, live):
    if schedule.worker.rank == session['leader']:
        for source in session['sources']:
            command(schedule.mode, source, -4 if live else -3, schedule.floor)
