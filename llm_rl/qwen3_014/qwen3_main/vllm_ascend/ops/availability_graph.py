"""Opt-in FULL-decode expert retrieval candidate, isolated from production.

CPU swap uses a static exhaustive wave schedule, rather than reading routing
IDs back to Python. Double-buffered modes retain two device weight slots.
CPU sources and formatted destination aliases stay alive for the graph epoch.
Remote payload receives are captured; host control requests are submitted at
each replay, not just at capture. Cache service devices remain charged.

This is an experimental implementation. Only the hardware parity/audit queue
can establish that a particular arm is usable. No eager fallback is allowed.
"""
from collections import defaultdict
from functools import wraps
import json
import os
import threading
import time

import torch
import torch_npu
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.distributed.parallel_state import get_world_group
from vllm.logger import logger
from vllm_ascend.ops.availability_storage import storage_alias
from vllm_ascend.ops.availability_graph_storage import pack_nz_cpu, raw_nz
from vllm_ascend.ops.availability_graph_streams import remember_p2p_stream, join_p2p_streams


_local = threading.local()


def enabled():
    return os.getenv('ADAFLOOR_EXPERT_AVAILABILITY_FULL_GRAPH') == '1'


def wave_layout(rank_owned, capacity):
    """Static complete ownership partition, identical on all surviving ranks."""
    if not rank_owned or capacity <= 0:
        raise ValueError('Empty ownership or invalid wave capacity')
    sizes = {len(row) for row in rank_owned}
    flat = [expert for row in rank_owned for expert in row]
    if len(sizes) != 1 or len(set(flat)) != len(flat):
        raise ValueError('Ownership must be balanced and disjoint')
    size = next(iter(sizes))
    if size % capacity:
        raise ValueError('Static waves require whole expert blocks')
    return [[row[start:start + capacity] for row in rank_owned]
            for start in range(0, size, capacity)]


def unique_wave_ids(mapped, expert_count, rank):
    """Keep live routes and fill masked slots without duplicate row IDs.

    MC2 requires the top-k expert IDs of a token to be distinct even when
    some route weights are zero. A modulo placeholder can collide with an
    actual selected expert and violates that kernel input contract.
    """
    active = mapped >= 0
    tokens, topk = mapped.shape
    offsets = torch.arange(expert_count, device=mapped.device, dtype=mapped.dtype)
    rotation = torch.arange(tokens, device=mapped.device, dtype=mapped.dtype) * topk + rank * tokens * topk
    candidates = (offsets.unsqueeze(0) + rotation.unsqueeze(1)) % expert_count
    forbidden = torch.nn.functional.one_hot(mapped.clamp_min(0).long(), expert_count).sum(dim=1) > 0
    unavailable = forbidden.gather(1, candidates.long())
    scores = offsets.unsqueeze(0) + unavailable.to(offsets.dtype) * expert_count
    # Ascend integer ArgSort falls back to AiCPU. Scores are small exact
    # integers, so float32 sorting preserves the ordering on the device.
    order = scores.float().argsort(dim=1)[:, :topk]
    unused = candidates.gather(1, order)
    ordinal = (~active).long().cumsum(dim=1).sub(1).clamp_min(0)
    return torch.where(active, mapped, unused.gather(1, ordinal))


class Schedule:
    def __init__(self, worker):
        self.worker = worker
        self.layers = [module for module in worker.model_runner.model.modules()
                       if hasattr(module, 'elastic_execution_mode')]
        self.layers.sort(key=lambda layer: layer.layer_idx)
        self.mode = int(self.layers[0].elastic_execution_mode)
        self.stream = torch.npu.Stream(device=worker.model_runner.device)
        self.ready = [torch.npu.Event(), torch.npu.Event()]
        self.slots = []
        self.plans = {}
        self.recv_buffers = {}
        self.pending_requests = []
        self.bytes_cpu = 0
        self.bytes_remote = 0
        self.logged = set()
        first = self.layers[0]
        owned = first.lossless_hybrid_rank_owned_expert_ids
        if not owned:
            raise RuntimeError('Graph retrieval prepared without ownership')
        self.floor = len(owned)
        rows = 8 if self.mode == 2 else len(owned[0])
        for _ in range(1 if self.mode == 2 else 2):
            slot = {}
            for name in ('w13', 'w2'):
                base = getattr(first, name + '_weight')
                shape = (rows,) + tuple(base.shape[1:])
                weight = torch_npu.npu_format_cast(torch.empty(shape, dtype=base.dtype, device=base.device),
                                                   torch_npu.get_npu_format(base))
                slot[name] = weight
            self.slots.append(slot)
        for layer in self.layers:
            self.plans[layer.layer_idx] = self.prepare(layer)
        self.full_maps = {}
        if self.mode == 2:
            for layer in self.layers:
                owned = layer.lossless_hybrid_rank_owned_expert_ids
                mapping = torch.full((layer.elastic_original_num_experts,), -1, dtype=torch.int32)
                for peer, experts in enumerate(owned):
                    for row, expert in enumerate(experts):
                        mapping[expert] = peer * len(experts) + row
                self.full_maps[layer.layer_idx] = mapping.to(layer.w13_weight.device)
        # Materialize all zero-offset aliases before capture. The staging
        # storage is shared across layers, not one device allocation per layer.
        for slot in self.slots:
            for name in ('w13', 'w2'):
                for row in range(rows):
                    raw_nz(self, slot[name], row)

    def prepare(self, layer):
        owned = layer.lossless_hybrid_rank_owned_expert_ids
        rank = layer.lossless_hybrid_active_rank_index
        blocks = wave_layout(owned, 8) if self.mode == 2 else [owned]
        plans = []
        primary = getattr(layer, 'lossless_mode3_primary_prefix_local_slots', {})
        if not primary:
            table = layer.elastic_original_expert_map.detach().cpu().tolist()
            primary = {expert: row for expert, row in enumerate(table) if row >= 0}
        remote = getattr(layer, 'lossless_mode4_remote_source_by_expert', {})
        for block in blocks:
            mapping = torch.full((layer.elastic_original_num_experts,), -1,
                                 dtype=torch.int32, device='cpu')
            for owner, experts in enumerate(block):
                for row, expert in enumerate(experts):
                    mapping[expert] = owner * len(experts) + row
            plan = dict(mapping=mapping.to(layer.w13_weight.device),
                        experts=len(block) * len(block[rank]),
                        local=len(block[rank]), cpu=[], npu=[], remote=[])
            physical_map = torch.full((plan['experts'],), -1, dtype=torch.int32)
            begin = rank * plan['local']
            physical_map[begin:begin+plan['local']] = torch.arange(plan['local'], dtype=torch.int32)
            plan['expert_map'] = physical_map.to(layer.w13_weight.device)
            for row, expert in enumerate(block[rank]):
                if self.mode != 2 and expert in primary:
                    plan['npu'].append((row, int(primary[expert])))
                elif self.mode in (4, 5) and expert in remote:
                    source, source_slot = remote[expert]
                    plan['remote'].append((row, int(source), int(source_slot), expert))
                else:
                    if self.mode == 4:
                        raise RuntimeError('Remote-only graph arm has a CPU source')
                    pair = layer._get_lossless_cpu_pair_for_expert(expert)
                    # A distinct stable pinned source per layer/wave. Reusing
                    # a host packing scratch would replay the last layer's data.
                    pair = tuple(pack_nz_cpu(value.detach()).pin_memory()
                                 for value in pair)
                    plan['cpu'].append((row, pair))
                    self.bytes_cpu += sum(v.numel() * v.element_size() for v in pair)
            for row, _, _, _ in plan['remote']:
                self.bytes_remote += sum(getattr(layer, n + '_weight')[0].numel()
                                         * getattr(layer, n + '_weight').element_size()
                                         for n in ('w13', 'w2'))
            plans.append(plan)
        return plans

    def requests(self, plan, layer):
        by_source = defaultdict(list)
        for row, source, source_slot, expert in plan['remote']:
            by_source[source].append((row, source_slot, expert, layer.layer_idx))
        return sorted(by_source.items())

    def receive(self, plan, layer, slot):
        context = getattr(_local, 'capture', None)
        if context is None:
            # Warmup is not graph replay. Preserve the original request service
            # for warmup, including its exact-format scatter implementation.
            assignments = [(row, source, source_slot, expert, index)
                           for source, rows in self.requests(plan, layer)
                           for row, source_slot, expert, index in rows]
            if assignments:
                self.worker._mode4_fetch_remote_experts_to_slot(
                    layer, assignments, slot['w13'], slot['w2'], async_copy=True)
            return
        if context.get('producer_session') is None:
            raise RuntimeError('Remote FULL capture requires coordinated producer graphs')
        world = get_world_group()
        for source, assignments in self.requests(plan, layer):
            rows = len(assignments)
            a = slot['w13'][0].numel()
            b = slot['w2'][0].numel()
            key = (source, rows, a, b)
            payload = self.recv_buffers.get(key)
            if payload is None:
                payload = torch.empty(rows * (a + b), device=slot['w13'].device,
                                      dtype=slot['w13'].dtype)
                self.recv_buffers[key] = payload
            request = [[index, source_slot, expert]
                       for _, source_slot, expert, index in assignments]
            context['requests'].append((self, source, request))
            torch.distributed.irecv(payload, src=source, group=self.remote_device_group).wait()
            remember_p2p_stream(self, self.remote_device_group, source)
            pieces = (payload[:rows*a].view(rows, a),
                      payload[rows*a:].view(rows, b))
            for i, (row, _, _, _) in enumerate(assignments):
                for name, values in zip(('w13', 'w2'), pieces):
                    raw_nz(self, slot[name], row).copy_(values[i], non_blocking=True)

    def prime_remote_transport(self):
        """Initialize every new source/shape pair on stable non-graph storage."""
        world = get_world_group()
        for layer in self.layers:
            slot = self.slots[layer.layer_idx % 2]
            for source, assignments in self.requests(self.plans[layer.layer_idx][0], layer):
                rows = len(assignments)
                a, b = (slot[name][0].numel() for name in ('w13', 'w2'))
                key = (source, rows, a, b)
                if key in self.recv_buffers:
                    continue
                payload = torch.empty(rows * (a+b), device=slot['w13'].device,
                                      dtype=slot['w13'].dtype)
                self.recv_buffers[key] = payload
                torch.distributed.irecv(payload, src=source, group=self.remote_device_group).wait()
        torch.npu.synchronize()
        logger.warning('EXPERT_REMOTE_TRANSPORT_READY %s', json.dumps(dict(
            rank=self.worker.rank, floor=self.floor, pairs=len(self.recv_buffers),
            outside_capture=True)))

    def fetch(self, layer, plan, slot):
        for row, pair in plan['cpu']:
            for name, host in zip(('w13', 'w2'), pair):
                raw_nz(self, slot[name], row).copy_(host, non_blocking=True)
        for row, source in plan['npu']:
            for name in ('w13', 'w2'):
                target = raw_nz(self, slot[name], row)
                original = raw_nz(self, getattr(layer, name + '_weight'), source)
                target.copy_(original, non_blocking=True)
        if plan['remote']:
            self.receive(plan, layer, slot)

    def bind(self, layer):
        index = layer.layer_idx
        slot = self.slots[index % 2]
        current = torch.npu.current_stream()
        if index == self.layers[0].layer_idx:
            self.fetch(layer, self.plans[index][0], slot)
        else:
            current.wait_event(self.ready[index % 2])
        next_index = index + 1
        if next_index in self.plans:
            self.stream.wait_stream(current)
            with torch.npu.stream(self.stream):
                self.fetch(self.layers[next_index], self.plans[next_index][0],
                           self.slots[next_index % 2])
                self.ready[next_index % 2].record()
        return slot

    def cpu_single_dispatch(self, layer, x, ids, weights, row_idx, comm):
        """Keep one dispatch/combine, matching the original reduction order.

        Expert work is still swapped through an eight-row weight slot. Only
        token selection inside a wave is changed from Python slices to fixed
        device gathers/scatters, using actual device-side expert counts.
        """
        from vllm_ascend.ops.moe.moe_mlp import unified_apply_mlp
        owned = layer.lossless_hybrid_rank_owned_expert_ids
        count = len(owned[0])
        dispatcher = comm.token_dispatcher
        old = (dispatcher.num_experts, getattr(dispatcher, 'num_experts_local', None),
               dispatcher.expert_token_nums_type)
        dispatcher.num_experts = layer.elastic_original_num_experts
        dispatcher.num_experts_local = count
        dispatcher.expert_token_nums_type = 1
        physical_ids = self.full_maps[layer.layer_idx][ids]
        try:
            dispatched = dispatcher.token_dispatch(
                hidden_states=x, topk_weights=weights.to(x.dtype), topk_ids=physical_ids,
                row_idx=row_idx, expert_map=layer.expert_map, log2phy=None,
                global_redundant_expert_num=0, shared_experts=None,
                quantized_x_for_share=None, dynamic_scale_for_share=None,
                mc2_mask=get_forward_context().mc2_mask,
                apply_router_weight_on_input=False, with_quant=False)
            hidden = dispatched['hidden_states']
            counts = dispatched['group_list']
            if dispatched['group_list_type'] != 1 or counts.numel() != count:
                raise RuntimeError('Static CPU waves require one device count per owned expert')
            output = torch.zeros_like(hidden)
            positions = torch.arange(hidden.shape[0], dtype=torch.long, device=hidden.device)
            offsets = torch.cat((torch.zeros(1, dtype=counts.dtype, device=counts.device), counts.cumsum(0)))
            for wave, plan in enumerate(self.plans[layer.layer_idx]):
                slot = self.slots[0]
                self.fetch(layer, plan, slot)
                start = wave * 8
                wave_counts = counts[start:start+8]
                base = offsets[start]
                live = positions < wave_counts.sum()
                indices = (positions + base).clamp(max=hidden.shape[0]-1)
                gathered = hidden.index_select(0, indices)
                value = unified_apply_mlp(
                    hidden_states=gathered, w1=slot['w13'], w2=slot['w2'],
                    w1_scale=None, w2_scale=None,
                    group_list=wave_counts, group_list_type=1, need_trans=True)
                value = torch.where(live.unsqueeze(1), value, torch.zeros_like(value))
                output.index_add_(0, indices, value)
            return dispatcher.token_combine(hidden_states=output)
        finally:
            dispatcher.num_experts, dispatcher.num_experts_local, dispatcher.expert_token_nums_type = old

    def enqueue(self, source, request):
        world = get_world_group()
        value = torch.tensor(request, dtype=torch.int64)
        if self.mode == 5:
            control = torch.zeros((129, 3), dtype=torch.int64)
            control[0, :2] = torch.tensor([len(request), 3])
            control[1:len(request)+1] = value
            pieces = (control,)
        else:
            pieces = (torch.tensor([len(request), 3], dtype=torch.int64), value)
        for piece in pieces:
            work = torch.distributed.isend(piece, dst=source, group=world.cpu_group, tag=0)
            self.pending_requests.append((work, piece))

    def account_replay(self):
        # These counters account executed captured copy tasks, not Python
        # materialization calls during warmup/capture.
        first = self.layers[0]
        first._availability_cpu_h2d_bytes = getattr(first, '_availability_cpu_h2d_bytes', 0) + self.bytes_cpu
        self.worker._availability_remote_bytes = getattr(self.worker, '_availability_remote_bytes', 0) + self.bytes_remote
        for layer in self.layers:
            key = (self.floor, layer.layer_idx)
            if key not in self.logged:
                logger.warning('EXPERT_MECHANISM_AUDIT %s', json.dumps(dict(
                    time=time.time(), rank=self.worker.rank, mode=self.mode,
                    floor=self.floor, layer=layer.layer_idx, path='full_graph_static_retrieval',
                    executed=True, live_decode=True)))
                self.logged.add(key)


def install(namespace):
    if not enabled():
        return
    cls = namespace['AscendUnquantizedFusedMoEMethod']
    if getattr(cls, '_availability_graph_installed', False):
        return
    cls._availability_graph_installed = True
    original_init = cls.__init__
    original_apply = cls.apply

    def single_wave(self, *args, **kwargs):
        from vllm_ascend.ops.fused_moe_legacy import AscendUnquantizedFusedMoEMethod as Native
        # The migrated eager caller has an explicit ID-domain flag, while
        # the native graph helper represents that state by omitting log2phy.
        if kwargs.pop('ids_already_runtime_remapped', False):
            kwargs['log2phy'] = None
        return Native._execute_single_wave(self, *args, **kwargs)

    @wraps(original_init)
    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.use_aclgraph = True
        self.skip_invalid_topk_check = True

    @wraps(original_apply)
    def apply(self, layer, x, router_logits, top_k, renormalize, **kwargs):
        from vllm_ascend.ops.fused_moe_legacy import AscendUnquantizedFusedMoEMethod as Native
        capture = getattr(_local, 'capture', None)
        if capture is not None:
            capture['layers'].add((layer.layer_idx, namespace['get_dp_group']().world_size,
                                   int(layer.elastic_execution_mode)))
        if kwargs.get('is_prefill', False):
            if capture is not None:capture.setdefault('prefill_layers', set()).add(layer.layer_idx)
            return original_apply(self, layer, x, router_logits, top_k, renormalize, **kwargs)
        if not layer.lossless_hybrid_active or layer.elastic_execution_mode == 1:
            if capture is not None:capture.setdefault('native_layers', set()).add(layer.layer_idx)
            return Native.apply(self, layer, x, router_logits, top_k, renormalize, **kwargs)
        schedule = getattr(layer, '_availability_graph_schedule', None)
        if schedule is None:
            raise RuntimeError('FULL graph retrieval requires a topology-specific schedule')
        if capture is not None:
            capture['schedules'].add(schedule)
        mask = kwargs.get('active_expert_mask')
        if mask is not None:
            router_logits = router_logits.masked_fill(~mask.bool(), torch.finfo(router_logits.dtype).min)
        weights, ids, rows = namespace['select_experts'](
            hidden_states=x, router_logits=router_logits, top_k=top_k,
            renormalize=renormalize, use_grouped_topk=kwargs.get('use_grouped_topk', False),
            topk_group=kwargs.get('topk_group'), num_expert_group=kwargs.get('num_expert_group'),
            custom_routing_function=kwargs.get('custom_routing_function'),
            scoring_func=kwargs.get('scoring_func', 'softmax'),
            e_score_correction_bias=kwargs.get('e_score_correction_bias'),
            global_num_experts=layer.elastic_original_num_experts)
        comm = get_forward_context().moe_comm_method
        if comm.token_dispatcher.__class__.__name__ != 'TokenDispatcherWithMC2':
            raise RuntimeError('FULL graph static retrieval requires MC2, no host all-to-all fallback')
        if schedule.mode == 2:
            return schedule.cpu_single_dispatch(layer, x, ids, weights, rows, comm)
        # Double-buffered modes materialize the complete owned expert set
        # once per layer. Their map is bijective, so no placeholder routes,
        # masking, sorting or repeated combine are necessary.
        plans = schedule.plans[layer.layer_idx]
        if len(plans) != 1:
            raise RuntimeError('Double-buffered graph expects one complete ownership plan')
        plan = plans[0]
        slot = schedule.bind(layer)
        dispatcher = comm.token_dispatcher
        old = (dispatcher.num_experts, getattr(dispatcher, 'num_experts_local', None),
               dispatcher.expert_token_nums_type)
        dispatcher.num_experts = plan['experts']
        dispatcher.num_experts_local = plan['local']
        dispatcher.expert_token_nums_type = 1
        try:
            value = comm.fused_experts(
                hidden_states=x, w1=slot['w13'], w2=slot['w2'],
                topk_weights=weights.to(x.dtype), topk_ids=plan['mapping'][ids], row_idx=rows,
                global_num_experts=plan['experts'], expert_map=plan['expert_map'],
                shared_experts=None, quantized_x_for_share=None,
                dynamic_scale_for_share=None, log2phy=None,
                global_redundant_expert_num=0, need_trans=True,
                dynamic_eplb=False, mc2_mask=get_forward_context().mc2_mask)
            if capture is not None and layer.layer_idx == schedule.layers[-1].layer_idx:
                join_p2p_streams(schedule, schedule.stream)
                capture['joined_streams'] = dict(
                    root=torch.npu.current_stream().stream_id,
                    prefetch=schedule.stream.stream_id,
                    p2p=sorted(getattr(schedule, '_availability_p2p_streams', {})))
            return value
        finally:
            dispatcher.num_experts, dispatcher.num_experts_local, dispatcher.expert_token_nums_type = old

    cls.__init__ = initialize
    cls.apply = apply
    # Keep the ID-domain adapter. Assigning Native._execute_single_wave
    # directly would discard the compatibility flag used by eager prefill.
    cls._execute_single_wave = single_wave
    install_wrapper()


def install_wrapper():
    from vllm_ascend.compilation.acl_graph import ACLGraphWrapper
    original = ACLGraphWrapper.__call__
    if getattr(original, '_availability_graph_hook', False):
        return

    @wraps(original)
    def call(self, *args, **kwargs):
        context = get_forward_context()
        if (self.runtime_mode != CUDAGraphMode.FULL or
                context.cudagraph_runtime_mode != CUDAGraphMode.FULL):
            return original(self, *args, **kwargs)
        descriptor = context.batch_descriptor
        entry = self.concrete_aclgraph_entries.get(descriptor)
        if entry is None or entry.aclgraph is None:
            owner = getattr(self, '_availability_owner_schedule', None)
            session = None
            if owner is not None and owner.mode in (4, 5):
                from vllm_ascend.worker.availability_graph_service import begin_capture
                session = begin_capture(owner)
            previous = getattr(_local, 'capture', None)
            record = dict(requests=[], schedules=set(), layers=set(), producer_session=session)
            _local.capture = record
            try:
                result = original(self, *args, **kwargs)
                entry = self.concrete_aclgraph_entries[descriptor]
                entry._availability_requests = record['requests']
                entry._availability_schedules = record['schedules']
                entry._availability_layers = record['layers']
                entry._availability_remote_session = session
                if session is not None:
                    from vllm_ascend.worker.availability_graph_service import finish_capture
                    finish_capture(owner, session)
                return result
            except Exception:
                logger.warning('EXPERT_FULL_GRAPH_CAPTURE_FAILURE_AUDIT %s', json.dumps(dict(
                    rank=torch.distributed.get_rank(), layers=sorted(record['layers']),
                    prefill_layers=sorted(record.get('prefill_layers', [])),
                    native_layers=sorted(record.get('native_layers', [])),
                    schedules=len(record['schedules']), joined_streams=record.get('joined_streams'))))
                raise
            finally:
                _local.capture = previous
        requests = getattr(entry, '_availability_requests', [])
        schedules = getattr(entry, '_availability_schedules', set())
        session = getattr(entry, '_availability_remote_session', None)
        # Complete previous graph and control sends before reusing payload
        # storage. Never mutate a CPU tensor while an isend still references it.
        if session is not None:
            torch.npu.synchronize()
            from vllm_ascend.worker.availability_graph_service import replay
            replay(getattr(self, '_availability_owner_schedule'), session,
                   live=bool(getattr(context, 'availability_live_decode', False))
                   and not getattr(context, 'in_profile_run', False))
        elif requests:
            raise RuntimeError('Remote graph replay has no coordinated producer session')
        result = original(self, *args, **kwargs)
        if (getattr(context, 'availability_live_decode', False)
                and not getattr(context, 'in_profile_run', False)):
            for schedule in schedules:
                schedule.account_replay()
            if not getattr(entry, '_availability_replay_audited', False):
                for layer, floor, mode in sorted(getattr(entry, '_availability_layers', [])):
                    logger.warning('EXPERT_FULL_GRAPH_REPLAY_AUDIT %s', json.dumps(dict(
                        rank=torch.distributed.get_rank(), layer=layer, floor=floor,
                        mode=mode, replayed=True)))
                entry._availability_replay_audited = True
        return result

    call._availability_graph_hook = True
    ACLGraphWrapper.__call__ = call


def prepare(worker):
    if not enabled():
        return
    if getattr(worker, '_availability_graph_schedule', None) is not None:
        # Both dispatcher warmup and recapture request preparation. Reuse
        # addresses for this topology; invalidation retires the old epoch.
        return
    layers = [module for module in worker.model_runner.model.modules()
              if hasattr(module, 'elastic_execution_mode')]
    hybrid = bool(layers and layers[0].lossless_hybrid_active)
    if not hybrid or int(layers[0].elastic_execution_mode) == 1:
        _local.schedule = None
        return
    schedule = Schedule(worker)
    worker._availability_graph_schedule = schedule
    for layer in layers:
        layer._availability_graph_schedule = schedule
    worker.model_runner.model._availability_owner_schedule = schedule
    _local.schedule = schedule


def retire(worker):
    schedule = getattr(worker, '_availability_graph_schedule', None)
    if schedule is not None:
        torch.npu.synchronize()
        device_group = getattr(schedule, 'remote_device_group', None)
        if device_group is not None:
            torch.distributed.destroy_process_group(device_group)
            schedule.remote_device_group = None
        for work, piece in schedule.pending_requests:
            work.wait()
        for layer in schedule.layers:
            layer._availability_graph_schedule = None
        worker._availability_graph_schedule = None
        worker.model_runner.model._availability_owner_schedule = None
    _local.schedule = None
