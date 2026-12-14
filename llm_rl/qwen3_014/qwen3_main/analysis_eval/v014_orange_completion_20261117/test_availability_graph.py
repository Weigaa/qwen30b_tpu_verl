"""CPU protocol tests. Passing these is not NPU model correctness evidence."""
import ast
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_availability_graph as runner


class GraphProtocolTests(unittest.TestCase):
    def test_transport_rendezvous_is_an_explicit_epoch_not_local_pg_count(self):
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        from torch.distributed import distributed_c10d as c10d
        import datetime
        tree = ast.parse((runner.base.REPO/'vllm_ascend/worker/availability_graph_service.py').read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'new_transport')
        namespace = dict(datetime=datetime, torch=NS(distributed=NS(get_rank=lambda:12)))
        exec(compile(ast.Module(body=[fn], type_ignores=[]), '<graph transport rendezvous>', 'exec'), namespace)
        calls = []
        def create(*args, **kwargs):
            calls.append(args)
            return object(), 'store'
        world = NS(pg_group_ranks={})
        with patch.object(c10d, '_new_process_group_helper', create), \
             patch.object(c10d, '_get_default_store', lambda:'default_store'), \
             patch.object(c10d, '_world', world):
            group = namespace[fn.name]([0, 4, 12], 'epoch_a')
            namespace[fn.name]([0, 4, 12], 'epoch_b')
        self.assertEqual(calls[0][:3], (3, 2, [0, 4, 12]))
        self.assertEqual([call[5] for call in calls], ['availability_graph_epoch_a', 'availability_graph_epoch_b'])
        self.assertEqual(world.pg_group_ranks[group], {0:0, 4:1, 12:2})

    def test_remote_transport_primes_each_shape_once_before_capture(self):
        from types import SimpleNamespace as NS
        import torch
        tree = ast.parse((runner.base.REPO/'vllm_ascend/ops/availability_graph.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Schedule')
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                  and n.name == 'prime_remote_transport')
        calls = []
        fake = NS(empty=torch.empty, npu=NS(synchronize=lambda:calls.append('sync')),
            distributed=NS(irecv=lambda payload, src, group:(calls.append(src) or NS(wait=lambda:None))))
        namespace = dict(torch=fake, json=json, get_world_group=lambda:NS(device_group='device'),
                         logger=NS(warning=lambda *args:None))
        exec(compile(ast.Module(body=[fn], type_ignores=[]), '<prime stable remote buffers>', 'exec'), namespace)
        slot = dict(w13=torch.zeros(8, 2, 3), w2=torch.zeros(8, 3, 2))
        schedule = NS(layers=[NS(layer_idx=i) for i in (0, 1)], slots=[slot, slot],
            remote_device_group='epoch_device',
            plans={0:[None], 1:[None]}, recv_buffers={}, floor=4, worker=NS(rank=12),
            requests=lambda *a:[(0, [(0, 0, 0, 0)]), (4, [(1, 0, 1, 0)])])
        namespace[fn.name](schedule)
        self.assertEqual(calls, [0, 4, 'sync'])
        self.assertEqual(len(schedule.recv_buffers), 2)
        self.assertEqual({v.numel() for v in schedule.recv_buffers.values()}, {12})

    def test_every_peer_stream_and_prefetch_stream_are_joined(self):
        from types import SimpleNamespace as NS
        source = runner.base.REPO/'vllm_ascend/ops/availability_graph_streams.py'
        functions = [n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef)]
        waits = []
        current = NS(device_index=0, device_type=20,
                     wait_stream=lambda stream:waits.append(stream.stream_id))
        backend = NS(_get_stream_id=lambda p2p, peer:21+peer)
        fake = NS(device=lambda name:name, distributed=NS(get_group_rank=lambda group, peer:peer),
            npu=NS(current_stream=lambda:current,
            Stream=lambda **kwargs:NS(**kwargs)))
        namespace = dict(torch=fake)
        exec(compile(ast.Module(body=functions, type_ignores=[]), '<P2P capture stream closure>', 'exec'), namespace)
        owner = NS();group = NS(_get_backend=lambda device:backend)
        for peer in (0, 1, 0):namespace['remember_p2p_stream'](owner, group, peer)
        namespace['join_p2p_streams'](owner, NS(stream_id=77))
        self.assertEqual(waits, [21, 22, 77])

    def test_deferred_allocator_is_not_reported_as_applied(self):
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        import os
        source = runner.base.REPO/'verl/utils/device.py'
        fn = next(n for n in ast.parse(source.read_text()).body
                  if isinstance(n, ast.FunctionDef) and n.name == 'set_expandable_segments')
        calls, logs = [], []
        namespace = dict(os=os, json=json, is_cuda_available=False, is_npu_available=True,
            torch=NS(npu=NS(memory=NS(_set_allocator_settings=calls.append))),
            logger=NS(warning=lambda *args:logs.append(args)))
        exec(compile(ast.Module(body=[fn], type_ignores=[]), '<truthful phase allocator audit>', 'exec'), namespace)
        fake = NS(apply_phase_allocator=lambda enable:False)
        with patch.dict(sys.modules, {'vllm_ascend.worker.availability_graph_service':fake}):
            with patch.dict(os.environ, {'ADAFLOOR_EXPERT_AVAILABILITY_FULL_GRAPH':'1'}):
                namespace['set_expandable_segments'](True)
        self.assertEqual(calls, [])
        self.assertTrue(any(json.loads(args[1]).get('applied') is False for args in logs))
        with patch.dict(os.environ, {'ADAFLOOR_EXPERT_AVAILABILITY_FULL_GRAPH':'0'}):
            namespace['set_expandable_segments'](False)
        self.assertEqual(calls, ['expandable_segments:False'])

    def test_source_role_defers_training_allocator_until_graph_service_finishes(self):
        from types import SimpleNamespace as NS
        import threading
        source = runner.base.REPO/'vllm_ascend/worker/availability_graph_service.py'
        names = ('apply_phase_allocator', '_allocator_enter', '_allocator_exit')
        functions = [n for n in ast.parse(source.read_text()).body
                     if isinstance(n, ast.FunctionDef) and n.name in names]
        calls = []
        namespace = dict(_allocator_lock=threading.RLock(), _allocator_leases=0,
            _pending_trainer_allocator=False, json=json, logger=NS(warning=lambda *a:None),
            torch=NS(npu=NS(memory=NS(_set_allocator_settings=calls.append))))
        exec(compile(ast.Module(body=functions, type_ignores=[]), '<source role allocator>', 'exec'), namespace)
        worker = NS(rank=0)
        enter, leave, apply = (namespace[n] for n in ('_allocator_enter', '_allocator_exit', 'apply_phase_allocator'))
        enter(worker)
        self.assertEqual(calls, ['expandable_segments:False'])
        self.assertFalse(apply(True))
        self.assertEqual(calls, ['expandable_segments:False'])
        leave(worker)
        self.assertEqual(calls[-1], 'expandable_segments:True')
        enter(worker)
        self.assertFalse(apply(True))
        self.assertTrue(apply(False))
        leave(worker)
        self.assertEqual(calls[-1], 'expandable_segments:False')
        with self.assertRaises(RuntimeError):leave(worker)

    def test_consumers_wait_for_all_producer_retirements_before_capture_commit(self):
        from types import SimpleNamespace as NS
        source = runner.base.REPO/'vllm_ascend/worker/availability_graph_service.py'
        fn = next(n for n in ast.parse(source.read_text()).body
                  if isinstance(n, ast.FunctionDef) and n.name == 'begin_capture')
        calls = []
        def gather(output, local, **kwargs):output[:] = [local, []]
        def send(payload, dst, **kwargs):
            kind = ('begin' if payload[0].get('begin_capture') else
                    'warmup' if payload[0].get('begin_transport_warmup') else 'description')
            calls.append((kind, dst))
        def receive(output, src, **kwargs):
            ready = ('prepared', src) in calls
            kind = 'transport_ready' if ready else 'prepared'
            calls.append((kind, src));output[0] = {kind:True, 'floor':8}
        namespace = dict(get_dp_group=lambda:NS(world_size=2, cpu_group=object()),
            get_world_group=lambda:NS(cpu_group=object()),
            new_transport=lambda members, epoch:(calls.append(('new_group', members)) or 'epoch_device'),
            uuid=NS(uuid4=lambda:NS(hex='test_epoch')),
            command=lambda mode, source, opcode, floor:calls.append(('prepare', source)),
            torch=NS(distributed=NS(all_gather_object=gather, send_object_list=send,
                recv_object_list=receive, broadcast_object_list=lambda *a, **kw:None,
                barrier=lambda **kwargs:calls.append(('barrier', None)))))
        exec(compile(ast.Module(body=[fn], type_ignores=[]), '<two-phase graph epoch>', 'exec'), namespace)
        layer = NS(layer_idx=0, lossless_hybrid_active_ranks=[8, 9])
        schedule = NS(layers=[layer], plans={0:[object()]}, floor=8, mode=4,
                      prime_remote_transport=lambda:calls.append(('prime', None)),
                      worker=NS(rank=8), requests=lambda *a:[(0, [(0, 0, 0, 0)]),
                                                            (1, [(1, 0, 1, 0)])])
        session = namespace['begin_capture'](schedule)
        self.assertEqual(session['sources'], [0, 1])
        barrier = calls.index(('barrier', None))
        self.assertEqual(schedule.remote_device_group, 'epoch_device')
        self.assertLess(calls.index(('new_group', [0, 1, 8, 9])), barrier)
        for source in (0, 1):
            self.assertLess(calls.index(('prepared', source)), barrier)
            self.assertGreater(calls.index(('begin', source)), barrier)
            self.assertLess(calls.index(('warmup', source)), calls.index(('prime', None)))
            self.assertLess(calls.index(('prime', None)), calls.index(('transport_ready', source)))
            self.assertLess(calls.index(('transport_ready', source)), calls.index(('begin', source)))

    def test_remote_pool_reset_is_drained_before_physical_cache_release(self):
        from types import SimpleNamespace as NS
        import os
        source = runner.base.REPO/'vllm_ascend/worker/availability_graph_service.py'
        fn = next(n for n in ast.parse(source.read_text()).body
                  if isinstance(n, ast.FunctionDef) and n.name == '_release')
        calls = []
        fake = NS(npu=NS(synchronize=lambda:calls.append('sync'),
            mem_get_info=lambda:(100, 1000), empty_cache=lambda:calls.append('empty_cache')))
        namespace = dict(torch=fake, gc=NS(collect=lambda:calls.append('collect')),
                         logger=NS(warning=lambda *args:None), json=json, os=os)
        exec(compile(ast.Module(body=[fn], type_ignores=[]), '<producer graph pool retirement>', 'exec'), namespace)
        worker = NS(rank=0, _availability_source_graph=dict(graph=NS(reset=lambda:calls.append('reset'))))
        namespace['_release'](worker)
        self.assertIsNone(worker._availability_source_graph)
        reset, collect, release = (calls.index(name) for name in ('reset', 'collect', 'empty_cache'))
        self.assertLess(reset, collect)
        self.assertLess(collect, release)
        self.assertIn('sync', calls[reset+1:collect])
        self.assertIn('sync', calls[collect+1:release])

    def test_single_dispatch_cpu_waves_preserve_tokens_and_ignore_padding(self):
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        import torch
        tree = ast.parse((runner.base.REPO/'vllm_ascend/ops/availability_graph.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Schedule')
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'cpu_single_dispatch')
        namespace = dict(torch=torch, get_forward_context=lambda:NS(mc2_mask=None))
        exec(compile(ast.Module(body=[fn], type_ignores=[]), '<one dispatch graph waves>', 'exec'), namespace)
        for amounts in ([0]*16, [2, 0, 1]+[0]*5+[3]+[0]*7, [0]*8+[1]*8):
            counts = torch.tensor(amounts, dtype=torch.int64)
            hidden = torch.arange(64, dtype=torch.float32).view(32, 2)
            calls = []
            class Dispatcher:
                num_experts = 128
                num_experts_local = 16
                expert_token_nums_type = 0
                def token_dispatch(self, **kwargs):
                    calls.append('dispatch')
                    return dict(hidden_states=hidden, group_list=counts, group_list_type=1)
                def token_combine(self, hidden_states):
                    calls.append('combine')
                    return hidden_states
            def mlp(hidden_states, w1, w2, w1_scale, w2_scale, group_list, **kwargs):
                self.assertIsNone(w1_scale)
                self.assertIsNone(w2_scale)
                value = torch.full_like(hidden_states, float('nan'))
                offset = 0
                for row, number in enumerate(group_list.tolist()):
                    value[offset:offset+number] = hidden_states[offset:offset+number] * w1[row]
                    offset += number
                return value
            layer = NS(layer_idx=0, elastic_original_num_experts=128, expert_map=object(),
                       lossless_hybrid_rank_owned_expert_ids=[list(range(i*16, (i+1)*16)) for i in range(8)])
            plans = [dict(wave=0), dict(wave=1)]
            schedule = NS(full_maps={0:torch.arange(128)}, slots=[dict(w13=None, w2=None)], plans={0:plans})
            def fetch(layer, plan, slot):
                slot['w13'] = torch.arange(plan['wave']*8+1, plan['wave']*8+9)
            schedule.fetch = fetch
            dispatcher = Dispatcher()
            with patch.dict(sys.modules, {'vllm_ascend.ops.moe.moe_mlp':NS(unified_apply_mlp=mlp)}):
                result = namespace[fn.name](schedule, layer, hidden, torch.tensor([[1, 2]]),
                                            torch.ones(1, 2), None, NS(token_dispatcher=dispatcher))
            expected = torch.zeros_like(hidden);offset = 0
            for expert, number in enumerate(amounts):
                expected[offset:offset+number] = hidden[offset:offset+number] * (expert+1)
                offset += number
            self.assertTrue(torch.equal(result, expected))
            self.assertEqual(calls, ['dispatch', 'combine'])
            self.assertEqual(dispatcher.expert_token_nums_type, 0)

    def test_zero_weight_wave_routes_still_have_distinct_mc2_ids(self):
        import torch
        tree = ast.parse((runner.base.REPO/'vllm_ascend/ops/availability_graph.py').read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'unique_wave_ids')
        namespace = dict(torch=torch)
        exec(compile(ast.Module(body=[fn], type_ignores=[]), '<distinct MC2 routes>', 'exec'), namespace)
        for experts in (32, 64, 128):
            actual = torch.rand(512, experts).argsort(dim=1)[:, :8].to(torch.int32)
            for rank in (0, 3, 7):
                for probability in (0, .3, .7, 1):
                    live = torch.rand(actual.shape) < probability
                    mapped = torch.where(live, actual, -1)
                    ids = namespace['unique_wave_ids'](mapped, experts, rank)
                    self.assertTrue(torch.equal(ids[live], actual[live]))
                    self.assertTrue(bool(((ids >= 0) & (ids < experts)).all()))
                    sorted_ids = ids.sort(dim=1).values
                    self.assertTrue(bool((sorted_ids[:, 1:] != sorted_ids[:, :-1]).all()))

    def test_static_cpu_wave_has_a_physical_map_for_mc2_combine(self):
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        import torch
        tree = ast.parse((runner.base.REPO/'vllm_ascend/ops/availability_graph.py').read_text())
        layout = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'wave_layout')
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Schedule')
        prepare = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'prepare')
        namespace = dict(torch=torch, pack_nz_cpu=lambda value:value.flatten())
        exec(compile(ast.Module(body=[layout, prepare], type_ignores=[]), '<physical MC2 plan>', 'exec'), namespace)
        owned = [list(range(rank*32, (rank+1)*32)) for rank in range(4)]
        for rank in range(4):
            primary = torch.full((128,), -1, dtype=torch.int32)
            primary[owned[rank][:8]] = torch.arange(8, dtype=torch.int32)
            layer = NS(lossless_hybrid_rank_owned_expert_ids=owned,
                lossless_hybrid_active_rank_index=rank, elastic_original_expert_map=primary,
                elastic_original_num_experts=128, w13_weight=torch.zeros(8, 2, 2),
                _get_lossless_cpu_pair_for_expert=lambda expert:(torch.full((2, 2), expert),
                                                               torch.full((2, 2), expert)))
            owner = NS(mode=2, bytes_cpu=0, bytes_remote=0)
            with patch.object(torch.Tensor, 'pin_memory', lambda value:value):
                plans = namespace['prepare'](owner, layer)
            for plan in plans:
                table = plan['expert_map']
                self.assertEqual(table.numel(), 32)
                self.assertEqual(table[rank*8:rank*8+8].tolist(), list(range(8)))
                self.assertEqual(int((table >= 0).sum()), 8)

    def test_schedule_exists_before_native_post_shrink_warmup(self):
        import os
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        source = runner.base.REPO/'vllm_ascend/worker/availability_experiment.py'
        tree = ast.parse(source.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'NPUWorker')
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                  and n.name == '_warmup_post_shrink_moe_dispatch')
        calls = []
        class Parent:
            def _warmup_post_shrink_moe_dispatch(self, ranks):
                calls.append('native_warmup')
        fake_module = NS(prepare=lambda worker:calls.append('prepare'))
        definition = ast.ClassDef(name='Probe', bases=[ast.Name(id='Parent', ctx=ast.Load())],
                                  keywords=[], body=[fn], decorator_list=[])
        module = ast.fix_missing_locations(ast.Module(body=[definition], type_ignores=[]))
        namespace = dict(Parent=Parent, os=os)
        exec(compile(module, '<early warmup schedule>', 'exec'), namespace)
        worker = namespace['Probe']();worker.rank = 12
        with patch.dict(sys.modules, {'vllm_ascend.ops.availability_graph':fake_module}):
            with patch.dict(os.environ, {'ADAFLOOR_EXPERT_AVAILABILITY_FULL_GRAPH':'1'}):
                worker._warmup_post_shrink_moe_dispatch([12, 13, 14, 15])
            self.assertEqual(calls, ['prepare', 'native_warmup'])
            calls.clear()
            with patch.dict(os.environ, {'ADAFLOOR_EXPERT_AVAILABILITY_FULL_GRAPH':'0'}):
                worker._warmup_post_shrink_moe_dispatch([12, 13, 14, 15])
            self.assertEqual(calls, ['native_warmup'])

    def test_remote_producer_payload_layout_and_replay_control(self):
        import copy
        from contextlib import nullcontext
        from types import SimpleNamespace as NS
        import torch
        source = runner.base.REPO/'vllm_ascend/worker/availability_graph_service.py'
        fn = next(n for n in ast.parse(source.read_text()).body
                  if isinstance(n, ast.FunctionDef) and n.name == '_control')
        plans = [dict(owner=12, rows=[[0, 1, 1], [0, 0, 0]]),
                 dict(owner=12, rows=[[1, 0, 0], [1, 1, 1]])]
        cache = {(layer, slot):(torch.full((1, 2, 3), 10*layer+slot, dtype=torch.float32),
                               torch.full((1, 3, 2), 100+10*layer+slot, dtype=torch.float32))
                 for layer in (0, 1) for slot in (0, 1)}
        sends = []
        replies = []
        class Graph:
            replay_count = 0
            def replay(self):self.replay_count += 1
        received = []
        def receive(message, **kwargs):
            message[0] = (dict(floor=4, plans=copy.deepcopy(plans), members=[0, 12], epoch='test_epoch') if not received else
                          dict(begin_transport_warmup=True, floor=4) if len(received) == 1 else
                          dict(begin_capture=True, floor=4))
            received.append(message[0])
        fake = NS(empty=torch.empty,
            npu=NS(synchronize=lambda:None, Stream=lambda **kw:object(), NPUGraph=Graph,
                   graph=lambda *a, **kw:nullcontext()),
            distributed=NS(recv_object_list=receive,
                send_object_list=lambda data, **kw:replies.append(data),
                isend=lambda tensor, **kw:(sends.append(tensor.clone()) or NS(wait=lambda:None))))
        namespace = dict(torch=fake, _release=lambda worker:None,
                         new_transport=lambda members, epoch:'epoch_device',
                         logger=NS(warning=lambda *args:None), json=json,
                         remember_p2p_stream=lambda *args:None,
                         join_p2p_streams=lambda *args:None)
        exec(compile(ast.Module(body=[fn], type_ignores=[]), '<remote graph producer>', 'exec'), namespace)
        worker = NS(rank=0, model_runner=NS(device='cpu'),
            _availability_snapshot_layers={layer:NS(
                w13_weight=torch.cat([cache[(layer, slot)][0] for slot in (0, 1)]),
                w2_weight=torch.cat([cache[(layer, slot)][1] for slot in (0, 1)]))
                for layer in (0, 1)})
        namespace.update(SimpleNamespace=NS, torch_npu=NS(get_npu_format=lambda value:29),
                         raw_nz=lambda owner, base, start:base[start].flatten())
        control = namespace['_control']
        control(worker, 12, -2, 4, object(), object(), cache)
        self.assertEqual(replies, [[dict(prepared=True, floor=4)],
                                  [dict(transport_ready=True, floor=4)],
                                  [dict(captured=True, floor=4)]])
        self.assertEqual(len(sends), 1+len(plans))
        self.assertTrue(torch.equal(sends[0], torch.zeros_like(sends[0])))
        for sent, plan in zip(sends[1:], plans):
            expected = torch.cat([cache[(layer, slot)][projection].flatten()
                                  for projection in (0, 1)
                                  for layer, slot, expert in plan['rows']])
            self.assertTrue(torch.equal(sent, expected))
        control(worker, 12, -3, 4, object(), object(), cache)
        self.assertEqual(worker._availability_source_graph['graph'].replay_count, 1)
        with self.assertRaises(RuntimeError):
            control(worker, 12, -3, 8, object(), object(), cache)

    def test_installer_does_not_overwrite_native_wave_adapter(self):
        tree = ast.parse((runner.base.REPO/'vllm_ascend/ops/availability_graph.py').read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'install')
        assignments = [node for node in ast.walk(fn) if isinstance(node, ast.Assign)
                       and any(isinstance(t, ast.Attribute) and t.attr == '_execute_single_wave'
                               for t in node.targets)]
        self.assertEqual(len(assignments), 1)
        self.assertEqual(ast.unparse(assignments[0].value), 'single_wave')

    def test_native_wave_adapts_explicit_remapped_id_flag(self):
        from types import SimpleNamespace
        source = runner.base.REPO/'vllm_ascend/ops/availability_graph.py'
        install = next(n for n in ast.parse(source.read_text()).body
                       if isinstance(n, ast.FunctionDef) and n.name == 'install')
        node = next(n for n in install.body
                    if isinstance(n, ast.FunctionDef) and n.name == 'single_wave')
        node.body = [n for n in node.body if not isinstance(n, ast.ImportFrom)]
        class Native:
            @staticmethod
            def _execute_single_wave(self, **kwargs):
                if 'ids_already_runtime_remapped' in kwargs:
                    raise TypeError('Native API does not accept the legacy flag')
                return kwargs
        namespace = dict(Native=Native)
        exec(compile(ast.Module(body=[node], type_ignores=[]), '<native wave adapter>', 'exec'), namespace)
        fn = namespace['single_wave']
        self.assertIsNone(fn(object(), ids_already_runtime_remapped=True, log2phy='map')['log2phy'])
        self.assertEqual(fn(object(), ids_already_runtime_remapped=False, log2phy='map')['log2phy'], 'map')

    def test_static_waves_cover_every_expert_exactly_once(self):
        source = runner.base.REPO/'vllm_ascend/ops/availability_graph.py'
        node = next(n for n in ast.parse(source.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'wave_layout')
        namespace = {}
        exec(compile(ast.Module(body=[node], type_ignores=[]), '<wave plan>', 'exec'), namespace)
        wave_layout = namespace['wave_layout']
        for floor in (4, 8, 16):
            owned = [list(range(rank*128//floor, (rank+1)*128//floor)) for rank in range(floor)]
            waves = wave_layout(owned, 8)
            flat = [e for wave in waves for row in wave for e in row]
            self.assertEqual(sorted(flat), list(range(128)))
            self.assertTrue(all(len(row) == 8 for wave in waves for row in wave))
        with self.assertRaises(ValueError):
            wave_layout([[0, 1], [1, 2]], 2)

    def test_all_arms_use_same_real_full_path(self):
        old = runner.base.ROOT
        runner.base.ROOT = runner.ROOT
        try:
            for arm in ('reference', *runner.base.ARMS):
                out, env, command = runner.launch(arm, 'correctness')
                self.assertNotEqual(out.parent, runner.EAGER_ROOT/'correctness')
                self.assertEqual(env['TASK_QUEUE_ENABLE'], '1')
                self.assertEqual(env['ROLLOUT_ENFORCE_EAGER'], 'False')
                self.assertEqual(env['VLLM_ENABLE_GRAPH_MODE'], '0')
                self.assertEqual(env['VLLM_ASCEND_ELASTIC_ACLGRAPH_DYNAMIC_DISABLE'], '0')
                self.assertIn('actor_rollout_ref.rollout.cudagraph_mode=FULL_DECODE_ONLY', command)
                self.assertIn('actor_rollout_ref.rollout.cudagraph_capture_sizes=[32]', command)
                self.assertEqual(env['VLLM_ROLLOUT_SLEEP_LEVEL'], '2')
        finally:
            runner.base.ROOT = old

    def test_frozen_inputs_equal_the_eager_experiment(self):
        manifest = json.loads((runner.ROOT/'inputs/manifest.json').read_text())
        for name, digest in manifest['files'].items():
            self.assertEqual(runner.base.digest(runner.EAGER_ROOT/'inputs'/name), digest)
            self.assertEqual(runner.base.digest(runner.ROOT/'inputs'/name), digest)


if __name__ == '__main__':
    unittest.main()
