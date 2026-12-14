"""CPU-only protocol/parser tests. Synthetic records are not experiment results."""
import ast
import hashlib
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_availability as runner


class AvailabilityTests(unittest.TestCase):
    def test_dual_source_dispatch_follows_grouped_runtime_slot_order(self):
        from types import SimpleNamespace as NS
        from typing import Any,Optional
        import torch
        source=(runner.REPO/'vllm_ascend/ops/availability_experiment.py').read_text();tree=ast.parse(source)
        manager=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Mode3DoubleBufferManager')
        fn=next(n for n in manager.body if isinstance(n,ast.FunctionDef) and n.name=='_get_cached_dispatch_remap')
        build=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_build_dispatch_log2phy_tensor')
        orders=[[0,2,1,3],[4,6,5,7]]
        def gather(output,local,group):output[:]=orders
        torch_mock=NS(**{key:getattr(torch,key) for key in ('full','int32','long','tensor','arange','device','Tensor')},
                      distributed=NS(all_gather_object=gather))
        namespace=dict(torch=torch_mock,Any=Any,Optional=Optional,
            _hybrid_dispatch_topology_signature=lambda layer:('synthetic',),
            _mode5_group_cpu_remote_slot_order=lambda:True)
        exec(compile(ast.Module(body=[build,fn],type_ignores=[]),'<synthetic dual slot routing>','exec'),namespace)
        layer=NS(elastic_execution_mode=5,layer_idx=0,elastic_original_num_experts=8,
            lossless_hybrid_rank_owned_expert_ids=[[0,1,2,3],[4,5,6,7]],
            lossless_hybrid_active_ranks=[8,9],ep_group=NS(cpu_group=object()))
        owner=NS(_dispatch_remap_cache={},_ordered_mode3_slot_expert_ids=lambda layer:orders[0])
        dispatch,count,*_=namespace[fn.name](owner,layer,torch.device('cpu'))
        self.assertEqual(count,8)
        self.assertEqual(dispatch[orders[0]].tolist(),list(range(4)))
        self.assertEqual(dispatch[orders[1]].tolist(),list(range(4,8)))

    def test_port_generator_reproduces_tested_algorithms_without_touching_repository(self):
        import contextlib
        import importlib.util
        import io
        import shutil
        script=Path(__file__).resolve().parent/'port_availability.py'
        spec=importlib.util.spec_from_file_location('availability_port_regression',script)
        port=importlib.util.module_from_spec(spec);spec.loader.exec_module(port)
        with tempfile.TemporaryDirectory(prefix='availability_port_reproduction_') as folder:
            root=Path(folder)
            for name in ('vllm_ascend/ops/fused_moe_legacy.py','vllm_ascend/worker/worker_v1.py'):
                target=root/name;target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(runner.REPO/name,target)
            port.REPO=root;port.HERE=root/'analysis_eval';port.HERE.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):port.generate()
            for name in ('vllm_ascend/ops/availability_experiment.py',
                         'vllm_ascend/worker/availability_algorithms.py'):
                self.assertEqual(ast.dump(ast.parse((runner.REPO/name).read_text()),include_attributes=False),
                                 ast.dump(ast.parse((root/name).read_text()),include_attributes=False),name)

    def test_hybrid_export_uses_layer_shadow_not_reused_cross_layer_scratch(self):
        from types import SimpleNamespace as NS
        from typing import Optional
        import torch
        source=(runner.REPO/'vllm_ascend/ops/availability_experiment.py').read_text()
        cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='AscendFusedMoE')
        fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='export_lossless_expert_cpu_weights')
        namespace=dict(torch=torch,Optional=Optional)
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'<synthetic hybrid export>','exec'),namespace)
        for mode in (2,3,5):
            correct={4:(torch.tensor([4]),torch.tensor([40])),5:(torch.tensor([5]),torch.tensor([50]))}
            owner=NS(elastic_moe_mode='lossless',elastic_execution_mode=mode,
                lossless_hybrid_active=True,_get_lossless_cpu_pair_for_expert=lambda key:correct[key],
                runtime_w13_buffer=torch.tensor([-999]),runtime_w2_buffer=torch.tensor([-999]))
            result=namespace[fn.name](owner,[4,5])
            self.assertEqual(set(result),{4,5})
            self.assertIs(result[4][0],correct[4][0])

    def test_checkpoint_reload_invalidates_cpu_shadow_but_not_plain_graph_retirement(self):
        from types import SimpleNamespace as NS
        from typing import Optional
        import torch
        source=(runner.REPO/'vllm_ascend/ops/availability_experiment.py').read_text()
        cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef)
                 and n.name=='AscendUnquantizedFusedMoEMethod')
        fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef)
                and n.name=='invalidate_lossless_runtime_state_for_reload')
        namespace=dict(torch=torch,Optional=Optional)
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'<synthetic reload invalidation>','exec'),namespace)
        cleared=[]
        layer=NS(elastic_moe_mode='lossless',layer_idx=0,
                 _clear_lossless_cpu_shadow_state=lambda **kw:cleared.append(kw))
        method=namespace[fn.name]
        method(layer,reason='restore_full_world')
        self.assertEqual(cleared,[])
        method(layer,reason='Qwen3MoeModel.load_weights')
        self.assertEqual(cleared,[dict(drop_buffers=True)])

    def test_materialization_audit_allows_topology_setup_outside_forward(self):
        import importlib.util
        import logging
        import os
        path=runner.REPO/'vllm_ascend/ops/availability_instrumentation.py'
        spec=importlib.util.spec_from_file_location('synthetic_availability_instrumentation',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        quant=type('Quant',(),{name:(lambda *a,**kw:None) for name in (
            '_execute_mode2_single_dispatch_hybrid','_execute_mode3_single_dispatch_hybrid',
            '_execute_mode3_fused_experts_hybrid','_execute_mode3_single_rank_allgather_hybrid')})
        layer=type('Layer',(),{'materialize_hybrid_resident_experts':lambda self,*a:42})
        def no_context():raise AssertionError('Forward context is not set')
        with patch.dict(os.environ,VLLM_ROLLOUT_WEIGHT_VALUE_AUDIT='0'):
            module.install(dict(logger=logging.getLogger('synthetic_materialize'),
                AscendUnquantizedFusedMoEMethod=quant,AscendFusedMoE=layer,
                Mode3DoubleBufferManager=type('Manager',(),{'bind_current_layer':lambda *a:None}),
                get_forward_context=no_context))
        self.assertEqual(layer().materialize_hybrid_resident_experts([1,2]),42)

    def test_wave_builders_keep_logical_ids_until_explicit_remap(self):
        source=(runner.REPO/'vllm_ascend/ops/availability_experiment.py').read_text()
        cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef)
                 and n.name=='AscendUnquantizedFusedMoEMethod')
        fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='apply')
        wave_calls=[]
        for node in ast.walk(fn):
            if not (isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)
                    and node.func.attr=='_execute_single_wave'):continue
            keywords={k.arg:k.value for k in node.keywords}
            if ast.unparse(keywords['logical_topk_ids']) in ('wave_ids','group_ids'):
                wave_calls.append(node)
                self.assertIs(keywords['ids_already_runtime_remapped'].value,False)
        self.assertEqual(len(wave_calls),3)
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef)
                    and n.name=='_execute_mode2_single_dispatch_hybrid')
        assigned=next(n.value for n in ast.walk(method) if isinstance(n,ast.Assign)
                      and any(isinstance(t,ast.Name) and t.id=='dispatch_topk_ids' for t in n.targets))
        self.assertEqual(ast.unparse(assigned),'dispatch_log2phy[logical_topk_ids]')

    def test_ported_worker_calls_match_inherited_keyword_apis(self):
        methods={};ported=[]
        for tag,path,name in (
            ('native','vllm_ascend/worker/worker_v1.py','NPUWorker'),
            ('ported','vllm_ascend/worker/availability_algorithms.py','AvailabilityAlgorithms'),
            ('wrapper','vllm_ascend/worker/availability_experiment.py','NPUWorker')):
            cls=next(n for n in ast.parse((runner.REPO/path).read_text()).body
                     if isinstance(n,ast.ClassDef) and n.name==name)
            for fn in cls.body:
                if isinstance(fn,(ast.FunctionDef,ast.AsyncFunctionDef)):
                    methods[fn.name]=fn
                    if tag=='ported':ported.append(fn)
        for fn in ported:
            for node in ast.walk(fn):
                if not (isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)
                        and isinstance(node.func.value,ast.Name) and node.func.value.id=='self'
                        and node.func.attr in methods):continue
                args=methods[node.func.attr].args
                if args.kwarg is not None:continue
                allowed={a.arg for a in args.posonlyargs+args.args+args.kwonlyargs}
                extra={k.arg for k in node.keywords if k.arg is not None}-allowed
                self.assertFalse(extra,(fn.name,node.lineno,node.func.attr,extra))
        self.assertIn('_iter_lossless_hybrid_import_chunks', {fn.name for fn in ported})
        self.assertIn('_export_lossless_expert_cpu_weight_batch', {fn.name for fn in ported})

    def test_resident_routes_physical_ids_once_after_nonidentity_shrink(self):
        from contextlib import nullcontext
        from types import SimpleNamespace as NS
        from typing import Any,Callable,Optional
        import torch
        source=(runner.REPO/'vllm_ascend/ops/availability_experiment.py').read_text()
        cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef)
                 and n.name=='AscendUnquantizedFusedMoEMethod')
        methods=[n for n in cls.body if isinstance(n,ast.FunctionDef)
                 and n.name in ('apply','_execute_single_wave')]
        logical=torch.tensor([[0,1],[2,3]],dtype=torch.int32)
        permutation=torch.tensor([2,0,3,1],dtype=torch.int32)
        comm=type('MC2CommImpl',(),{
            'fused_experts':lambda self,**kw:kw['topk_ids'].clone()})()
        context=NS(moe_comm_method=comm)
        namespace=dict(torch=torch,Any=Any,Callable=Callable,Optional=Optional,
            nullcontext=nullcontext,get_forward_context=lambda:context,
            _env_flag=lambda *a:False,
            select_experts=lambda **kw:(torch.ones(2,2),logical.clone(),torch.arange(4)),
            moe_stats=NS(record_pattern=lambda **kw:None))
        exec(compile(ast.Module(body=methods,type_ignores=[]),'<synthetic shrink route>','exec'),namespace)
        quant=type('Quant',(),{name:namespace[name] for name in ('apply','_execute_single_wave')})()
        quant.use_aclgraph=False;quant.dynamic_eplb=False
        layer=NS(elastic_execution_mode=1,layer_idx=0,expert_map=torch.arange(4),
                 moe_parallel_config=NS(ep_size=8),
                 runtime_w13_weight=torch.ones(2,2,2),
                 runtime_w2_weight=torch.ones(2,2,2))
        actual=quant.apply(layer=layer,x=torch.ones(2,2),router_logits=torch.ones(2,4),
            top_k=2,renormalize=True,global_num_experts=4,log2phy=permutation)
        self.assertTrue(torch.equal(actual,permutation[logical]),(actual,permutation[logical]))

    def test_formatted_weight_reload_rebinds_prefix_not_stale_storage(self):
        from types import SimpleNamespace as NS
        import torch
        source=(runner.REPO/'vllm_ascend/ops/availability_experiment.py').read_text()
        cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='AscendFusedMoE')
        fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='set_lossless_runtime_prefix_views')
        namespace={}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'<synthetic weight views>','exec'),namespace)
        module=NS(elastic_moe_mode='lossless',active_local_num_experts=8,
                  _get_allowed_lossless_active_local_expert_counts=lambda:{8,16,32},
                  loaded_weight_capacity=32,layer_idx=0,
                  w13_weight=torch.nn.Parameter(torch.ones(32,4,4)),
                  w2_weight=torch.nn.Parameter(torch.ones(32,4,4)))
        bind=namespace[fn.name]
        bind(module)
        old=module.runtime_w13_weight.data_ptr()
        module.w13_weight.data=module.w13_weight.data.clone()
        module.w2_weight.data=module.w2_weight.data.clone()
        self.assertNotEqual(module.w13_weight.data_ptr(),old)
        bind(module)
        self.assertEqual(module.runtime_w13_weight.data_ptr(),module.w13_weight.data_ptr())
        self.assertIsNone(module.runtime_w13_buffer)
        cast=source.index('_log_reload_diag("after_weight_format_cast")')
        self.assertIn('layer.set_lossless_runtime_prefix_views()',source[cast-600:cast])

    def test_native_sleep_preserves_unregistered_semantic_tables_not_weights(self):
        from types import SimpleNamespace as NS
        import torch
        source=(runner.REPO/'vllm_ascend/worker/availability_experiment.py').read_text()
        cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='NPUWorker')
        functions=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in
                   ('_save_availability_semantic_tensors','_restore_availability_semantic_tensors')]
        namespace={'torch':torch}
        exec(compile(ast.Module(body=functions,type_ignores=[]),'<synthetic sleep tables>','exec'),namespace)
        module=NS(elastic_execution_mode=1,
                  loaded_expert_map=torch.arange(8,dtype=torch.int32),
                  log2phy=torch.arange(128,dtype=torch.int32),
                  w13_weight=torch.ones(8,4,4),runtime_w13_buffer=torch.ones(8,4,4))
        model=NS(modules=lambda:[module])
        worker=NS(model_runner=NS(model=model),_availability_event=lambda *a,**kw:None)
        address=module.loaded_expert_map.data_ptr()
        alias=module.loaded_expert_map.view(2,4)
        count=namespace['_save_availability_semantic_tensors'](worker)
        self.assertEqual(count,2)
        self.assertEqual({row[1] for row in worker._availability_sleep_semantic_tensors},
                         {'loaded_expert_map','log2phy'})
        module.loaded_expert_map.zero_();module.log2phy.zero_()
        namespace['_restore_availability_semantic_tensors'](worker)
        self.assertEqual(module.loaded_expert_map.data_ptr(),address)
        self.assertEqual(alias.tolist(),[[0,1,2,3],[4,5,6,7]])
        self.assertEqual(module.log2phy.tolist(),list(range(128)))
        self.assertEqual(worker._availability_sleep_semantic_tensors,[])
        namespace['_restore_availability_semantic_tensors'](worker)

    def test_full_restore_supersedes_sleeping_floor_snapshot(self):
        source=(runner.REPO/'vllm_ascend/worker/availability_experiment.py').read_text()
        body=source.split('    def restore_elastic_parallel_groups(self):',1)[1].split('    def sleep(',1)[0]
        rebuilt=body.index('result=super().restore_elastic_parallel_groups()')
        retired=body.index('self._availability_sleep_semantic_tensors=[]')
        self.assertGreater(retired,rebuilt)
        self.assertIn('if result:',body[rebuilt:retired])
        self.assertIn('semantic_snapshots_superseded_by_full_restore',body)
        self.assertIn("self._discard_superseded_native_topology_snapshots()",body)
        self.assertIn("native_topology_snapshots_superseded",body)

    def test_superseded_native_map_does_not_discard_other_model_buffers(self):
        from types import SimpleNamespace as NS
        source=(runner.REPO/'vllm_ascend/worker/availability_experiment.py').read_text()
        cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='NPUWorker')
        fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef)
                and n.name=='_discard_superseded_native_topology_snapshots')
        namespace={};exec(compile(ast.Module(body=[fn],type_ignores=[]),'<synthetic saved topology>','exec'),namespace)
        sentinel=object()
        worker=NS(_sleep_saved_buffers={'layers.0.experts._expert_map':sentinel,
            'layers.0.experts.log2phy':sentinel,'layers.0.attn.rotary_emb.inv_freq':sentinel,
            'other_buffer':sentinel})
        removed=namespace[fn.name](worker)
        self.assertEqual(set(removed),{'layers.0.experts._expert_map','layers.0.experts.log2phy'})
        self.assertEqual(set(worker._sleep_saved_buffers),{'layers.0.attn.rotary_emb.inv_freq','other_buffer'})
        self.assertTrue(all(v is sentinel for v in worker._sleep_saved_buffers.values()))

    def test_cann_cache_directories_exist_before_ray_workers_start(self):
        with tempfile.TemporaryDirectory(prefix='availability_cache_test_') as root:
            env={key:str(Path(root)/key.lower()/"nested") for key in
                 ('XDG_CACHE_HOME','TORCHAIR_CACHE_HOME','TRITON_CACHE_DIR',
                  'ASCEND_CACHE_PATH','ASCEND_WORK_PATH','RAY_TMPDIR')}
            runner.prepare_runtime_directories(env)
            runner.prepare_runtime_directories(env)
            self.assertTrue(all(Path(path).is_dir() for path in env.values()))
            runner.prepare_runtime_directories({})

    def test_weight_audit_parser_accepts_only_first_complete_dictionary(self):
        row=runner.literal_report_prefix("{'failed': 0, 'checked': 24, 'details': []}(WorkerDict pid=1)")
        self.assertEqual(row,dict(failed=0,checked=24,details=[]))
        with self.assertRaises((ValueError,SyntaxError,runner.tokenize.TokenError)):
            runner.literal_report_prefix("{'failed': 0")

    def test_native_unmapped_prefix_restore_does_not_write_parameters(self):
        from types import SimpleNamespace as NS
        source=(runner.REPO/'vllm_ascend/ops/availability_experiment.py').read_text()
        cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='AscendFusedMoE')
        fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_restore_stashed_lossless_primary_prefix')
        namespace={};exec(compile(ast.Module(body=[fn],type_ignores=[]),'<synthetic prefix restore>','exec'),namespace)
        sentinel=object()
        module=NS(_availability_native_sleep_unmapped=True,
            lossless_saved_primary_prefix_w13=sentinel,lossless_saved_primary_prefix_w2=sentinel,
            expert_map=sentinel,active_expert_mask=sentinel)
        namespace[fn.name](module)
        self.assertIsNone(module.lossless_saved_primary_prefix_w13)
        self.assertIs(module.expert_map,sentinel)
        self.assertIs(module.active_expert_mask,sentinel)

    def test_only_globally_agreed_leader_stops_live_remote_services(self):
        from types import SimpleNamespace as NS
        source=(runner.REPO/'vllm_ascend/worker/availability_experiment.py').read_text()
        cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='NPUWorker')
        fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_send_mode4_remote_cache_stop_sentinels')
        states=[dict(rank=r,active=list(range(8,16)) if r<8 else list(range(12,16)),serving=r<12)
                for r in range(16)]
        sent=[]
        distributed=NS(all_gather_object=lambda output,local,group:output.__setitem__(slice(None),states),
            isend=lambda payload,dst,group,tag:(sent.append(dst) or NS(wait=lambda:None)))
        namespace=dict(torch=NS(distributed=distributed,zeros=lambda *a,**kw:object(),int64='int64'),
            envs_ascend=NS(VLLM_ASCEND_ELASTIC_EXECUTION_MODE=4))
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'<synthetic service shutdown>','exec'),namespace)
        world=NS(world_size=16,cpu_group=object())
        namespace[fn.name](NS(rank=8,_elastic_current_active_ranks=list(range(8,16))),world)
        self.assertEqual(sent,[])
        namespace[fn.name](NS(rank=12,_elastic_current_active_ranks=list(range(12,16))),world)
        self.assertEqual(sent,list(range(12)))

    def test_all_arms_share_execution_work_capacity_and_native_sleep(self):
        for name in ('reference',*runner.ARMS):
            out,env,cmd=runner.launch_config(name,'correctness')
            self.assertEqual(env['TASK_QUEUE_ENABLE'],'2')
            self.assertEqual(env['ACTOR_USE_KL_LOSS'],'False')
            self.assertEqual(env['VERL_HCCL_IF_BASE_PORT_START'],'12000')
            self.assertEqual(env['ROLLOUT_ENFORCE_EAGER'],'True')
            self.assertEqual(env['VLLM_ROLLOUT_SLEEP_LEVEL'],'2')
            self.assertEqual(env['VLLM_ROLLOUT_NATIVE_SLEEP_GRAPH_KV_FIRST'],'1')
            self.assertEqual(env['VLLM_ROLLOUT_MANUAL_FREE_CACHE_ENGINE'],'0')
            self.assertEqual(env['VERL_ELASTIC_TAIL_VALIDATE_LEVEL_TOKENS'],'8,16,32')
            self.assertEqual(env['VLLM_ASCEND_MODE1_ADAPTIVE_KV_RESIZE'],'0')
            self.assertIn('++actor_rollout_ref.rollout.engine_kwargs.vllm.num_gpu_blocks_override=1040',cmd)
            self.assertIn('actor_rollout_ref.rollout.ignore_eos=True',cmd)
        self.assertEqual(sum(32*(256 if r<8 else 512 if r<12 else 1024) for r in range(16)),262144)
        self.assertEqual(Counter(n for order in runner.ORDERS for n in order),Counter({n:3 for n in runner.ARMS}))

    def test_algorithm_sources_have_no_silent_mode3_fallback_and_clone_snapshots(self):
        moe=(runner.REPO/'vllm_ascend/ops/availability_experiment.py').read_text()
        worker=(runner.REPO/'vllm_ascend/worker/availability_algorithms.py').read_text()
        self.assertIn('Availability study forbids mode3 fallback',moe)
        self.assertIn('w13_weight=module.w13_weight[:rows].clone(memory_format=torch.contiguous_format)',worker)
        self.assertIn('w2_weight=module.w2_weight[:rows].clone(memory_format=torch.contiguous_format)',worker)
        self.assertIn('layers=self._availability_snapshot_layers',worker)
        self.assertIn('self._availability_snapshot_ready.set()',worker)
        self.assertNotIn('from vllm.utils import STR_DTYPE',worker)
        ast.parse(moe);ast.parse(worker)

    def test_raw_length_and_token_digests_not_eos_mask_define_work(self):
        with tempfile.TemporaryDirectory(prefix='synthetic_availability_') as directory:
            root=Path(directory);out=root/'reference'
            (root/'inputs').mkdir()
            inputs=[dict(prompt_token_hash=f'p{i}',rank=i//2) for i in range(32)]
            (root/'inputs/prompts.json').write_text(json.dumps(inputs))
            (out/'epoch_001/logs').mkdir(parents=True)
            (out/'epoch_001/rollout_data').mkdir()
            (out/'exit.json').write_text(json.dumps(dict(exit_code=0)))
            lines=['vLLM 0.14.1']
            for rank in range(16):
                lines.append('EXPERT_AVAILABILITY_EVENT '+json.dumps(dict(
                    rank=rank,physical_npu=rank,event='device_identity')))
            for step in (1,2):
                end=datetime(2026,11,18,12,0,step*10)
                rows=[]
                for rank in range(16):
                    for stage_name in ('after_loader','after_process_weights'):
                        lines.append('MOE_WEIGHT_VALUE_AUDIT '+repr(dict(
                            ep_rank=rank,stage=stage_name,checked=24,failed=0)))
                    lines.append('MODE1_STEP_RUNTIME_AUDIT '+json.dumps(dict(
                        rank=rank,step=step,complete=True,eager_iterations=32,kv_tokens=133120,preemptions=0)))
                    for i in range(rank*2,rank*2+2):
                        for _ in range(16):rows.append(dict(rollout_rank=rank,rollout_prompt_hash=f'p{i}',
                            vllm_raw_response_len=8 if rank<8 else 16 if rank<12 else 32,
                            vllm_finish_reason='length',
                            vllm_raw_response_token_ids=[_+1]*(8 if rank<8 else 16 if rank<12 else 32),
                            vllm_raw_response_sha256=hashlib.sha256(json.dumps(
                                [_+1]*(8 if rank<8 else 16 if rank<12 else 32),separators=(',',':')).encode()).hexdigest(),
                            response_mask_length=1))
                lines.append(end.strftime('%Y-%m-%d %H:%M:%S,000')+' => rollout_output_time_s: 5.000000(TaskRunner pid=1)')
                (out/f'epoch_001/rollout_data/{step}.jsonl').write_text('\n'.join(map(json.dumps,rows)))
            (out/'epoch_001/logs/synthetic.txt').write_text('\n'.join(lines))
            with patch.object(runner,'ROOT',root):result=runner.analyze(out,'reference','correctness')
            self.assertEqual(result['response_tokens'],16384)
            self.assertEqual(result['rollout_s'],10.)
            self.assertEqual(result['occupied_rank_s'],160.)
            self.assertEqual(result['Q'],1638.4)
            self.assertEqual(len(result['token_hashes']),512)
            log=out/'epoch_001/logs/synthetic.txt'
            original=log.read_text()
            for replacement in ('"eager_iterations": 0',
                                '"eager_iterations": 32, "full_iterations": 1'):
                log.write_text(original.replace('"eager_iterations": 32',replacement))
                with patch.object(runner,'ROOT',root),self.assertRaisesRegex(RuntimeError,'Wrong execution path'):
                    runner.analyze(out,'reference','correctness')
            log.write_text(original)
            data=out/'epoch_001/rollout_data/2.jsonl'
            records=[json.loads(s) for s in data.read_text().splitlines()]
            raw=records[1]['vllm_raw_response_token_ids']
            raw[0]+=100
            records[1]['vllm_raw_response_sha256']=hashlib.sha256(json.dumps(
                raw,separators=(',',':')).encode()).hexdigest()
            data.write_text('\n'.join(map(json.dumps,records)))
            with patch.object(runner,'ROOT',root),self.assertRaisesRegex(RuntimeError,'across native-sleep wake'):
                runner.analyze(out,'reference','correctness')


if __name__=='__main__':unittest.main()
