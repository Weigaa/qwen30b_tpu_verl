"""CPU-mocked constructor compatibility only, not NPU correctness evidence."""
from contextlib import ExitStack
import os
from types import SimpleNamespace as NS
from unittest.mock import patch

os.environ.update(ADAFLOOR_EXPERT_AVAILABILITY_STUDY='1',
    VLLM_ASCEND_FUSED_MOE_BACKEND='legacy',VLLM_ASCEND_ENABLE_ELASTIC_PARALLEL_SHRINK='1',
    VLLM_ASCEND_ELASTIC_MIN_COMPUTE_GROUP_SIZE='4',
    VLLM_MOE_PATTERN_STATS='0',VLLM_MOE_STATS_TIMING='0')
import torch
from vllm.model_executor.custom_op import CustomOp
import vllm_ascend.ops.availability_experiment as m


def check():
    cfg=NS(model_config=NS(hf_config=NS(model_type='qwen3_moe'),max_model_len=17408),
        scheduler_config=NS(max_num_seqs=32),parallel_config=NS(),
        compilation_config=NS(static_forward_context={}))
    group=NS(world_size=16,rank_in_group=0,device_group=None)
    pc=NS(tp_size=1,tp_rank=0,dp_size=16,dp_rank=0,ep_size=16,ep_rank=0,pcp_size=1,
          pcp_rank=0,use_ep=True,sp_size=1)
    ascend=NS(dynamic_eplb=False,elastic_moe_mode='lossless',expert_map_path='',
        init_redundancy_expert=0,enable_shared_expert_dp=False)
    with ExitStack() as stack:
        replacements=[(m,'get_current_vllm_config',lambda:cfg),(m,'get_ascend_config',lambda:ascend),
            (m,'get_ep_group',lambda:group),(m,'get_dp_group',lambda:group),
            (m,'get_tp_group',lambda:NS(world_size=1,device_group=None)),
            (m,'get_mc2_group',lambda:group),(m,'setup_moe_comm_method',lambda c:None),
            (m,'get_tensor_model_parallel_world_size',lambda:1),
            (m,'get_rm_router_logits_state',lambda *a:False),(m,'get_all_reduce_merge_state',lambda *a:False),
            (torch.Tensor,'npu',lambda self,*a,**kw:self),
            (torch.distributed,'get_rank',lambda *a,**k:0),
            (m.FusedMoEParallelConfig,'make',lambda **kw:pc)]
        replacements.append((CustomOp,'dispatch_forward',lambda self:self.forward_native))
        for obj,name,value in replacements:stack.enter_context(patch.object(obj,name,value))
        stack.enter_context(patch.object(m.torch_npu,'npu_format_cast',lambda tensor,*a,**kw:tensor))
        stack.enter_context(patch.object(m.torch_npu,'get_npu_format',lambda tensor:0))
        stack.enter_context(patch.object(torch.npu,'empty_cache',lambda:None))
        stack.enter_context(patch.object(torch.npu,'synchronize',lambda:None))
        pmap=torch.full((128,),-1,dtype=torch.int32);pmap[:8]=torch.arange(8,dtype=torch.int32)
        stack.enter_context(patch.object(m,'determine_expert_map',
            lambda *a,**kw:(8,pmap.clone(),torch.arange(128,dtype=torch.int32))))
        for mode in range(1,6):
            with patch.dict(os.environ,VLLM_ASCEND_ELASTIC_EXECUTION_MODE=str(mode)):
                module=m.AscendFusedMoE(num_experts=128,top_k=8,hidden_size=32,intermediate_size=64,
                    params_dtype=torch.bfloat16,prefix=f'model.layers.{mode}.mlp.experts',layer_idx=mode)
                assert module.w13_weight.device.type=='cpu'
                assert module.w2_weight.device.type=='cpu'
                print('CPU-mocked v0.14 constructor passed',mode,tuple(module.w13_weight.shape),flush=True)
                module.quant_method.process_weights_after_loading(module)
                print('CPU-mocked weight-processing API passed',mode,flush=True)


if __name__=='__main__':check()
