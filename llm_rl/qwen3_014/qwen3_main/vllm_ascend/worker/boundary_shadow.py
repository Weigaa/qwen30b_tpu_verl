"""Opt-in boundary-only FULL/eager checks shared by live and dummy ranks.

Never enabled in performance runs. Every active rank executes the extra model
forward, including ranks without local requests, so MoE collectives stay paired.
"""
import hashlib
import json
import os


def _tensor_record(value):
    import torch
    if not isinstance(value, torch.Tensor):
        return None
    cpu = value.detach().cpu().contiguous()
    return dict(shape=list(value.shape), dtype=str(value.dtype), ptr=value.data_ptr(),
        head=cpu.reshape(-1)[:16].tolist(),
        sha256=hashlib.sha256(cpu.numpy().tobytes()).hexdigest())


def check_boundary(runner, hidden_states, model_kwargs, valid_rows, kind):
    if os.getenv('VLLM_ASCEND_BOUNDARY_SHADOW', '0') != '1':
        return hidden_states
    import torch
    import torch.distributed as dist
    from vllm.config import CUDAGraphMode
    from vllm.distributed import get_dp_group
    from vllm.forward_context import get_forward_context
    context = get_forward_context()
    if (context.cudagraph_runtime_mode != CUDAGraphMode.FULL or context.capturing
            or getattr(runner, '_mode1_forward_audit', None) is None):
        return hidden_states
    group = get_dp_group()
    step = int(getattr(runner, '_boundary_shadow_step', -1))
    ranks = tuple(group.ranks)
    key = (step, ranks)
    counts = getattr(runner, '_boundary_shadow_counts', {})
    count = counts.get(key, 0)
    if count >= int(os.getenv('VLLM_ASCEND_BOUNDARY_SHADOW_CHECKS', '2')):
        return hidden_states
    if not isinstance(hidden_states, torch.Tensor):
        raise RuntimeError('Boundary shadow requires non-speculative tensor hidden states')
    torch.npu.synchronize()
    saved = hidden_states.clone()
    old_mode = context.cudagraph_runtime_mode
    try:
        context.cudagraph_runtime_mode = CUDAGraphMode.NONE
        reference = runner.model(**model_kwargs)
        torch.npu.synchronize()
        n = min(int(valid_rows), saved.shape[0])
        if n:
            graph_logits = runner.model.compute_logits(saved[:n])
            reference_logits = runner.model.compute_logits(reference[:n])
            graph_ids = graph_logits.argmax(-1)
            reference_ids = reference_logits.argmax(-1)
            mismatch_count = int((graph_ids != reference_ids).sum().item())
            max_abs = float((saved[:n].float()-reference[:n].float()).abs().max().item())
            finite = torch.isfinite(graph_logits)
            reference_finite = torch.isfinite(reference_logits)
            masks_equal = torch.equal(finite, reference_finite)
            invalid_logits = (not bool(finite.any().item()) or
                bool(torch.isnan(graph_logits).any().item()) or
                bool(torch.isnan(reference_logits).any().item()))
            # Padded vocabulary entries are -inf on both paths. Subtracting
            # those entries would produce NaN, not a model-logit mismatch.
            delta = torch.where(finite & reference_finite,
                (graph_logits.float()-reference_logits.float()).abs(), 0.)
            logits_max_abs = float(delta.max().item())
            failed = (mismatch_count > 0 or invalid_logits or not masks_equal or
                not torch.allclose(saved[:n],reference[:n],rtol=.02,atol=.02))
            ids_a,ids_b = graph_ids.cpu().tolist(),reference_ids.cpu().tolist()
        else:
            mismatch_count,max_abs,logits_max_abs,failed,ids_a,ids_b = 0,0.,0.,False,[],[]
        evidence = torch.tensor([float(failed), max_abs, logits_max_abs],dtype=torch.float64)
        if len(ranks)>1:
            dist.all_reduce(evidence,op=dist.ReduceOp.MAX,group=group.cpu_group)
        experts=[]
        for name,module in runner.model.named_modules():
            if hasattr(module,'w13_weight') and hasattr(module,'expert_map'):
                experts.append(dict(name=name,expert_map=_tensor_record(module.expert_map),
                    active_mask=_tensor_record(getattr(module,'active_expert_mask',None)),
                    log2phy=_tensor_record(getattr(module,'log2phy',None))))
        attention={}
        for name,metadata in (context.attn_metadata or {}).items():
            attention[name]={field:_tensor_record(getattr(metadata,field,None))
                for field in ('seq_lens','slot_mapping','block_table')}
            # One full KV table plus all expert maps is sufficient for a
            # boundary snapshot without serializing the entire layer stack.
            break
        row=dict(step=step,rank=dist.get_rank(),active_ranks=list(ranks),check=count+1,
            kind=kind,valid_rows=n,mismatch_count=mismatch_count,
            global_failed=bool(evidence[0].item()),hidden_max_abs=float(evidence[1].item()),
            logit_max_abs=float(evidence[2].item()),graph_ids=ids_a,reference_ids=ids_b,
            request_ids=list(getattr(runner.input_batch,'req_ids',[]))[:n],
            input_ids=_tensor_record(model_kwargs.get('input_ids')),
            positions=_tensor_record(model_kwargs.get('positions')),
            graph_wrapper_identity=id(runner.model),group_identity=getattr(group,'unique_name',None),
            expert_layers=experts,attention=attention)
        print('MAIN_MOE_BOUNDARY_SHADOW '+json.dumps(row),flush=True)
        if evidence[0].item():
            raise RuntimeError('Main MoE FULL/eager boundary shadow mismatch')
    finally:
        context.cudagraph_runtime_mode = old_mode
    counts[key]=count+1
    runner._boundary_shadow_counts=counts
    return saved
