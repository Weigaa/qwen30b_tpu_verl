"""Exact NZ subrange views for the opt-in expert-availability experiment."""
import torch
import torch_npu


def storage_alias(owner,base,start,rows,kind):
    cache=getattr(owner,'_availability_cpu_copy_aliases',None)
    if cache is None:cache=owner._availability_cpu_copy_aliases={}
    key=(kind,base.data_ptr(),int(start),int(rows),tuple(base.shape))
    result=cache.get(key)
    if result is None:
        view=base[start:start+rows]
        result=torch.empty(tuple(view.shape),device=base.device,dtype=base.dtype)
        result=torch_npu.npu_format_cast(result,torch_npu.get_npu_format(base))
        torch_npu.npu_change_data_ptr(result,base,view.storage_offset())
        cache[key]=result
    return result


def copy_formatted_run(owner,dst,dst_start,src,src_start,rows,*,async_copy):
    target=storage_alias(owner,dst,dst_start,rows,'target')
    if src.device.type=='npu' and torch_npu.get_npu_format(src)==29:
        source=storage_alias(owner,src,src_start,rows,'source')
    else:
        source=src[src_start:src_start+rows].to(device=dst.device,non_blocking=async_copy)
    target.copy_(source,non_blocking=async_copy)
