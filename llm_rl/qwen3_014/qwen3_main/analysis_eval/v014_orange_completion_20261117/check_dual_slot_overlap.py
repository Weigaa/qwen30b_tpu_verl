"""One-NPU NZ disjoint-writer correctness probe, not a performance result."""
import torch
import torch_npu


def alias(base,start,rows):
    view=base[start:start+rows]
    target=torch_npu.npu_format_cast(torch.empty(tuple(view.shape),device=base.device,dtype=base.dtype),29)
    torch_npu.npu_change_data_ptr(target,base,view.storage_offset())
    return target


def main():
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=True
    source=torch.arange(1,17,dtype=torch.bfloat16).view(16,1,1).expand(16,1536,2048).clone()
    cpu=source[8:10].pin_memory()
    local=source[:8].npu();remote=source[10:].npu()
    compute=torch.npu.current_stream();prefetch=torch.npu.Stream();cpu_stream=torch.npu.Stream()
    for repaired in (False,True):
        errors=[]
        for repeat in range(3):
            base=torch_npu.npu_format_cast(torch.zeros(128,1536,2048,device='npu',dtype=torch.bfloat16),29)
            cpu_target=alias(base,8,2)
            local_target=alias(base,0,8) if repaired else base[:8]
            remote_target=alias(base,10,6) if repaired else base[10:16]
            prefetch.wait_stream(compute);cpu_stream.wait_stream(compute)
            with torch.npu.stream(prefetch):local_target.copy_(local,non_blocking=True)
            with torch.npu.stream(cpu_stream):cpu_target.copy_(cpu.to('npu',non_blocking=True),non_blocking=True)
            with torch.npu.stream(prefetch):remote_target.copy_(remote,non_blocking=True)
            compute.wait_stream(prefetch);compute.wait_stream(cpu_stream)
            actual=base[:16].cpu()
            errors.append(int((actual!=source).sum().item()))
            print('all_zero_offset_aliases',repaired,'repeat',repeat,'mismatched_values',errors[-1],
                  'heads',actual[:,0,0].float().tolist(),flush=True)
            del base,cpu_target,local_target,remote_target,actual
            torch.npu.empty_cache()
        print('RESULT',repaired,errors,flush=True)


if __name__=='__main__':main()
