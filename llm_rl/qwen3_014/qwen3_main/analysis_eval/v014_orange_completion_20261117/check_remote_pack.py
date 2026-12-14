"""One-device exact subset-packing probe for remote expert snapshots."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS

import torch
import torch.nn as nn
import torch_npu


def main():
    torch.npu.set_device(0);torch.npu.config.allow_internal_format=True
    path=Path(__file__).resolve().parents[2]/'vllm_ascend/worker/availability_algorithms.py'
    fn=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)
            and n.name=='_mode4_pack_remote_request_rows_to_flat_payload')
    namespace=dict(torch=torch,nn=nn)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),namespace)
    first=torch.arange(8,dtype=torch.bfloat16).view(8,1,1).expand(8,1536,2048).clone()
    second=torch.arange(8,dtype=torch.bfloat16).view(8,1,1).expand(8,2048,768).clone()+100
    layers={0:NS(w13_weight=torch_npu.npu_format_cast(first.npu(),29),
                 w2_weight=torch_npu.npu_format_cast(second.npu(),29))}
    cache={(0,i):(layers[0].w13_weight[i:i+1].contiguous(),layers[0].w2_weight[i:i+1].contiguous())
           for i in range(8)}
    for ids in ([0,1,2,3,6,7],[2,3,4,5,6,7],[1,3,5,7],[0,1,2,3,4,5,6,7]):
        a=torch.empty((len(ids),1536,2048),dtype=torch.bfloat16,device='npu')
        b=torch.empty((len(ids),2048,768),dtype=torch.bfloat16,device='npu')
        namespace[fn.name](a,b,[(0,i,i) for i in ids],layers,cache)
        torch.npu.synchronize()
        print('requested',ids,'correct',torch.equal(a.cpu(),first[ids]) and torch.equal(b.cpu(),second[ids]),
              'heads',a.cpu()[:,0,0].float().tolist(),flush=True)


if __name__=='__main__':main()
