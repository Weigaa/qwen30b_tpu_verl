"""Capture-safe copies into unchanged, 16-aligned BF16/FP16 NZ weights.

Prepack CPU sources once outside capture. The graph copies their physical
bytes through ND aliases without invoking the uncapturable aclop Identity
format conversion. Model-facing weights retain their original NZ descriptor.
"""
import torch
import torch_npu
from vllm_ascend.ops.availability_storage import storage_alias


def pack_nz_cpu(value):
    if value.device.type != 'cpu' or value.ndim != 2:
        raise ValueError('Expected one logical CPU expert matrix')
    m, n = value.shape
    if m % 16 or n % 16 or value.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError('Only 16-aligned BF16/FP16 NZ matrices are supported')
    return value.contiguous().view(m//16, 16, n//16, 16).permute(2, 0, 1, 3).contiguous().flatten()


def raw_nz(owner, base, start, rows=1):
    if (torch_npu.get_npu_format(base) != 29 or base.storage_offset() != 0
            or base.shape[-1] % 16 or base.shape[-2] % 16):
        raise ValueError('Raw graph NZ copy needs a zero-offset, aligned NZ backing tensor')
    cache = getattr(owner, '_availability_graph_raw_aliases', None)
    if cache is None:cache = owner._availability_graph_raw_aliases = {}
    key = (base.data_ptr(), tuple(base.shape), start, rows)
    result = cache.get(key)
    if result is None:
        typed = storage_alias(owner, base, start, rows, 'graph_raw_typed')
        if torch_npu.get_storage_size(typed) != typed.numel():
            raise ValueError('NZ physical padding differs from the supported byte layout')
        result = torch.empty(typed.numel(), device=typed.device, dtype=typed.dtype)
        torch_npu.npu_change_data_ptr(result, typed, 0)
        if torch_npu.get_npu_format(result) != 2:
            raise RuntimeError('Raw copy alias unexpectedly inherited the NZ descriptor')
        cache[key] = result
    return result
