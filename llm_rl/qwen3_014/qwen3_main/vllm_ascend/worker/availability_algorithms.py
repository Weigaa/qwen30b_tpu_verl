#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
# Adapted from vllm-project/vllm/vllm/worker/gpu_worker.py
#
# Generated licensed algorithm migration. See PORT_PROVENANCE.json.
from __future__ import annotations
import gc
import math
import os
import threading
import time
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from typing import Any, Optional
import torch
import torch.nn as nn
import torch.distributed as dist
import torch_npu
from vllm.config import set_current_vllm_config
from vllm.logger import logger
from vllm.distributed.parallel_state import get_dp_group, get_ep_group, get_tp_group, get_world_group
from vllm_ascend import envs as envs_ascend
from vllm_ascend.distributed.parallel_state import get_mc2_group
from vllm_ascend.shrink_aware.planner import parse_rank_list, parse_stage_survivor_ranks
from vllm_ascend.worker.worker_v1 import NPUWorker as NativeWorker

def _is_ascend_fused_moe_module(module: nn.Module) -> bool:
    try:
        from vllm_ascend.ops.fused_moe import AscendFusedMoE
        if isinstance(module, AscendFusedMoE):
            return True
    except Exception:
        pass
    try:
        from vllm_ascend.ops.common_fused_moe import AscendFusedMoE as CommonAscendFusedMoE
        return isinstance(module, CommonAscendFusedMoE)
    except Exception:
        return False

def _mode4_tensor_signature(reference: torch.Tensor,
                            rows: int) -> tuple[object, ...]:
    fmt = None
    if reference.device.type == "npu":
        try:
            fmt = torch_npu.get_npu_format(reference)
        except Exception:
            fmt = None
    return (str(reference.device), str(reference.dtype), tuple(reference.shape),
            int(rows), str(fmt))

def _mode4_flat_payload_signature(w13: torch.Tensor, w2: torch.Tensor,
                                  rows: int) -> tuple[object, ...]:
    return ("flat", _mode4_tensor_signature(w13, rows),
            _mode4_tensor_signature(w2, rows), int(w13.numel()),
            int(w2.numel()))

def _mode5_cpu_shadow_runtime_strategy() -> str:
    return ("legacy_cpu_shadow" if os.getenv(
        "VLLM_ASCEND_MODE5_USE_LEGACY_CPU_SHADOW_RUNTIME",
        "0").lower() in ("1", "true", "yes", "on") else "dual_source")

def _mode5_single_control_message_remote() -> bool:
    return os.getenv(
        "VLLM_ASCEND_MODE5_SINGLE_CONTROL_MESSAGE_REMOTE",
        "1").lower() in ("1", "true", "yes", "on")

def _mode4_get_flat_payload(cache: dict[tuple[object, ...], torch.Tensor],
                            key: tuple[object, ...], w13: torch.Tensor,
                            w2: torch.Tensor, rows: int) -> torch.Tensor:
    payload = cache.get(key)
    if payload is not None:
        return payload
    rows = int(rows)
    total_elems = rows * (int(w13[0].numel()) + int(w2[0].numel()))
    payload = w13.new_empty((total_elems, ))
    cache[key] = payload
    return payload

def _mode4_get_request_cpu_buffer(
        cache: dict[tuple[object, ...], torch.Tensor],
        key: tuple[object, ...],
        rows: int,
        cols: int) -> torch.Tensor:
    request = cache.get(key)
    if request is not None:
        return request
    request = torch.empty((int(rows), int(cols)),
                          device="cpu",
                          dtype=torch.int64)
    cache[key] = request
    return request

def _mode4_build_request_cpu_tensor(
        rows: list[tuple[int, int, int]] | list[tuple[int, int, int, int]],
        *,
        mode5_assignments: bool = False) -> torch.Tensor:
    if mode5_assignments:
        payload = [[int(layer_idx), int(remote_slot), int(expert_id)]
                   for _slot_idx, remote_slot, expert_id, layer_idx in rows]
    else:
        payload = [[int(layer_idx), int(remote_slot), int(expert_id)]
                   for layer_idx, remote_slot, expert_id in rows]
    return torch.tensor(payload, device="cpu", dtype=torch.int64)

def _mode4_pack_remote_request_rows_to_flat_payload(
        batch_w13: torch.Tensor,
        batch_w2: torch.Tensor,
        request_rows: list[tuple[int, int, int]],
        layers: dict[int, nn.Module],
        expert_cache: dict[tuple[int, int], tuple[torch.Tensor,
                                                  torch.Tensor]]) -> None:
    """Pack remote request rows into a flat payload using contiguous slot runs.

    For mode5 the request rows are often already grouped by remote cache rank
    and ordered by remote_slot. When that happens, copy contiguous
    ``module.w13_weight/module.w2_weight`` ranges directly instead of falling
    back to one row copy per expert.
    """
    row_start = 0
    total_rows = len(request_rows)
    while row_start < total_rows:
        layer_idx, remote_slot, _expert_id = request_rows[row_start]
        run_end = row_start + 1
        prev_slot = int(remote_slot)
        while run_end < total_rows:
            next_layer_idx, next_remote_slot, _next_expert_id = request_rows[
                run_end]
            if (int(next_layer_idx) != int(layer_idx)
                    or int(next_remote_slot) != prev_slot + 1):
                break
            prev_slot = int(next_remote_slot)
            run_end += 1
        run_len = run_end - row_start
        module = layers.get(int(layer_idx))
        used_bulk = False
        if module is not None:
            try:
                src_w13 = module.w13_weight[int(remote_slot):int(remote_slot) +
                                            run_len]
                src_w2 = module.w2_weight[int(remote_slot):int(remote_slot) +
                                          run_len]
                if (tuple(src_w13.shape)
                        == tuple(batch_w13[row_start:run_end].shape)
                        and tuple(src_w2.shape)
                        == tuple(batch_w2[row_start:run_end].shape)
                        and src_w13.device.type == "npu"
                        and src_w2.device.type == "npu"):
                    batch_w13[row_start:run_end].copy_(src_w13,
                                                       non_blocking=False)
                    batch_w2[row_start:run_end].copy_(src_w2,
                                                      non_blocking=False)
                    used_bulk = True
            except Exception:
                used_bulk = False
        if not used_bulk:
            for row_idx in range(row_start, run_end):
                cur_layer_idx, cur_remote_slot, _cur_expert_id = request_rows[
                    row_idx]
                send_w13, send_w2 = expert_cache[(int(cur_layer_idx),
                                                  int(cur_remote_slot))]
                batch_w13[row_idx:row_idx + 1].copy_(send_w13,
                                                     non_blocking=False)
                batch_w2[row_idx:row_idx + 1].copy_(send_w2,
                                                    non_blocking=False)
        row_start = run_end

def _module_uses_lossless_elastic(module: nn.Module) -> bool:
    module_mode = getattr(module, "elastic_moe_mode", None)
    if module_mode is not None:
        return module_mode == "lossless"
    return (envs_ascend.VLLM_ASCEND_ELASTIC_MOE_MODE == "lossless"
            and envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE in
            (1, 2, 3, 4, 5))

def _module_configured_elastic_floor(module: nn.Module) -> Optional[int]:
    get_floor = getattr(module, "_get_configured_elastic_min_compute_group_size",
                        None)
    if callable(get_floor):
        return get_floor()
    return envs_ascend.VLLM_ASCEND_ELASTIC_MIN_COMPUTE_GROUP_SIZE

def _module_initial_ep_size(module: nn.Module) -> int:
    return int(getattr(module, "elastic_original_ep_size",
                       getattr(module, "ep_size", 1)))

def _remote_npu_runtime_elastic_floor() -> Optional[int]:
    mode = int(envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE)
    runtime_floor = None
    if mode == 5:
        runtime_floor = envs_ascend.VLLM_ASCEND_MODE5_RUNTIME_MIN_COMPUTE_GROUP_SIZE
    if runtime_floor is None:
        runtime_floor = envs_ascend.VLLM_ASCEND_MODE4_RUNTIME_MIN_COMPUTE_GROUP_SIZE
    if runtime_floor is not None:
        return int(runtime_floor)
    return envs_ascend.VLLM_ASCEND_ELASTIC_MIN_COMPUTE_GROUP_SIZE

def _mode4_runtime_elastic_floor() -> Optional[int]:
    return _remote_npu_runtime_elastic_floor()

def _mode5_remote_expert_fraction() -> float:
    fraction, _debug = _mode5_remote_expert_fraction_with_debug()
    return fraction

def _mode5_remote_expert_fraction_with_debug() -> tuple[float, str]:
    policy = os.getenv("VLLM_ASCEND_MODE5_REMOTE_EXPERT_FRACTION_POLICY",
                       "fixed").strip().lower()
    raw = os.getenv("VLLM_ASCEND_MODE5_REMOTE_EXPERT_FRACTION", "0.5")
    try:
        fixed_fraction = float(raw)
    except ValueError as exc:
        raise ValueError(
            "VLLM_ASCEND_MODE5_REMOTE_EXPERT_FRACTION must be a float in [0, 1], "
            f"got {raw!r}.") from exc
    fixed_fraction = min(max(fixed_fraction, 0.0), 1.0)
    if policy in ("", "fixed", "manual", "env"):
        return fixed_fraction, f"policy=fixed fraction={fixed_fraction:.4f}"
    if policy not in ("comm", "comm_efficiency", "bandwidth", "bw"):
        raise ValueError(
            "VLLM_ASCEND_MODE5_REMOTE_EXPERT_FRACTION_POLICY must be one of "
            "fixed/comm_efficiency, got "
            f"{policy!r}.")

    def _parse_positive_float_series(env_name: str) -> list[float]:
        raw_series = os.getenv(env_name, "").strip()
        if not raw_series:
            return []
        values: list[float] = []
        for token in raw_series.replace(";", ",").split(","):
            token = token.strip()
            if not token:
                continue
            try:
                value = float(token)
            except ValueError as exc:
                raise ValueError(
                    f"{env_name} must contain comma-separated floats, got "
                    f"{raw_series!r}.") from exc
            if value <= 0.0:
                raise ValueError(
                    f"{env_name} values must be > 0, got {value!r} in "
                    f"{raw_series!r}.")
            values.append(value)
        return values

    remote_comm_ms_series = _parse_positive_float_series(
        "VLLM_ASCEND_MODE5_REMOTE_COMM_MS_SERIES")
    cpu_comm_ms_series = _parse_positive_float_series(
        "VLLM_ASCEND_MODE5_CPU_COMM_MS_SERIES")
    if not remote_comm_ms_series or not cpu_comm_ms_series:
        raise ValueError(
            "Mode5 comm_efficiency policy requires both "
            "VLLM_ASCEND_MODE5_REMOTE_COMM_MS_SERIES and "
            "VLLM_ASCEND_MODE5_CPU_COMM_MS_SERIES.")
    if len(remote_comm_ms_series) != len(cpu_comm_ms_series):
        raise ValueError(
            "Mode5 comm_efficiency policy requires the remote/cpu series to "
            "have the same length: "
            f"remote={len(remote_comm_ms_series)} "
            f"cpu={len(cpu_comm_ms_series)}")
    bandwidth_ratios = [
        cpu_ms / remote_ms for remote_ms, cpu_ms in zip(
            remote_comm_ms_series, cpu_comm_ms_series)
    ]
    bandwidth_ratio = sum(bandwidth_ratios) / len(bandwidth_ratios)
    fraction = bandwidth_ratio / (1.0 + bandwidth_ratio)
    clamp_min_raw = os.getenv(
        "VLLM_ASCEND_MODE5_REMOTE_EXPERT_FRACTION_CLAMP_MIN", "0.0")
    clamp_max_raw = os.getenv(
        "VLLM_ASCEND_MODE5_REMOTE_EXPERT_FRACTION_CLAMP_MAX", "1.0")
    try:
        clamp_min = float(clamp_min_raw)
        clamp_max = float(clamp_max_raw)
    except ValueError as exc:
        raise ValueError(
            "VLLM_ASCEND_MODE5_REMOTE_EXPERT_FRACTION_CLAMP_MIN/MAX must be "
            f"floats, got min={clamp_min_raw!r} max={clamp_max_raw!r}.") from exc
    if clamp_min > clamp_max:
        raise ValueError(
            "VLLM_ASCEND_MODE5_REMOTE_EXPERT_FRACTION_CLAMP_MIN must be <= "
            f"MAX, got min={clamp_min} max={clamp_max}.")
    fraction = min(max(fraction, clamp_min), clamp_max)
    return (
        fraction,
        "policy=comm_efficiency "
        f"mean_bw_ratio={bandwidth_ratio:.4f} "
        f"samples={len(bandwidth_ratios)} "
        f"clamp=[{clamp_min:.4f},{clamp_max:.4f}] "
        f"fraction={fraction:.4f}")

def _mode5_balance_remote_source_fanout() -> bool:
    raw = os.getenv("VLLM_ASCEND_MODE5_BALANCE_REMOTE_SOURCE_FANOUT",
                    "0").strip().lower()
    return raw in ("1", "true", "yes", "on")

def _mode5_remote_candidate_sort_key(
        expert_id: int,
        target_rank: int,
        remote_source_rank_by_expert: dict[int, int],
        selected_target_ranks_by_source: dict[int, set[int]],
        selected_remote_count_by_source: dict[int, int],
        selected_remote_count_by_edge: dict[tuple[int, int], int]
) -> tuple[int, int, int, int, int, int]:
    source_rank = remote_source_rank_by_expert.get(int(expert_id))
    if source_rank is None:
        return (2, 1 << 30, 1 << 30, 0, 1 << 30, int(expert_id))
    selected_targets = selected_target_ranks_by_source.get(int(source_rank),
                                                           set())
    opens_new_edge = 0 if int(target_rank) in selected_targets else 1
    projected_fanout = len(selected_targets) + opens_new_edge
    source_remote_count = selected_remote_count_by_source.get(
        int(source_rank), 0)
    edge_remote_count = selected_remote_count_by_edge.get(
        (int(source_rank), int(target_rank)), 0)
    return (
        opens_new_edge,
        projected_fanout,
        source_remote_count if opens_new_edge else 0,
        -edge_remote_count,
        source_remote_count,
        int(expert_id),
    )

def _mode5_strict_partition_by_target(
        import_source_rank_by_expert: dict[int, int],
        import_target_rank_by_expert: dict[int, int],
        eligible_remote_experts: Optional[set[int]] = None,
        remote_source_rank_by_expert: Optional[dict[int, int]] = None
) -> tuple[set[int], set[int]]:
    """Split missing experts per target rank by configured remote fraction.

    Mode5 strict-ratio semantics are intentionally simple:
    - consider only experts that are missing locally after shrink
    - for each surviving target rank, choose exactly round(missing * fraction)
      experts for remote-NPU fetch
    - the remainder are served through the CPU import path

    Keep the original source rank mapping unchanged. CPU/NPU *location* is a
    transport choice here, not an ownership rewrite.
    """
    if not import_source_rank_by_expert:
        return set(), set()
    fraction = _mode5_remote_expert_fraction()
    remote_source_rank_by_expert = {
        int(expert_id): int(source_rank)
        for expert_id, source_rank in (remote_source_rank_by_expert
                                       or {}).items()
        if source_rank is not None
    }
    by_target: dict[int, list[int]] = {}
    for expert_id, source_rank in import_source_rank_by_expert.items():
        expert_id = int(expert_id)
        target_rank = import_target_rank_by_expert.get(expert_id)
        if source_rank is None or target_rank is None:
            continue
        by_target.setdefault(int(target_rank), []).append(expert_id)

    target_specs: list[tuple[int, list[int], int, list[int]]] = []
    for _target_rank, target_experts in sorted(by_target.items()):
        expert_ids = sorted(int(expert_id) for expert_id in target_experts)
        import_total = len(expert_ids)
        if import_total == 0:
            continue
        remote_quota = int(math.floor(import_total * fraction + 0.5))
        remote_quota = max(0, min(import_total, remote_quota))
        remote_candidates = [
            expert_id for expert_id in expert_ids
            if eligible_remote_experts is None
            or expert_id in eligible_remote_experts
        ]
        if len(remote_candidates) < remote_quota:
            raise RuntimeError(
                "Mode5 strict ratio cannot satisfy remote quota with the "
                f"available remote-NPU experts for target={_target_rank}. "
                f"quota={remote_quota} eligible={len(remote_candidates)} "
                f"eligible_head={remote_candidates[:16]} "
                f"all_head={expert_ids[:16]}")
        target_specs.append(
            (int(_target_rank), expert_ids, int(remote_quota),
             remote_candidates))

    balance_remote_source = (_mode5_balance_remote_source_fanout()
                             and bool(remote_source_rank_by_expert))
    if balance_remote_source:
        target_specs.sort(
            key=lambda item: (
                len(item[3]) - item[2],
                len({
                    remote_source_rank_by_expert.get(expert_id, -1)
                    for expert_id in item[3]
                }),
                -item[2],
                item[0],
            ))

    remote_selected: set[int] = set()
    cpu_selected: set[int] = set()
    selected_target_ranks_by_source: dict[int, set[int]] = {}
    selected_remote_count_by_source: dict[int, int] = {}
    selected_remote_count_by_edge: dict[tuple[int, int], int] = {}
    for target_rank, expert_ids, remote_quota, remote_candidates in target_specs:
        if balance_remote_source and remote_quota > 0:
            candidate_pool = list(remote_candidates)
            chosen_remote: list[int] = []
            while len(chosen_remote) < remote_quota:
                best_idx = min(
                    range(len(candidate_pool)),
                    key=lambda idx: _mode5_remote_candidate_sort_key(
                        candidate_pool[idx], target_rank,
                        remote_source_rank_by_expert,
                        selected_target_ranks_by_source,
                        selected_remote_count_by_source,
                        selected_remote_count_by_edge))
                expert_id = int(candidate_pool.pop(best_idx))
                chosen_remote.append(expert_id)
                source_rank = remote_source_rank_by_expert.get(expert_id)
                if source_rank is None:
                    continue
                selected_target_ranks_by_source.setdefault(
                    int(source_rank), set()).add(int(target_rank))
                selected_remote_count_by_source[int(source_rank)] = (
                    selected_remote_count_by_source.get(int(source_rank), 0)
                    + 1)
                edge = (int(source_rank), int(target_rank))
                selected_remote_count_by_edge[edge] = (
                    selected_remote_count_by_edge.get(edge, 0) + 1)
            remote_ids = set(chosen_remote)
        else:
            remote_ids = set(remote_candidates[:remote_quota])
        remote_selected.update(remote_ids)
        cpu_ids = set(expert_ids)
        cpu_ids.difference_update(remote_ids)
        cpu_selected.update(cpu_ids)
    return remote_selected, cpu_selected

def _mode5_filter_cpu_payload(payload: dict) -> dict:
    remote_experts = set(int(x) for x in payload.get("mode5_remote_experts", []))
    cpu_import_experts_raw = payload.get("mode5_cpu_import_experts", None)
    cpu_import_experts = (
        None if cpu_import_experts_raw is None
        else set(int(x) for x in cpu_import_experts_raw))
    if not remote_experts and cpu_import_experts is None:
        return payload
    filtered = dict(payload)
    for key in ("cpu_import_source_rank", "cpu_import_target_rank",
                "remote_import_source_slot"):
        values = payload.get(key, {})
        filtered[key] = {
            int(expert_id): value
            for expert_id, value in values.items()
            if (int(expert_id) not in remote_experts
                and (cpu_import_experts is None
                     or int(expert_id) in cpu_import_experts))
        }
    return filtered

def _mode4_remote_source_rank_map(payload: dict) -> dict[int, int]:
    return {
        int(expert_id): int(source_rank)
        for expert_id, source_rank in payload.get(
            "mode4_remote_source_rank", payload.get("cpu_import_source_rank",
                                                    {})).items()
    }

def _mode5_remote_cache_owner_edges(payload: dict) -> set[tuple[int, int]]:
    target_rank_by_expert = payload.get("cpu_import_target_rank", {})
    remote_source_rank_by_expert = _mode4_remote_source_rank_map(payload)
    remote_source_slot_by_expert = payload.get("remote_import_source_slot", {})
    owner_edges: set[tuple[int, int]] = set()
    for expert_id, source_rank in remote_source_rank_by_expert.items():
        expert_id = int(expert_id)
        target_rank = target_rank_by_expert.get(expert_id)
        source_slot = remote_source_slot_by_expert.get(expert_id)
        if source_rank is None or target_rank is None or source_slot is None:
            continue
        source_rank = int(source_rank)
        target_rank = int(target_rank)
        if source_rank == target_rank or int(source_slot) < 0:
            continue
        owner_edges.add((target_rank, source_rank))
    return owner_edges

def _module_followup_shrink_enabled(module: nn.Module) -> bool:
    shrink_enabled = getattr(module, "_is_followup_shrink_enabled", None)
    if callable(shrink_enabled):
        return bool(shrink_enabled())
    initial_ep_size = _module_initial_ep_size(module)
    if initial_ep_size <= 1:
        return False
    configured_floor = _module_configured_elastic_floor(module)
    if configured_floor is None:
        return True
    return int(configured_floor) < initial_ep_size

def _module_is_mode4_remote_npu_lightweight(module: nn.Module) -> bool:
    if not _is_ascend_fused_moe_module(module):
        return False
    if int(getattr(module, "elastic_execution_mode", 0) or 0) not in (4, 5):
        return False
    if not _module_uses_lossless_elastic(module):
        return False
    # Mode 4 intentionally keeps missing experts resident on inactive/cache
    # ranks and fetches them over NPU P2P. Treat it like the optimized mode=1
    # path for KV-cache sizing: do not subtract generic CPU/offload/headroom
    # budgets for workspaces that are either already profiled or lazily created
    # by the real decode path.
    return True

def _set_module_active_expert_mask(
        module: nn.Module, new_active_expert_mask: Optional[torch.Tensor]
) -> None:
    setter = getattr(module, "set_active_expert_mask", None)
    if callable(setter):
        setter(new_active_expert_mask)
        return
    if new_active_expert_mask is None:
        setattr(module, "active_expert_mask", None)
        setattr(module, "elastic_runtime_log2phy", None)
        return
    expert_map = getattr(module, "expert_map", None)
    target_device = getattr(expert_map, "device", new_active_expert_mask.device)
    setattr(module, "active_expert_mask",
            new_active_expert_mask.to(device=target_device, dtype=torch.bool))

def _set_module_elastic_runtime_log2phy(
        module: nn.Module, new_log2phy: Optional[torch.Tensor]) -> None:
    setter = getattr(module, "set_elastic_runtime_log2phy", None)
    if callable(setter):
        setter(new_log2phy)
        return
    if new_log2phy is None:
        setattr(module, "elastic_runtime_log2phy", None)
        return
    log2phy = getattr(module, "log2phy", None)
    target_device = getattr(log2phy, "device", new_log2phy.device)
    target_dtype = getattr(log2phy, "dtype", new_log2phy.dtype)
    setattr(module, "elastic_runtime_log2phy",
            new_log2phy.to(device=target_device, dtype=target_dtype))

def _mode1_diag_tensor_row_stats(tensor: object,
                                 row: int,
                                 *,
                                 sample_values: int = 8) -> dict[str, object]:
    if tensor is None:
        return {"ok": False, "why": "none"}
    try:
        if row < 0 or row >= int(tensor.shape[0]):
            return {
                "ok": False,
                "why": f"row_oob:{row}/{int(tensor.shape[0])}",
            }
        flat = tensor[int(row)].reshape(-1).detach()
        sample_values = max(1, int(sample_values))
        total_values = int(flat.numel())
        if total_values <= sample_values:
            sampled = flat
            offsets = list(range(total_values))
        else:
            # Ascend formatted tensors can have sparse-looking prefixes after
            # npu_format_cast.  Sample across the row so a zero prefix is not
            # mistaken for a zero expert slot.
            offsets = sorted({
                int(round(i * (total_values - 1) / (sample_values - 1)))
                for i in range(sample_values)
            }) if sample_values > 1 else [0]
            sampled = flat[torch.tensor(offsets, device=flat.device)]
        vals = sampled.to(dtype=torch.float32, device="cpu")
        if vals.numel() == 0:
            return {"ok": False, "why": "empty"}
        abs_vals = vals.abs()
        return {
            "ok": True,
            "sum": round(float(vals.sum().item()), 6),
            "abs_mean": round(float(abs_vals.mean().item()), 6),
            "min": round(float(vals.min().item()), 6),
            "max": round(float(vals.max().item()), 6),
            "abs_max": round(float(abs_vals.max().item()), 6),
            "zero_like": bool(float(abs_vals.max().item()) == 0.0),
            "sample_offsets": offsets[:min(4, len(offsets))],
            "numel": total_values,
            "head": [
                round(float(v), 6)
                for v in vals[:min(4, int(vals.numel()))].tolist()
            ],
        }
    except Exception as exc:
        return {"ok": False, "why": repr(exc)}

def _mode1_diag_tensor_meta(tensor: object) -> dict[str, object]:
    if tensor is None:
        return {"ok": False, "why": "none"}
    try:
        meta: dict[str, object] = {
            "ok": True,
            "shape": tuple(getattr(tensor, "shape", ())),
            "dtype": str(getattr(tensor, "dtype", "unknown")),
            "device": str(getattr(tensor, "device", "unknown")),
            "storage_offset": int(tensor.storage_offset())
            if hasattr(tensor, "storage_offset") else None,
            "is_contiguous": bool(tensor.is_contiguous())
            if hasattr(tensor, "is_contiguous") else None,
        }
        if getattr(getattr(tensor, "device", None), "type", None) == "npu":
            try:
                meta["npu_format"] = int(torch_npu.get_npu_format(tensor))
            except Exception as exc:
                meta["npu_format_error"] = repr(exc)
        return meta
    except Exception as exc:
        return {"ok": False, "why": repr(exc)}

def _mode1_diag_tensor_rows_stats(tensor: object,
                                  rows: list[int],
                                  *,
                                  sample_values: int = 8
                                  ) -> list[dict[str, object]]:
    return [
        {
            "row": int(row),
            **_mode1_diag_tensor_row_stats(
                tensor,
                int(row),
                sample_values=sample_values,
            ),
        }
        for row in rows
    ]

def _env_flag(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).lower() in ("1", "true", "yes", "on")

def _env_int_set(name: str, default: str = "") -> set[int]:
    raw = os.getenv(name, default)
    values: set[int] = set()
    for part in str(raw).replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            values.add(int(part))
        except ValueError:
            continue
    return values

class AvailabilityAlgorithms:

    def _mode4_lightweight_min_configured_floor(self) -> Optional[int]:
        model_runner = getattr(self, "model_runner", None)
        model = getattr(model_runner, "model", None) if model_runner else None
        if model is None:
            return None

        min_floor: Optional[int] = None
        for module in model.modules():
            if not _module_is_mode4_remote_npu_lightweight(module):
                continue
            if not _module_followup_shrink_enabled(module):
                continue
            configured_floor = _mode4_runtime_elastic_floor()
            if configured_floor is None:
                configured_floor = _module_configured_elastic_floor(module)
            if configured_floor is None:
                continue
            configured_floor = int(configured_floor)
            if min_floor is None:
                min_floor = configured_floor
            else:
                min_floor = min(min_floor, configured_floor)
        return min_floor

    def _refresh_elastic_parallel_state(self,
                                        active_ranks: list[int],
                                        world_group,
                                        participate_only: bool = False) -> None:
        current_rank = torch.distributed.get_rank()
        is_active_rank = current_rank in active_ranks
        restoring_full_world = len(active_ranks) == torch.distributed.get_world_size()
        aggregate_mode5_hybrid_build_sources_ms = 0.0
        aggregate_mode5_hybrid_activate_ms = 0.0
        aggregate_mode5_hybrid_build_cpu_shadow_ms = 0.0
        aggregate_mode5_hybrid_materialize_resident_ms = 0.0
        aggregate_mode5_hybrid_log2phy_ms = 0.0
        aggregate_mode5_hybrid_set_runtime_ms = 0.0
        aggregate_mode5_hybrid_refresh_groups_ms = 0.0
        aggregate_mode5_hybrid_total_ms = 0.0
        aggregate_mode5_hybrid_layers = 0
        model_runner = getattr(self, "model_runner", None)
        if model_runner is not None and is_active_rank:
            new_dp_group = get_dp_group()
            model_runner.dp_size = new_dp_group.world_size
            model_runner.dp_rank = new_dp_group.rank_in_group
            model_runner.parallel_config.data_parallel_size = \
                new_dp_group.world_size
            model_runner.parallel_config.data_parallel_rank = \
                new_dp_group.rank_in_group

        model = getattr(model_runner, "model", None) if model_runner else None
        if model is None:
            return

        active_cpu_group = get_dp_group().cpu_group if is_active_rank else None
        lossless_shrink_payload = getattr(self, "_lossless_shrink_payload", {})
        preloaded_cpu_import_weights = getattr(
            self, "_lossless_preloaded_cpu_import_weights", {})
        preloaded_direct_import_slots = getattr(
            self, "_lossless_preloaded_direct_import_slots", {})
        for module in model.modules():
            if not _is_ascend_fused_moe_module(module):
                continue

            use_lossless_mode = (
                envs_ascend.VLLM_ASCEND_ELASTIC_MOE_MODE == "lossless"
                and getattr(module, "elastic_moe_mode", "lossy") == "lossless")

            if use_lossless_mode:
                payload = lossless_shrink_payload.get(module.layer_idx)
                if payload is None:
                    if restoring_full_world:
                        # The full-world restore invalidates the previous
                        # post-shrink communicator/workspace warm state. Even
                        # if a later shrink lands on the same active-rank
                        # signature, we must warm it again because the EP/MC2
                        # groups have been rebuilt from the restored 16-rank
                        # world in between. Fixed-topology reuse keeps those
                        # shrink groups alive, so their warm state remains valid.
                        if not self._mode1_fixed_topology_group_reuse_enabled():
                            self._post_shrink_moe_dispatch_warmed_active_signatures.clear()
                        current_dp_group = get_dp_group()
                        current_ep_group = get_ep_group()
                        _set_module_active_expert_mask(module, None)
                        _set_module_elastic_runtime_log2phy(module, None)
                        module.ep_group = current_ep_group
                        module.moe_parallel_config.dp_size = current_dp_group.world_size
                        module.moe_parallel_config.dp_rank = current_dp_group.rank_in_group
                        module.moe_parallel_config.ep_size = current_ep_group.world_size
                        module.moe_parallel_config.ep_rank = current_ep_group.rank_in_group
                        module.moe_config.moe_parallel_config = module.moe_parallel_config
                        module.moe_config.dp_group = current_dp_group
                        module.moe_config.ep_group = current_ep_group
                        module.moe_config.mc2_group = get_mc2_group()
                        original_num_experts = int(
                            module.elastic_original_num_experts)
                        module.num_experts = original_num_experts
                        module.moe_config.num_experts = original_num_experts
                        if hasattr(module,
                                   "restore_lossless_full_world_primary_layout"):
                            module.restore_lossless_full_world_primary_layout()
                        elif hasattr(module, "reset_expert_map_and_log2phy"):
                            module.reset_expert_map_and_log2phy()
                        quant_method = getattr(module, "quant_method", None)
                        if (quant_method is not None and hasattr(
                                quant_method,
                                "invalidate_lossless_runtime_state_for_reload")):
                            quant_method.invalidate_lossless_runtime_state_for_reload(
                                layer=module, reason="restore_full_world")
                        else:
                            module.runtime_w13_weight = None
                            module.runtime_w2_weight = None
                            module.runtime_w13_buffer = None
                            module.runtime_w2_buffer = None
                            module.runtime_weight_capacity = 0
                            module.lossless_runtime_activated = False
                        if not participate_only:
                            if module.layer_idx == 0:
                                logger.info(
                                    "Elastic full-world MoE layout reset: rank=%s layer=%s num_experts=%s num_local_experts=%s active_local_experts=%s ep_size=%s",
                                    self.rank, module.layer_idx,
                                    module.moe_config.num_experts,
                                    getattr(module, "local_num_experts", None),
                                    getattr(module,
                                            "active_local_num_experts", None),
                                    get_ep_group().world_size)
                            module.refresh_elastic_groups()
                        continue
                    raise RuntimeError(
                        f"Missing lossless shrink payload for layer={module.layer_idx}."
                    )
                local_cpu_import_weights = preloaded_cpu_import_weights.get(
                    module.layer_idx, {})
                mode4_remote_sources: dict[int, tuple[int, int]] = {}
                module_mode = int(getattr(module, "elastic_execution_mode", 0))
                if module_mode in (4, 5):
                    source_rank_by_expert = payload.get(
                        "cpu_import_source_rank", {})
                    remote_source_rank_by_expert = _mode4_remote_source_rank_map(
                        payload)
                    source_slot_by_expert = payload.get(
                        "remote_import_source_slot", {})
                    target_rank_by_expert = payload.get(
                        "cpu_import_target_rank", {})
                    mode5_remote_experts = set(
                        int(x) for x in payload.get("mode5_remote_experts", []))
                    for expert_id, source_rank in source_rank_by_expert.items():
                        expert_id = int(expert_id)
                        if module_mode == 5 and expert_id not in mode5_remote_experts:
                            continue
                        if target_rank_by_expert.get(expert_id) != current_rank:
                            continue
                        source_slot = source_slot_by_expert.get(expert_id)
                        remote_source_rank = remote_source_rank_by_expert.get(
                            expert_id, source_rank)
                        if remote_source_rank is None or source_slot is None:
                            continue
                        mode4_remote_sources[expert_id] = (
                            int(remote_source_rank), int(source_slot))
                if participate_only:
                    _set_module_active_expert_mask(module, None)
                    _set_module_elastic_runtime_log2phy(module, None)
                    module.moe_config.num_experts = module.elastic_original_num_experts
                    continue
                logical_num_experts = int(module.elastic_original_num_experts)
                # Do not blindly mark every logical expert as active on the
                # old custom mode=1 shrink path. Native/common mode1 keeps the
                # dispatch space aligned with the actual post-shrink runtime
                # mapping. A full logical-all-ones mask keeps router space
                # artificially wide and is a plausible reason why the real
                # post-shrink MC2 path remains heavier than the synthetic
                # warmup. Mode=3 still manages active experts through its own
                # double-buffer metadata and therefore keeps this mask unset.
                if getattr(module, "elastic_execution_mode", 0) == 3:
                    _set_module_active_expert_mask(module, None)
                else:
                    _set_module_active_expert_mask(module, None)
                assignments = payload["assignments"]
                my_rank_idx = active_ranks.index(current_rank)
                ordered_assignments = payload["ordered_assignments"]
                local_assignments = ordered_assignments[my_rank_idx]
                local_active_expert_ids = [
                    expert_id for expert_id, _ in local_assignments
                ]
                local_source_local_ids = [
                    local_id for _, local_id in local_assignments
                ]
                local_direct_import_slots = preloaded_direct_import_slots.get(
                    module.layer_idx, {})
                parity_preloaded_direct_fill = False
                if local_direct_import_slots:
                    for local_slot, expert_id in enumerate(local_active_expert_ids):
                        if local_source_local_ids[local_slot] >= 0:
                            continue
                        direct_slot = local_direct_import_slots.get(expert_id)
                        if direct_slot is None:
                            continue
                        if direct_slot != local_slot:
                            raise RuntimeError(
                                f"layer={module.layer_idx}: expert_id={expert_id} "
                                f"local_slot={local_slot} direct_slot={direct_slot}")
                        local_source_local_ids[local_slot] = direct_slot
                    parity_preloaded_direct_fill = (
                        getattr(module, "elastic_execution_mode", 0) == 1
                        and len(local_direct_import_slots) > 0
                        and len(local_active_expert_ids) > int(
                            getattr(module, "active_local_num_experts", 0)))
                use_hybrid_cpu_swap = False
                hybrid_enabled = (
                    hasattr(module, "_is_hybrid_cpu_swap_enabled")
                    and module._is_hybrid_cpu_swap_enabled())
                resident_capacity = 0
                if hybrid_enabled and hasattr(module,
                                              "_get_hybrid_resident_capacity"):
                    resident_capacity = int(
                        module._get_hybrid_resident_capacity())
                initial_ep_size = len(active_ranks)
                if hybrid_enabled and hasattr(module, "_get_elastic_initial_ep_size"):
                    initial_ep_size = int(module._get_elastic_initial_ep_size())
                in_followup_hybrid_stage = (
                    hybrid_enabled
                    and resident_capacity > 0
                    and len(active_ranks) < initial_ep_size)
                module_mode = int(getattr(module, "elastic_execution_mode", 0))
                if module_mode in (3, 4, 5):
                    # Mode 3/4/5 are zero-redundancy double-buffer paths.  Even
                    # the first shrink target can exactly match the runtime
                    # resident capacity (for example floor=8 -> 16 experts),
                    # but it must still activate the hybrid metadata instead of
                    # falling through to mode=1 preallocated-slot materialization.
                    use_hybrid_cpu_swap = True
                elif in_followup_hybrid_stage:
                    # Mode=2/3 both pivot into the hybrid tail after the first
                    # shrink. Mode=2 keeps the per-layer resident-slot path;
                    # mode=3 reuses the same ownership/import activation but
                    # defers runtime expert materialization to the cross-layer
                    # double-buffer path during forward.
                    use_hybrid_cpu_swap = True
                elif (hasattr(module, "should_activate_lossless_hybrid_for_target")
                        and module.should_activate_lossless_hybrid_for_target(
                            len(local_active_expert_ids), len(active_ranks))):
                    use_hybrid_cpu_swap = True
                elif (hybrid_enabled and resident_capacity > 0
                      and len(local_active_expert_ids) == resident_capacity
                      and hasattr(module,
                                  "_can_use_lossless_loaded_prefix_views")
                      and not module._can_use_lossless_loaded_prefix_views(
                          local_source_local_ids, local_cpu_import_weights)):
                    # In mode=2, a target that exactly fills the resident slots
                    # should still reuse the fixed hybrid slots when the loaded
                    # prefix cannot represent the requested expert layout.
                    use_hybrid_cpu_swap = True
                if use_hybrid_cpu_swap:
                    hybrid_t0 = time.perf_counter()
                    if int(getattr(module, "elastic_execution_mode", 0)) in (4, 5):
                        module.lossless_mode4_remote_source_by_expert = (
                            mode4_remote_sources)
                        if int(getattr(module, "elastic_execution_mode", 0)) == 5:
                            source_rank_by_expert = payload.get(
                                "cpu_import_source_rank", {})
                            remote_source_rank_by_expert = (
                                _mode4_remote_source_rank_map(payload))
                            source_slot_by_expert = payload.get(
                                "remote_import_source_slot", {})
                            target_rank_by_expert = payload.get(
                                "cpu_import_target_rank", {})
                            mode5_full_remote_chain: dict[int,
                                                          tuple[int, int]] = {}
                            for expert_id, source_rank in source_rank_by_expert.items():
                                expert_id = int(expert_id)
                                if target_rank_by_expert.get(expert_id) != current_rank:
                                    continue
                                remote_source_rank = remote_source_rank_by_expert.get(
                                    expert_id, source_rank)
                                source_slot = source_slot_by_expert.get(expert_id)
                                if remote_source_rank is None or source_slot is None:
                                    continue
                                if int(source_slot) < 0:
                                    continue
                                mode5_full_remote_chain[expert_id] = (
                                    int(remote_source_rank), int(source_slot))
                            module.lossless_mode5_remote_source_chain_by_expert = (
                                mode5_full_remote_chain)
                        module.lossless_mode4_remote_fetcher = (
                            self._mode4_fetch_remote_experts_to_slot)
                    if int(getattr(module, "elastic_execution_mode", 0)) == 5:
                        prepare_mode5_shadow = getattr(
                            module, "prepare_lossless_mode5_cpu_shadow", None)
                        if callable(prepare_mode5_shadow):
                            prepare_ms = prepare_mode5_shadow(
                                local_active_expert_ids,
                                local_source_local_ids,
                                cpu_expert_weights=local_cpu_import_weights)
                            if prepare_ms > 0.0:
                                module.lossless_hybrid_last_stats[
                                    "mode5_cpu_shadow_build_ms"] = float(
                                        prepare_ms)
                    hybrid_t1 = time.perf_counter()
                    module.set_lossless_hybrid_global_layout(
                        active_ranks, ordered_assignments)
                    module.activate_lossless_hybrid_local_experts(
                        local_active_expert_ids,
                        local_source_local_ids,
                        cpu_expert_weights=local_cpu_import_weights)
                    hybrid_t2 = time.perf_counter()
                    new_log2phy_cpu = (
                        module._build_lossless_hybrid_runtime_log2phy(
                            module.lossless_hybrid_rank_resident_expert_ids))
                    module._set_lossless_hybrid_runtime_num_experts()
                    hybrid_t3 = time.perf_counter()
                    if module.layer_idx == 0:
                        mode = int(getattr(module, "elastic_execution_mode", 0))
                        if mode in (4, 5):
                            logger.info(
                                "Mode%s remote-NPU hybrid activated: rank=%s layer=%s active_ranks=%s owned_local=%s resident_capacity=%s remote_npu_local=%s cpu_only_local=%s runtime_num_experts=%s",
                                mode,
                                self.rank,
                                module.layer_idx,
                                active_ranks,
                                len(local_active_expert_ids),
                                int(module.lossless_hybrid_resident_capacity),
                                len(mode4_remote_sources),
                                len(module.lossless_hybrid_cpu_only_expert_ids),
                                int(module.moe_config.num_experts),
                            )
                        else:
                            logger.info(
                                "Elastic lossless hybrid CPU-swap activated: rank=%s layer=%s active_ranks=%s owned_local=%s resident_capacity=%s cpu_only_local=%s runtime_num_experts=%s",
                                self.rank,
                                module.layer_idx,
                                active_ranks,
                                len(local_active_expert_ids),
                                int(module.lossless_hybrid_resident_capacity),
                                len(module.lossless_hybrid_cpu_only_expert_ids),
                                int(module.moe_config.num_experts),
                            )
                        if len(active_ranks) == 1:
                            logger.info(
                                "Elastic single-rank tail activated: rank=%s layer=%s surviving_rank=%s owned_local=%s resident_capacity=%s cpu_only_local=%s runtime_num_experts=%s ep_size=%s tail_mode=no_ep",
                                self.rank,
                                module.layer_idx,
                                active_ranks[0] if active_ranks else None,
                                len(local_active_expert_ids),
                                int(module.lossless_hybrid_resident_capacity),
                                len(module.lossless_hybrid_cpu_only_expert_ids),
                                int(module.moe_config.num_experts),
                                get_ep_group().world_size,
                            )
                        if getattr(module, "elastic_execution_mode", 0) in (3, 4, 5):
                            logger.info(
                                "Mode%s cross-layer buffer activation: rank=%s layer=%s stage=%s owned_local=%s primary_prefix_rows=%s remote_npu_local=%s cpu_only_local=%s",
                                int(getattr(module, "elastic_execution_mode", 0)),
                                self.rank,
                                module.layer_idx,
                                len(active_ranks),
                                len(local_active_expert_ids),
                                int(getattr(module, "lossless_hybrid_resident_capacity", 0)),
                                len(mode4_remote_sources),
                                len(module.lossless_hybrid_cpu_only_expert_ids),
                            )
                else:
                    offload_loaded_after_activation = (
                        hasattr(module,
                                "should_offload_loaded_weights_after_lossless_activation")
                        and module
                        .should_offload_loaded_weights_after_lossless_activation())
                    if parity_preloaded_direct_fill:
                        setattr(module,
                                "_lossless_mode1_direct_preloaded_activation_ok",
                                True)
                    module.activate_lossless_local_experts(
                        local_active_expert_ids,
                        local_source_local_ids,
                        cpu_expert_weights=local_cpu_import_weights,
                        offload_loaded_after_activation=
                        offload_loaded_after_activation)
                    if parity_preloaded_direct_fill:
                        setattr(module,
                                "_lossless_mode1_direct_preloaded_activation_ok",
                                False)
                    new_log2phy_cpu = payload["runtime_log2phy_cpu"]
                    # Keep the old custom mode=1 runtime expert cardinality
                    # aligned with the post-shrink dense runtime mapping.
                    # Restoring `num_experts` back to the original logical
                    # expert count here makes the downstream MC2 dispatcher
                    # allocate/prepare for a larger expert space than the
                    # actual active dense runtime layout, which is the opposite
                    # of native/common mode=1 semantics.
                    if new_log2phy_cpu is not None:
                        try:
                            runtime_num_experts = int(
                                (new_log2phy_cpu >= 0).sum().item())
                        except Exception:
                            runtime_num_experts = logical_num_experts
                    else:
                        runtime_num_experts = logical_num_experts
                    module.set_runtime_num_experts(runtime_num_experts)
                    if (getattr(module, "elastic_execution_mode", 0) == 1
                            and new_log2phy_cpu is not None):
                        active_expert_mask = (new_log2phy_cpu >= 0).to(
                            device=module.expert_map.device,
                            dtype=torch.bool)
                        _set_module_active_expert_mask(module, active_expert_mask)
                if module.log2phy is not None and new_log2phy_cpu is not None:
                    _set_module_elastic_runtime_log2phy(module,
                        new_log2phy_cpu.to(device=module.log2phy.device,
                                           dtype=module.log2phy.dtype))
                else:
                    _set_module_elastic_runtime_log2phy(module, None)
                hybrid_t4 = time.perf_counter() if use_hybrid_cpu_swap else None
                # Rebuild the token dispatcher with the post-shrink local expert
                # count before decode resumes on the new 8-rank EP group.
                module.refresh_elastic_groups()
                hybrid_t5 = time.perf_counter() if use_hybrid_cpu_swap else None
                imported_expert_ids = [
                    expert_id for expert_id, source_local_id in zip(
                        local_active_expert_ids, local_source_local_ids)
                    if source_local_id < 0
                ]
                sample_import_stats = None
                if imported_expert_ids:
                    sample_import_id = imported_expert_ids[0]
                    sample_pair = local_cpu_import_weights.get(sample_import_id)
                    if sample_pair is not None:
                        sample_w13, sample_w2 = sample_pair
                        sample_import_stats = {
                            "expert_id": sample_import_id,
                            "w13_shape": tuple(sample_w13.shape),
                            "w2_shape": tuple(sample_w2.shape),
                            "w13_abs_mean": float(
                                sample_w13.float().abs().mean().item()),
                            "w2_abs_mean": float(
                                sample_w2.float().abs().mean().item()),
                        }
                mapping_mismatch = 0
                if new_log2phy_cpu is not None:
                    if use_hybrid_cpu_swap:
                        resident_capacity = int(
                            module.lossless_hybrid_resident_capacity)
                        dense_offset = my_rank_idx * resident_capacity
                        resident_expert_ids = local_active_expert_ids[
                            :resident_capacity]
                        cpu_only_expert_ids = local_active_expert_ids[
                            resident_capacity:]
                        mapping_mismatch = sum(
                            int(new_log2phy_cpu[expert_id].item()) !=
                            dense_offset + local_slot
                            for local_slot, expert_id in enumerate(
                                resident_expert_ids))
                        if int(getattr(module, "elastic_execution_mode", 0)) \
                                != 3:
                            mapping_mismatch += sum(
                                int(new_log2phy_cpu[expert_id].item()) != -1
                                for expert_id in cpu_only_expert_ids)
                    else:
                        dense_offset = sum(
                            len(rank_assignments)
                            for rank_assignments in
                            ordered_assignments[:my_rank_idx])
                        mapping_mismatch = sum(
                            int(new_log2phy_cpu[expert_id].item()) !=
                            dense_offset + local_slot
                            for local_slot, expert_id in enumerate(
                                local_active_expert_ids))
                if mapping_mismatch:
                    raise RuntimeError(
                        f"layer={module.layer_idx} rank={current_rank}: "
                        f"mismatch_count={mapping_mismatch}")
                if use_hybrid_cpu_swap and int(
                        getattr(module, "elastic_execution_mode", 0)) == 5:
                    aggregate_mode5_hybrid_build_sources_ms += (
                        hybrid_t1 - hybrid_t0) * 1000.0
                    aggregate_mode5_hybrid_activate_ms += (
                        hybrid_t2 - hybrid_t1) * 1000.0
                    aggregate_mode5_hybrid_build_cpu_shadow_ms += float(
                        module.lossless_hybrid_last_stats.get(
                            "mode5_cpu_shadow_build_ms", 0.0))
                    aggregate_mode5_hybrid_materialize_resident_ms += float(
                        module.lossless_hybrid_last_stats.get(
                            "mode5_materialize_resident_ms", 0.0))
                    aggregate_mode5_hybrid_log2phy_ms += (
                        hybrid_t3 - hybrid_t2) * 1000.0
                    aggregate_mode5_hybrid_set_runtime_ms += (
                        hybrid_t4 - hybrid_t3) * 1000.0
                    aggregate_mode5_hybrid_refresh_groups_ms += (
                        hybrid_t5 - hybrid_t4) * 1000.0
                    aggregate_mode5_hybrid_total_ms += (
                        hybrid_t5 - hybrid_t0) * 1000.0
                    aggregate_mode5_hybrid_layers += 1
                if module.layer_idx == 0:
                    if use_hybrid_cpu_swap:
                        cpu_shadow_rows = int(
                            getattr(module, "lossless_mode5_legacy_cpu_shadow_rows",
                                    0))
                        mode5_prepared = int(
                            getattr(module, "lossless_mode5_cpu_shadow_prepared",
                                    False))
                        mode5_strategy = _mode5_cpu_shadow_runtime_strategy()
                        legacy_runtime = int(
                            mode5_strategy == "legacy_cpu_shadow")
                        logger.info(
                            "Mode%s hybrid refresh breakdown: rank=%s layer=%s stage=%s mode5_strategy=%s legacy_runtime=%s mode5_prepared=%s cpu_shadow_rows=%s build_sources_ms=%.2f activate_ms=%.2f build_cpu_shadow_ms=%.2f materialize_resident_ms=%.2f log2phy_ms=%.2f set_runtime_ms=%.2f refresh_groups_ms=%.2f total_ms=%.2f",
                            int(getattr(module, "elastic_execution_mode", 0)),
                            self.rank,
                            module.layer_idx,
                            len(active_ranks),
                            mode5_strategy,
                            legacy_runtime,
                            mode5_prepared,
                            cpu_shadow_rows,
                            (hybrid_t1 - hybrid_t0) * 1000.0,
                            (hybrid_t2 - hybrid_t1) * 1000.0,
                            float(module.lossless_hybrid_last_stats.get(
                                "mode5_cpu_shadow_build_ms", 0.0)),
                            float(module.lossless_hybrid_last_stats.get(
                                "mode5_materialize_resident_ms", 0.0)),
                            (hybrid_t3 - hybrid_t2) * 1000.0,
                            (hybrid_t4 - hybrid_t3) * 1000.0,
                            (hybrid_t5 - hybrid_t4) * 1000.0,
                            (hybrid_t5 - hybrid_t0) * 1000.0,
                        )
                    pass  # debug log removed
                continue

            if not is_active_rank:
                _set_module_active_expert_mask(module, None)
                _set_module_elastic_runtime_log2phy(module, None)
                module.moe_config.num_experts = module.elastic_original_num_experts
                continue
            if module.expert_map is None:
                _set_module_active_expert_mask(module, None)
                _set_module_elastic_runtime_log2phy(module, None)
                module.moe_config.num_experts = module.elastic_original_num_experts
                module.refresh_elastic_groups()
                continue
            else:
                if participate_only:
                    continue
                lossless_loaded_expert_map = getattr(module, "loaded_expert_map",
                                                     None)
                map_for_shrink = (lossless_loaded_expert_map
                                  if lossless_loaded_expert_map is not None else
                                  module.expert_map)
                local_expert_map_cpu = map_for_shrink.to(device="cpu",
                                                         dtype=torch.int32)
                gathered_expert_map = [
                    torch.empty_like(local_expert_map_cpu)
                    for _ in range(len(active_ranks))
                ]
                torch.distributed.all_gather(gathered_expert_map,
                                             local_expert_map_cpu,
                                             group=active_cpu_group)
                gathered_log2phy = None
                if module.log2phy is not None and lossless_loaded_expert_map is None:
                    local_log2phy_cpu = module.log2phy.to(device="cpu",
                                                          dtype=torch.int32)
                    gathered_log2phy = [
                        torch.empty_like(local_log2phy_cpu)
                        for _ in range(len(active_ranks))
                    ]
                    torch.distributed.all_gather(gathered_log2phy,
                                                 local_log2phy_cpu,
                                                 group=active_cpu_group)
                local_expert_counts = [
                    int((rank_expert_map != -1).sum().item())
                    for rank_expert_map in gathered_expert_map
                ]
                active_expert_mask = torch.zeros_like(local_expert_map_cpu,
                                                      dtype=torch.bool)
                for rank_expert_map in gathered_expert_map:
                    active_expert_mask |= (rank_expert_map != -1)
                _set_module_active_expert_mask(module, active_expert_mask.to(
                    device=module.expert_map.device))

                if module.log2phy is not None:
                    new_log2phy_cpu = torch.zeros_like(local_expert_map_cpu)
                    active_old_phy_ids: list[int] = []
                    selected_old_phy_ids: list[int | None] = [None] * int(
                        local_expert_map_cpu.numel())
                    for expert_id in range(local_expert_map_cpu.numel()):
                        selected_rank_idx = None
                        for rank_idx, rank_expert_map in enumerate(
                                gathered_expert_map):
                            if int(rank_expert_map[expert_id].item()) >= 0:
                                selected_rank_idx = rank_idx
                                break
                        if selected_rank_idx is None:
                            continue
                        if gathered_log2phy is not None:
                            old_phy_id = int(
                                gathered_log2phy[selected_rank_idx][expert_id].
                                item())
                        else:
                            local_id = int(
                                gathered_expert_map[selected_rank_idx][expert_id].
                                item())
                            old_phy_id = sum(local_expert_counts[:selected_rank_idx]
                                             ) + local_id
                        selected_old_phy_ids[expert_id] = old_phy_id
                        active_old_phy_ids.append(old_phy_id)
                    old_phy_to_dense = {
                        old_phy_id: dense_id
                        for dense_id, old_phy_id in enumerate(
                            sorted(set(active_old_phy_ids)))
                    }
                    module.set_runtime_num_experts(len(old_phy_to_dense))
                    for expert_id, old_phy_id in enumerate(selected_old_phy_ids):
                        if old_phy_id is None:
                            continue
                        new_log2phy_cpu[expert_id] = old_phy_to_dense[old_phy_id]
                    _set_module_elastic_runtime_log2phy(module,
                        new_log2phy_cpu.to(device=module.log2phy.device,
                                           dtype=module.log2phy.dtype))
                else:
                    _set_module_elastic_runtime_log2phy(module, None)
                    module.set_runtime_num_experts(sum(local_expert_counts))

                module.refresh_elastic_groups()

        if is_active_rank and aggregate_mode5_hybrid_layers > 0:
            mode5_strategy = _mode5_cpu_shadow_runtime_strategy()
            legacy_runtime = int(mode5_strategy == "legacy_cpu_shadow")
            logger.info(
                "Mode5 hybrid refresh aggregate: rank=%s stage=%s layers=%s mode5_strategy=%s legacy_runtime=%s build_sources_ms=%.2f activate_ms=%.2f build_cpu_shadow_ms=%.2f materialize_resident_ms=%.2f log2phy_ms=%.2f set_runtime_ms=%.2f refresh_groups_ms=%.2f total_ms=%.2f",
                self.rank,
                len(active_ranks),
                aggregate_mode5_hybrid_layers,
                mode5_strategy,
                legacy_runtime,
                aggregate_mode5_hybrid_build_sources_ms,
                aggregate_mode5_hybrid_activate_ms,
                aggregate_mode5_hybrid_build_cpu_shadow_ms,
                aggregate_mode5_hybrid_materialize_resident_ms,
                aggregate_mode5_hybrid_log2phy_ms,
                aggregate_mode5_hybrid_set_runtime_ms,
                aggregate_mode5_hybrid_refresh_groups_ms,
                aggregate_mode5_hybrid_total_ms,
            )

    def _prepare_lossless_shrink_payload(self, active_ranks: list[int],
                                         world_group) -> None:
        self._lossless_shrink_payload = {}
        model_runner = getattr(self, "model_runner", None)
        model = getattr(model_runner, "model", None) if model_runner else None
        if model is None:
            return

        current_rank = torch.distributed.get_rank()
        (source_ranks, source_cpu_group,
         _) = self._get_shrink_source_group_state(world_group)
        world_size = world_group.world_size
        previous_active_ranks = self._get_previous_active_ranks_for_shrink(
            world_size)
        active_rank_to_idx = {rank: idx for idx, rank in enumerate(active_ranks)}
        logged_pairing_summary = False
        payload_barrier_ms = 0.0
        payload_metadata_gather_ms = 0.0
        payload_remote_state_gather_ms = 0.0
        payload_store_ms = 0.0
        payload_module_count = 0
        source_group_world_size = -1
        try:
            source_group_world_size = torch.distributed.get_world_size(
                group=source_cpu_group)
        except Exception:
            source_group_world_size = -1
        if current_rank == source_ranks[0]:
            logger.info(
                "Elastic shrink payload source group: rank=%s active_ranks=%s "
                "source_ranks=%s previous_active_ranks=%s "
                "source_group_world_size=%s",
                current_rank, active_ranks, source_ranks,
                previous_active_ranks, source_group_world_size)
        mode1_payload_barrier = (
            envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE == 1
            and _env_flag("VLLM_ASCEND_MODE1_PAYLOAD_SOURCE_BARRIER", "1"))
        if mode1_payload_barrier:
            logger.info(
                "Elastic shrink payload source p2p barrier enter: rank=%s "
                "active_ranks=%s source_ranks=%s previous_active_ranks=%s",
                current_rank, active_ranks, source_ranks,
                previous_active_ranks)
            barrier_start_t = time.perf_counter()
            try:
                self._mode1_source_cpu_p2p_barrier(
                    source_ranks, world_group,
                    38128 + len(active_ranks) * 10)
            except Exception as exc:
                raise RuntimeError(
                    "Elastic mode1 shrink payload source p2p barrier failed; "
                    "source ranks did not enter payload preparation together. "
                    f"rank={current_rank} active_ranks={active_ranks} "
                    f"source_ranks={source_ranks} "
                    f"previous_active_ranks={previous_active_ranks}") from exc
            payload_barrier_ms = (time.perf_counter() -
                                  barrier_start_t) * 1000.0
            logger.info(
                "Elastic shrink payload source p2p barrier done: rank=%s "
                "active_ranks=%s source_ranks=%s total_ms=%.2f",
                current_rank, active_ranks, source_ranks, payload_barrier_ms)
        elif envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE in (2, 3, 4, 5):
            logger.info(
                "Elastic shrink payload source barrier enter: rank=%s active_ranks=%s source_ranks=%s previous_active_ranks=%s",
                current_rank, active_ranks, source_ranks,
                previous_active_ranks)
            barrier_start_t = time.perf_counter()
            try:
                torch.distributed.monitored_barrier(
                    group=source_cpu_group,
                    timeout=timedelta(seconds=120),
                )
            except Exception as exc:
                raise RuntimeError(
                    "Elastic shrink payload source barrier failed; "
                    "source ranks did not enter payload preparation together. "
                    f"rank={current_rank} active_ranks={active_ranks} "
                    f"source_ranks={source_ranks} "
                    f"previous_active_ranks={previous_active_ranks}") from exc
            payload_barrier_ms = (time.perf_counter() -
                                  barrier_start_t) * 1000.0
            logger.info(
                "Elastic shrink payload source barrier done: rank=%s active_ranks=%s source_ranks=%s",
                current_rank, active_ranks, source_ranks)

        payload_gather_trace = (
            envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE == 1
            and _env_flag("VLLM_ASCEND_MODE1_PAYLOAD_GATHER_TRACE", "0"))
        try:
            payload_gather_trace_modules = int(
                os.getenv("VLLM_ASCEND_MODE1_PAYLOAD_GATHER_TRACE_MODULES",
                          "1"))
        except ValueError:
            payload_gather_trace_modules = 1
        payload_planning_diag = (
            envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE == 1
            and _env_flag("VLLM_ASCEND_MODE1_PAYLOAD_PLANNING_DIAG", "1"))

        def _mode1_map_summary(tensor: torch.Tensor) -> dict[str, Any]:
            values = [int(value) for value in tensor.reshape(-1).tolist()]
            slots = [value for value in values if value >= 0]
            sorted_slots = sorted(slots)
            expected_prefix = list(range(len(sorted_slots)))
            missing_prefix = [
                value for value in expected_prefix
                if value not in set(sorted_slots)
            ][:8]
            duplicate_slots = sorted({
                value
                for value in slots
                if slots.count(value) > 1
            })[:8]
            expert_head = [
                idx for idx, value in enumerate(values)
                if int(value) >= 0
            ][:8]
            return {
                "n": len(slots),
                "min": min(slots) if slots else -1,
                "max": max(slots) if slots else -1,
                "unique": len(set(slots)),
                "prefix": sorted_slots == expected_prefix,
                "missing_prefix_head": missing_prefix,
                "duplicate_slots_head": duplicate_slots,
                "expert_head": expert_head,
            }

        def _mode1_rank_map_summaries(
                maps_by_rank: dict[int, torch.Tensor]) -> dict[int, dict[str, Any]]:
            return {
                int(rank): _mode1_map_summary(tensor)
                for rank, tensor in maps_by_rank.items()
            }

        def _mode1_rows_summary(rows_by_rank: dict[int, int]) -> dict[str, Any]:
            rows = [int(value) for value in rows_by_rank.values()]
            return {
                "min": min(rows) if rows else -1,
                "max": max(rows) if rows else -1,
                "unique": sorted(set(rows)),
                "by_rank": {int(rank): int(value)
                            for rank, value in rows_by_rank.items()},
            }

        def _payload_all_gather(output_tensors: list[torch.Tensor],
                                input_tensor: torch.Tensor, op_name: str,
                                layer_idx: Any,
                                module_count: int) -> None:
            trace_this = (payload_gather_trace
                          and module_count <= payload_gather_trace_modules)
            gather_start_t = time.perf_counter()
            if trace_this:
                logger.info(
                    "Elastic shrink payload metadata gather enter: rank=%s "
                    "op=%s layer=%s module_idx=%s active_ranks=%s "
                    "source_ranks=%s source_group_world_size=%s shape=%s "
                    "dtype=%s",
                    current_rank, op_name, layer_idx, module_count,
                    active_ranks, source_ranks, source_group_world_size,
                    tuple(input_tensor.shape), input_tensor.dtype)
            try:
                torch.distributed.all_gather(output_tensors,
                                             input_tensor,
                                             group=source_cpu_group)
            except Exception as exc:
                raise RuntimeError(
                    "Elastic shrink payload metadata all_gather failed. "
                    f"rank={current_rank} op={op_name} layer={layer_idx} "
                    f"module_idx={module_count} active_ranks={active_ranks} "
                    f"source_ranks={source_ranks} "
                    f"previous_active_ranks={previous_active_ranks} "
                    f"source_group_world_size={source_group_world_size} "
                    f"shape={tuple(input_tensor.shape)} "
                    f"dtype={input_tensor.dtype}") from exc
            if trace_this:
                logger.info(
                    "Elastic shrink payload metadata gather done: rank=%s "
                    "op=%s layer=%s module_idx=%s total_ms=%.2f",
                    current_rank, op_name, layer_idx, module_count,
                    (time.perf_counter() - gather_start_t) * 1000.0)

        for module in model.modules():
            if not _is_ascend_fused_moe_module(module):
                continue
            if getattr(module, "elastic_moe_mode", "lossy") != "lossless":
                continue
            if module.expert_map is None:
                continue
            if not hasattr(module, "layer_idx"):
                continue
            payload_module_count += 1
            logical_num_experts = int(module.elastic_original_num_experts)
            metadata_gather_start_t = time.perf_counter()

            lossless_loaded_expert_map = getattr(module, "loaded_expert_map",
                                                 None)
            map_for_shrink = (lossless_loaded_expert_map
                              if lossless_loaded_expert_map is not None else
                              module.expert_map)
            local_loaded_expert_map_cpu = map_for_shrink.to(device="cpu",
                                                            dtype=torch.int32)
            gathered_loaded_maps_source = [
                torch.empty_like(local_loaded_expert_map_cpu)
                for _ in range(len(source_ranks))
            ]
            _payload_all_gather(gathered_loaded_maps_source,
                                local_loaded_expert_map_cpu,
                                "loaded_expert_map", module.layer_idx,
                                payload_module_count)
            gathered_loaded_maps_by_rank = {
                source_ranks[idx]: gathered_loaded_maps_source[idx]
                for idx in range(len(source_ranks))
            }
            resident_expert_map = module.expert_map.to(device="cpu",
                                                       dtype=torch.int32)
            gathered_resident_maps_source = [
                torch.empty_like(resident_expert_map)
                for _ in range(len(source_ranks))
            ]
            _payload_all_gather(gathered_resident_maps_source,
                                resident_expert_map, "resident_expert_map",
                                module.layer_idx, payload_module_count)
            gathered_resident_maps_by_rank = {
                source_ranks[idx]: gathered_resident_maps_source[idx]
                for idx in range(len(source_ranks))
            }
            local_w13_rows = torch.tensor([
                int(getattr(module, "w13_weight", torch.empty(0)).shape[0])
            ],
                                          device="cpu",
                                          dtype=torch.int32)
            gathered_w13_rows = [
                torch.empty_like(local_w13_rows) for _ in range(len(source_ranks))
            ]
            _payload_all_gather(gathered_w13_rows, local_w13_rows,
                                "w13_rows", module.layer_idx,
                                payload_module_count)
            w13_rows_by_rank = {
                source_ranks[idx]: int(gathered_w13_rows[idx].item())
                for idx in range(len(source_ranks))
            }
            local_w2_rows = torch.tensor([
                int(getattr(module, "w2_weight", torch.empty(0)).shape[0])
            ],
                                         device="cpu",
                                         dtype=torch.int32)
            gathered_w2_rows = [
                torch.empty_like(local_w2_rows) for _ in range(len(source_ranks))
            ]
            _payload_all_gather(gathered_w2_rows, local_w2_rows, "w2_rows",
                                module.layer_idx, payload_module_count)
            w2_rows_by_rank = {
                source_ranks[idx]: int(gathered_w2_rows[idx].item())
                for idx in range(len(source_ranks))
            }
            payload_metadata_gather_ms += (
                time.perf_counter() - metadata_gather_start_t) * 1000.0
            trace_module = (payload_gather_trace
                            and payload_module_count
                            <= payload_gather_trace_modules)
            if trace_module:
                logger.info(
                    "Elastic shrink payload module planning enter: rank=%s "
                    "layer=%s module_idx=%s active_ranks=%s source_ranks=%s "
                    "logical_num_experts=%s loaded_map_attr=%s "
                    "module_expert_map_device=%s module_loaded_map_device=%s "
                    "w13_shape=%s w2_shape=%s",
                    current_rank, module.layer_idx, payload_module_count,
                    active_ranks, source_ranks, logical_num_experts,
                    lossless_loaded_expert_map is not None,
                    getattr(module.expert_map, "device", None),
                    getattr(lossless_loaded_expert_map, "device", None),
                    tuple(getattr(module, "w13_weight", torch.empty(0)).shape),
                    tuple(getattr(module, "w2_weight", torch.empty(0)).shape))
                if payload_planning_diag:
                    logger.info(
                        "Elastic shrink payload module map summary: rank=%s "
                        "layer=%s module_idx=%s loaded=%s resident=%s "
                        "w13_rows=%s w2_rows=%s",
                        current_rank,
                        module.layer_idx,
                        payload_module_count,
                        _mode1_rank_map_summaries(gathered_loaded_maps_by_rank),
                        _mode1_rank_map_summaries(gathered_resident_maps_by_rank),
                        _mode1_rows_summary(w13_rows_by_rank),
                        _mode1_rows_summary(w2_rows_by_rank),
                    )
            gathered_mode4_remote_sources_by_rank: dict[
                int, dict[int, tuple[int, int]]] = {}
            gathered_mode4_owned_by_rank: dict[int, list[int]] = {}
            gathered_mode5_cpu_shadow_by_rank: dict[int, set[int]] = {}
            if envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE in (4, 5):
                remote_state_gather_start_t = time.perf_counter()
                remote_source_attr = "lossless_mode4_remote_source_by_expert"
                if envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE == 5:
                    # For mode5, preserve the full remote-source chain across
                    # successive shrinks. The current-stage remote set is only
                    # a transport choice; later shrinks still need remote slot
                    # metadata for experts that temporarily flowed through CPU.
                    remote_source_attr = (
                        "lossless_mode5_remote_source_chain_by_expert")
                local_mode4_remote_sources = getattr(
                    module,
                    remote_source_attr,
                    getattr(module, "lossless_mode4_remote_source_by_expert", {}),
                )
                local_mode4_remote_source_rank = torch.full(
                    (logical_num_experts,), -1, device="cpu", dtype=torch.int32)
                local_mode4_remote_source_slot = torch.full(
                    (logical_num_experts,), -1, device="cpu", dtype=torch.int32)
                for expert_id, (source_rank, source_slot) in (
                        local_mode4_remote_sources.items()):
                    expert_id = int(expert_id)
                    if 0 <= expert_id < logical_num_experts:
                        local_mode4_remote_source_rank[expert_id] = int(
                            source_rank)
                        local_mode4_remote_source_slot[expert_id] = int(
                            source_slot)
                gathered_mode4_remote_source_rank = [
                    torch.empty_like(local_mode4_remote_source_rank)
                    for _ in range(len(source_ranks))
                ]
                gathered_mode4_remote_source_slot = [
                    torch.empty_like(local_mode4_remote_source_slot)
                    for _ in range(len(source_ranks))
                ]
                torch.distributed.all_gather(
                    gathered_mode4_remote_source_rank,
                    local_mode4_remote_source_rank,
                    group=source_cpu_group)
                torch.distributed.all_gather(
                    gathered_mode4_remote_source_slot,
                    local_mode4_remote_source_slot,
                    group=source_cpu_group)
                gathered_mode4_remote_sources_by_rank = {}
                for idx, world_rank in enumerate(source_ranks):
                    remote_rank_tensor = gathered_mode4_remote_source_rank[idx]
                    remote_slot_tensor = gathered_mode4_remote_source_slot[idx]
                    remote_source_map: dict[int, tuple[int, int]] = {}
                    valid_remote = torch.nonzero(remote_rank_tensor >= 0,
                                                 as_tuple=False).flatten()
                    for expert_id in valid_remote.tolist():
                        remote_source_map[int(expert_id)] = (
                            int(remote_rank_tensor[expert_id].item()),
                            int(remote_slot_tensor[expert_id].item()),
                        )
                    gathered_mode4_remote_sources_by_rank[int(
                        world_rank)] = remote_source_map

                local_mode4_owned_mask = torch.zeros((logical_num_experts, ),
                                                     device="cpu",
                                                     dtype=torch.int8)
                for expert_id in getattr(module, "lossless_hybrid_owned_expert_ids",
                                         []):
                    expert_id = int(expert_id)
                    if 0 <= expert_id < logical_num_experts:
                        local_mode4_owned_mask[expert_id] = 1
                gathered_mode4_owned_mask = [
                    torch.empty_like(local_mode4_owned_mask)
                    for _ in range(len(source_ranks))
                ]
                torch.distributed.all_gather(gathered_mode4_owned_mask,
                                             local_mode4_owned_mask,
                                             group=source_cpu_group)
                gathered_mode4_owned_by_rank = {
                    int(source_ranks[idx]): [
                        int(expert_id) for expert_id in torch.nonzero(
                            gathered_mode4_owned_mask[idx] > 0,
                            as_tuple=False).flatten().tolist()
                    ]
                    for idx in range(len(source_ranks))
                }

                local_mode5_cpu_shadow_mask = torch.zeros(
                    (logical_num_experts,), device="cpu", dtype=torch.int8)
                local_mode5_cpu_shadow_ids = set(
                    int(expert_id) for expert_id in getattr(
                        module, "lossless_cpu_shadow_local_slots", {}).keys())
                local_mode5_cpu_shadow_ids.update(
                    int(expert_id) for expert_id in getattr(
                        module, "lossless_mode5_cpu_shadow_row_by_expert",
                        {}).keys())
                for expert_id in local_mode5_cpu_shadow_ids:
                    if 0 <= expert_id < logical_num_experts:
                        local_mode5_cpu_shadow_mask[expert_id] = 1
                gathered_mode5_cpu_shadow_mask = [
                    torch.empty_like(local_mode5_cpu_shadow_mask)
                    for _ in range(len(source_ranks))
                ]
                torch.distributed.all_gather(gathered_mode5_cpu_shadow_mask,
                                             local_mode5_cpu_shadow_mask,
                                             group=source_cpu_group)
                gathered_mode5_cpu_shadow_by_rank = {
                    int(source_ranks[idx]): set(
                        int(expert_id) for expert_id in torch.nonzero(
                            gathered_mode5_cpu_shadow_mask[idx] > 0,
                            as_tuple=False).flatten().tolist())
                    for idx in range(len(source_ranks))
                }
                payload_remote_state_gather_ms += (
                    time.perf_counter() -
                    remote_state_gather_start_t) * 1000.0

            def _resolve_mode4_npu_source(source_rank: int,
                                          expert_id: int,
                                          fallback_slot: int
                                          ) -> tuple[int, int]:
                """Return the rank/slot that actually owns this expert on NPU."""
                if envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE not in (4, 5):
                    return int(source_rank), int(fallback_slot)
                remote_sources = gathered_mode4_remote_sources_by_rank.get(
                    int(source_rank), {})
                remote_source = remote_sources.get(int(expert_id))
                if remote_source is not None:
                    return int(remote_source[0]), int(remote_source[1])
                return int(source_rank), int(fallback_slot)

            def _mode5_npu_remote_eligible_experts(
                    remote_source_rank_by_expert: dict[int, int],
                    source_slot_by_expert: dict[int, int]) -> set[int]:
                if envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE != 5:
                    return set(source_slot_by_expert)
                # remote_import_source_slot is computed by the shrink planner
                # after resolving the actual remote source chain. If a missing
                # expert has a non-negative remote slot here, the mode4/mode5
                # remote cache service can serve it. Do not re-check against
                # module.w13_weight.shape[0] / module.w2_weight.shape[0]:
                # exiting/cache ranks may serve from runtime/cache views whose
                # rows differ from the static loaded-weight tensor shapes.
                return {
                    int(expert_id)
                    for expert_id, source_slot in source_slot_by_expert.items()
                    if int(source_slot) >= 0
                }

            def _mode5_required_remote_experts(
                    source_rank_by_expert: dict[int, int],
                    source_slot_by_expert: dict[int, int]) -> set[int]:
                if envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE != 5:
                    return set()
                # Keep the strict-ratio path simple: do not pre-classify
                # historical remote-backed experts as must-remote. Any expert
                # that genuinely cannot be satisfied by the CPU path will be
                # moved to remote later by the CPU-owner rewrite/fallback logic.
                return set()

            def _mode5_cpu_import_experts(
                    source_rank_by_expert: dict[int, int],
                    target_rank_by_expert: dict[int, int],
                    remote_experts: set[int]) -> set[int]:
                if envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE != 5:
                    return set(source_rank_by_expert)
                needed: set[int] = set()
                for expert_id, source_rank in source_rank_by_expert.items():
                    expert_id = int(expert_id)
                    if expert_id in remote_experts or source_rank is None:
                        continue
                    target_rank = target_rank_by_expert.get(expert_id)
                    if target_rank is None:
                        continue
                    existing_shadow = gathered_mode5_cpu_shadow_by_rank.get(
                        int(target_rank), set())
                    if expert_id in existing_shadow:
                        continue
                    needed.add(expert_id)
                return needed

            def _mode5_cpu_shadow_owner_ranks(expert_id: int) -> list[int]:
                expert_id = int(expert_id)
                return sorted(
                    int(rank) for rank, shadow_experts in
                    gathered_mode5_cpu_shadow_by_rank.items()
                    if expert_id in shadow_experts)

            def _mode5_rank_has_explicit_cpu_shadow(rank: int) -> bool:
                shadow_experts = gathered_mode5_cpu_shadow_by_rank.get(
                    int(rank), None)
                return shadow_experts is not None and len(shadow_experts) > 0

            def _finalize_mode5_import_partition(
                    source_rank_by_expert: dict[int, int],
                    target_rank_by_expert: dict[int, int],
                    source_slot_by_expert: dict[int, int],
                    remote_source_rank_by_expert: dict[int, int],
                    import_candidate_experts: set[int]
            ) -> tuple[set[int], set[int], dict[int, int]]:
                if envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE != 5:
                    all_experts = set(source_rank_by_expert)
                    return all_experts, all_experts, dict(source_rank_by_expert)
                import_source_rank_by_expert = {
                    int(expert_id): int(source_rank)
                    for expert_id, source_rank in source_rank_by_expert.items()
                    if int(expert_id) in import_candidate_experts
                    and source_rank is not None
                }
                import_target_rank_by_expert = {
                    int(expert_id): int(target_rank)
                    for expert_id, target_rank in target_rank_by_expert.items()
                    if int(expert_id) in import_candidate_experts
                    and target_rank is not None
                }
                import_source_slot_by_expert = {
                    int(expert_id): int(source_slot)
                    for expert_id, source_slot in source_slot_by_expert.items()
                    if int(expert_id) in import_candidate_experts
                }
                import_remote_source_rank_by_expert = {
                    int(expert_id): int(source_rank)
                    for expert_id, source_rank in
                    remote_source_rank_by_expert.items()
                    if int(expert_id) in import_candidate_experts
                }
                mode5_remote_eligible = _mode5_npu_remote_eligible_experts(
                    import_remote_source_rank_by_expert,
                    import_source_slot_by_expert)
                mode5_required_remote = _mode5_required_remote_experts(
                    import_source_rank_by_expert, import_source_slot_by_expert)
                if mode5_required_remote:
                    raise RuntimeError(
                        "Mode5 strict ratio path does not allow pre-forced "
                        f"remote experts: layer={module.layer_idx} rank={current_rank} "
                        f"required_remote={sorted(mode5_required_remote)[:16]} "
                        f"count={len(mode5_required_remote)}")
                mode5_remote_fraction, mode5_remote_fraction_debug = (
                    _mode5_remote_expert_fraction_with_debug())
                mode5_remote_experts, mode5_cpu_import_experts = (
                    _mode5_strict_partition_by_target(
                        import_source_rank_by_expert,
                        import_target_rank_by_expert,
                        mode5_remote_eligible,
                        import_remote_source_rank_by_expert))
                rewritten_source_rank_by_expert = dict(import_source_rank_by_expert)
                source_rewrites: list[tuple[int, int, int]] = []
                mode5_forced_remote: set[int] = set()
                final_source_rank_by_expert = dict(source_rank_by_expert)
                final_source_rank_by_expert.update(rewritten_source_rank_by_expert)
                remote_source_edges = {
                    (
                        int(import_remote_source_rank_by_expert[expert_id]),
                        int(import_target_rank_by_expert[expert_id]),
                    )
                    for expert_id in mode5_remote_experts
                    if expert_id in import_remote_source_rank_by_expert
                    and expert_id in import_target_rank_by_expert
                }
                remote_sources_used = {
                    int(import_remote_source_rank_by_expert[expert_id])
                    for expert_id in mode5_remote_experts
                    if expert_id in import_remote_source_rank_by_expert
                }
                if ((mode5_forced_remote or source_rewrites)
                        and module.layer_idx == 0
                        and current_rank == active_ranks[0]):
                    logger.info(
                        "Mode5 CPU/remote partition adjusted for CPU shadow ownership: "
                        "rank=%s active_ranks=%s forced_remote=%s forced_head=%s rewrites=%s rewrite_head=%s",
                        current_rank,
                        active_ranks,
                        len(mode5_forced_remote),
                        sorted(mode5_forced_remote)[:16],
                        len(source_rewrites),
                        source_rewrites[:8],
                    )
                if (module.layer_idx == 0 and current_rank == active_ranks[0]):
                    logger.info(
                        "Mode5 import partition summary: rank=%s active_ranks=%s import_total=%s resident_local=%s remote_fraction=%.4f remote_selected=%s cpu_selected=%s required_remote=%s forced_remote=%s remote_sources_used=%s remote_source_edges=%s fanout_balance=%s fraction_policy=%s",
                        current_rank,
                        active_ranks,
                        len(import_candidate_experts),
                        logical_num_experts - len(import_candidate_experts),
                        mode5_remote_fraction,
                        len(mode5_remote_experts),
                        len(mode5_cpu_import_experts),
                        len(mode5_required_remote),
                        len(mode5_forced_remote),
                        len(remote_sources_used),
                        len(remote_source_edges),
                        _mode5_balance_remote_source_fanout(),
                        mode5_remote_fraction_debug,
                    )
                return (mode5_remote_experts, mode5_cpu_import_experts,
                        final_source_rank_by_expert)

            assignments: list[list[tuple[int, int]]] = [
                [] for _ in range(len(active_ranks))
            ]
            assigned_counts = [0 for _ in range(len(active_ranks))]
            target_per_rank = (
                logical_num_experts + len(active_ranks) - 1
            ) // len(active_ranks)
            cpu_import_source_rank: dict[int, int] = {}
            cpu_import_target_rank: dict[int, int] = {}
            mode4_remote_source_rank: dict[int, int] = {}
            remote_import_source_slot: dict[int, int] = {}
            gathered_loaded_count_by_rank = {
                int(rank): int(torch.count_nonzero(tensor >= 0).item())
                for rank, tensor in gathered_loaded_maps_by_rank.items()
            }
            gathered_resident_count_by_rank = {
                int(rank): int(torch.count_nonzero(tensor >= 0).item())
                for rank, tensor in gathered_resident_maps_by_rank.items()
            }
            gathered_loaded_total = int(sum(gathered_loaded_count_by_rank.values()))
            gathered_resident_total = int(
                sum(gathered_resident_count_by_rank.values()))
            raw_global_redundant = int(
                getattr(module, "global_redundant_expert_num", 0))
            inferred_loaded_redundant = max(
                gathered_loaded_total - logical_num_experts, 0)
            effective_global_redundant = raw_global_redundant
            if effective_global_redundant <= 0 and inferred_loaded_redundant > 0:
                effective_global_redundant = inferred_loaded_redundant
            use_paired_zero_redundancy = (
                effective_global_redundant <= 0
                and len(previous_active_ranks) == 2 * len(active_ranks)
                and set(active_ranks).issubset(set(previous_active_ranks))
                and logical_num_experts % len(active_ranks) == 0
            )
            hybrid_resident_capacity = 0
            if (envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE in (2, 3, 4, 5)
                    and hasattr(module, "_get_hybrid_resident_capacity")):
                hybrid_resident_capacity = int(
                    module._get_hybrid_resident_capacity())
            use_paired_redundant_transfer = (
                effective_global_redundant > 0
                and len(previous_active_ranks) == 2 * len(active_ranks)
                and set(active_ranks).issubset(set(previous_active_ranks))
                and logical_num_experts % len(active_ranks) == 0
                and (
                    envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE == 1
                    or (
                        envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE == 2
                        and hybrid_resident_capacity > 0
                    )
                    or (
                        envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE in (4, 5)
                        and hybrid_resident_capacity > 0
                        and target_per_rank <= hybrid_resident_capacity
                    )
                ))
            if (envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE in (4, 5)
                    and hybrid_resident_capacity > 0
                    and len(previous_active_ranks) == 2 * len(active_ranks)
                    and set(active_ranks).issubset(set(previous_active_ranks))
                    and logical_num_experts % len(active_ranks) == 0):
                # Mode=4 must keep a deterministic active/cache rank chain:
                # 16->8 pairs each surviving rank with one cache rank, and
                # follow-up shrinks fold the just-exited rank's ownership into
                # its paired survivor. The generic greedy planner can produce a
                # locally balanced but incomplete logical ownership map after
                # 4->2; force the paired transfer path instead.
                use_paired_redundant_transfer = True
            prefer_preloaded_local_slots = (
                envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE == 1
                and effective_global_redundant > 0
            )
            inactive_to_active_rank: dict[int, int] = {}
            inactive_ranks = sorted(
                rank for rank in previous_active_ranks
                if rank not in active_rank_to_idx)
            if len(inactive_ranks) != len(active_ranks):
                use_paired_zero_redundancy = False
                use_paired_redundant_transfer = False
            elif use_paired_zero_redundancy:
                inactive_to_active_rank = {
                    inactive_rank: active_ranks[idx]
                    for idx, inactive_rank in enumerate(inactive_ranks)
                }
            if trace_module and payload_planning_diag:
                logger.info(
                    "Elastic shrink payload branch decision: rank=%s layer=%s "
                    "module_idx=%s exec_mode=%s previous_active_ranks=%s "
                    "active_ranks=%s inactive_ranks=%s target_per_rank=%s "
                    "global_redundant=%s effective_redundant=%s "
                    "inferred_loaded_redundant=%s loaded_total=%s "
                    "resident_total=%s hybrid_capacity=%s "
                    "use_zero=%s use_redundant=%s prefer_preloaded=%s "
                    "logical_divisible=%s active_subset=%s paired_count=%s",
                    current_rank,
                    module.layer_idx,
                    payload_module_count,
                    int(envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE),
                    previous_active_ranks,
                    active_ranks,
                    inactive_ranks,
                    target_per_rank,
                    raw_global_redundant,
                    effective_global_redundant,
                    inferred_loaded_redundant,
                    gathered_loaded_total,
                    gathered_resident_total,
                    hybrid_resident_capacity,
                    use_paired_zero_redundancy,
                    use_paired_redundant_transfer,
                    prefer_preloaded_local_slots,
                    logical_num_experts % len(active_ranks) == 0,
                    set(active_ranks).issubset(set(previous_active_ranks)),
                    len(previous_active_ranks) == 2 * len(active_ranks),
                )
            if (use_paired_zero_redundancy and not logged_pairing_summary
                    and current_rank == active_ranks[0]
                    and module.layer_idx == 0):
                pass  # debug log removed
                logged_pairing_summary = True

            if (envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE in (4, 5)
                    and hybrid_resident_capacity > 0
                    and len(previous_active_ranks) == 2 * len(active_ranks)
                    and len(inactive_ranks) == len(active_ranks)
                    and set(active_ranks).issubset(set(previous_active_ranks))
                    and logical_num_experts % len(active_ranks) == 0):
                ordered_assignments: list[list[tuple[int, int]]] = []
                runtime_log2phy_cpu = torch.full((logical_num_experts, ),
                                                 -1,
                                                 dtype=torch.int32)
                dense_offset = 0
                assigned_all: list[int] = []

                def _owned_experts_for_rank(rank: int) -> list[int]:
                    owned = list(gathered_mode4_owned_by_rank.get(int(rank), []))
                    if owned:
                        return owned
                    pairs = sorted(
                        ((expert_id, int(local_slot))
                         for expert_id, local_slot in enumerate(
                             gathered_loaded_maps_by_rank[int(rank)].tolist())
                         if int(local_slot) >= 0),
                        key=lambda item: item[1],
                    )
                    return [int(expert_id) for expert_id, _local_slot in pairs]

                pairing_by_active = {
                    int(active_rank): int(inactive_ranks[idx])
                    for idx, active_rank in enumerate(active_ranks)
                }

                for rank_idx, active_rank in enumerate(active_ranks):
                    active_rank = int(active_rank)
                    inactive_rank = pairing_by_active[active_rank]
                    active_owned = _owned_experts_for_rank(active_rank)
                    inactive_owned = _owned_experts_for_rank(inactive_rank)
                    active_primary_slots = {
                        expert_id: int(local_slot)
                        for expert_id, local_slot in enumerate(
                            gathered_resident_maps_by_rank[active_rank].tolist())
                        if 0 <= int(local_slot) < hybrid_resident_capacity
                    }
                    active_primary = [
                        expert_id for expert_id, _local_slot in sorted(
                            active_primary_slots.items(),
                            key=lambda item: item[1])
                        if expert_id in set(active_owned)
                    ]
                    active_primary_set = set(active_primary)
                    active_remote_owned = [
                        int(expert_id) for expert_id in active_owned
                        if int(expert_id) not in active_primary_set
                    ]
                    target_owned = (
                        active_primary + active_remote_owned +
                        [int(expert_id) for expert_id in inactive_owned
                         if int(expert_id) not in set(active_owned)])
                    if len(target_owned) != target_per_rank:
                        raise RuntimeError(
                            "Mode4 paired cascade shrink produced unexpected "
                            f"owned count at layer={module.layer_idx}: "
                            f"active_rank={active_rank} inactive_rank={inactive_rank} "
                            f"owned={len(target_owned)} target={target_per_rank} "
                            f"active_owned={len(active_owned)} "
                            f"inactive_owned={len(inactive_owned)}")

                    rank_assignments: list[tuple[int, int]] = []
                    for expert_id in target_owned:
                        expert_id = int(expert_id)
                        if expert_id in active_primary_slots:
                            rank_assignments.append(
                                (expert_id, int(active_primary_slots[expert_id])))
                            continue
                        base_rank = (
                            active_rank if expert_id in set(active_owned)
                            else inactive_rank)
                        fallback_slot = int(
                            gathered_loaded_maps_by_rank[base_rank][expert_id].
                            item())
                        if fallback_slot < 0:
                            fallback_slot = int(
                                gathered_resident_maps_by_rank[base_rank][
                                    expert_id].item())
                        remote_source_rank, source_slot = _resolve_mode4_npu_source(
                            base_rank, expert_id, fallback_slot)
                        if remote_source_rank == active_rank and (
                                0 <= source_slot < hybrid_resident_capacity):
                            rank_assignments.append((expert_id, int(source_slot)))
                        else:
                            rank_assignments.append((expert_id, -1))
                            cpu_import_source_rank[expert_id] = int(base_rank)
                            cpu_import_target_rank[expert_id] = active_rank
                            mode4_remote_source_rank[expert_id] = int(
                                remote_source_rank)
                            remote_import_source_slot[expert_id] = int(source_slot)

                    assignments[rank_idx] = rank_assignments
                    ordered_assignments.append(rank_assignments)
                    assigned_counts[rank_idx] = len(rank_assignments)
                    assigned_all.extend(expert_id for expert_id, _ in rank_assignments)
                    for local_slot, (expert_id, _source_local_id) in enumerate(
                            rank_assignments):
                        runtime_log2phy_cpu[int(expert_id)] = dense_offset + local_slot
                    dense_offset += len(rank_assignments)

                if (len(assigned_all) != logical_num_experts
                        or len(set(assigned_all)) != logical_num_experts
                        or bool(torch.any(runtime_log2phy_cpu < 0).item())):
                    missing = [
                        expert_id for expert_id in range(logical_num_experts)
                        if int(runtime_log2phy_cpu[expert_id].item()) < 0
                    ][:16]
                    duplicates = sorted({
                        expert_id
                        for expert_id in assigned_all
                        if assigned_all.count(expert_id) > 1
                    })[:16]
                    raise RuntimeError(
                        "Mode4 paired cascade shrink must cover every logical "
                        f"expert exactly once at layer={module.layer_idx}: "
                        f"assigned={len(assigned_all)} "
                        f"unique={len(set(assigned_all))} "
                        f"missing_head={missing} duplicate_head={duplicates}")

                mode5_import_candidate_experts = {
                    int(expert_id)
                    for rank_assignments in ordered_assignments
                    for expert_id, local_id in rank_assignments
                    if int(local_id) < 0
                }

                (mode5_remote_experts,
                 mode5_cpu_import_experts,
                 cpu_import_source_rank) = _finalize_mode5_import_partition(
                     cpu_import_source_rank,
                     cpu_import_target_rank,
                     remote_import_source_slot,
                     mode4_remote_source_rank,
                     mode5_import_candidate_experts)
                module_store_start_t = time.perf_counter()
                self._lossless_shrink_payload[module.layer_idx] = {
                    "assignments": assignments,
                    "ordered_assignments": ordered_assignments,
                    "runtime_log2phy_cpu": runtime_log2phy_cpu,
                    "cpu_import_source_rank": cpu_import_source_rank,
                    "cpu_import_target_rank": cpu_import_target_rank,
                    "mode4_remote_source_rank": mode4_remote_source_rank,
                    "remote_import_source_slot": remote_import_source_slot,
                    "target_per_rank": target_per_rank,
                    "mode5_remote_experts": sorted(mode5_remote_experts),
                    "mode5_cpu_import_experts": sorted(mode5_cpu_import_experts),
                }
                payload_store_ms += (
                    time.perf_counter() - module_store_start_t) * 1000.0
                if module.layer_idx == 0 and current_rank == active_ranks[0]:
                    logger.info(
                        "Mode4 paired cascade shrink plan: rank=%s active_ranks=%s inactive_ranks=%s target_per_rank=%s remote_imports=%s assignment_counts=%s",
                        current_rank,
                        active_ranks,
                        inactive_ranks,
                        target_per_rank,
                        len(cpu_import_source_rank),
                        assigned_counts,
                    )
                continue

            if use_paired_redundant_transfer:
                if trace_module:
                    logger.info(
                        "Elastic shrink payload paired planning branch: rank=%s "
                        "layer=%s module_idx=%s active_ranks=%s inactive_ranks=%s "
                        "target_per_rank=%s redundant=%s",
                        current_rank, module.layer_idx, payload_module_count,
                        active_ranks, inactive_ranks, target_per_rank,
                        effective_global_redundant)
                ordered_assignments: list[list[tuple[int, int]]] = []
                # Keep this planning path in plain Python.  The paired
                # redundant branch runs before any payload tensor transfer;
                # avoiding incidental torch ops here makes failures easier to
                # attribute to the real communication or import stage.
                runtime_log2phy_values = [-1 for _ in range(logical_num_experts)]
                dense_offset = 0
                active_runtime_slots_by_rank: dict[int, dict[int, int]] = {}
                active_free_slots_by_rank: dict[int, list[int]] = {}
                inactive_runtime_pairs_by_rank: dict[int, list[tuple[int, int]]] = {}
                active_free_count_by_rank: dict[int, int] = {}
                inactive_export_count_by_rank: dict[int, int] = {}
                paired_prefilled_hits = 0
                loaded_maps_list_by_rank = {
                    rank: [int(value) for value in tensor.tolist()]
                    for rank, tensor in gathered_loaded_maps_by_rank.items()
                }
                resident_maps_list_by_rank = {
                    rank: [int(value) for value in tensor.tolist()]
                    for rank, tensor in gathered_resident_maps_by_rank.items()
                }

                for active_rank in active_ranks:
                    active_runtime_slots = {
                        expert_id: int(local_slot)
                        for expert_id, local_slot in enumerate(
                            resident_maps_list_by_rank[active_rank])
                        if int(local_slot) >= 0
                    }
                    active_slot_values = sorted(active_runtime_slots.values())
                    expected_active_slots = list(range(len(active_slot_values)))
                    if active_slot_values != expected_active_slots:
                        raise RuntimeError(
                            "Paired redundant shrink requires active resident "
                            f"slots to stay prefix-contiguous at layer={module.layer_idx}: "
                            f"rank={active_rank} slots={active_slot_values} "
                            f"expected={expected_active_slots}")
                    free_loaded_slots = list(
                        range(len(active_slot_values), target_per_rank))
                    active_runtime_slots_by_rank[active_rank] = active_runtime_slots
                    active_free_slots_by_rank[active_rank] = free_loaded_slots
                    active_free_count_by_rank[active_rank] = len(free_loaded_slots)
                if trace_module:
                    logger.info(
                        "Elastic shrink payload paired active slots ready: rank=%s "
                        "layer=%s module_idx=%s active_free=%s",
                        current_rank, module.layer_idx, payload_module_count,
                        active_free_count_by_rank)

                for inactive_rank in inactive_ranks:
                    inactive_runtime_pairs = sorted(
                        ((expert_id, int(local_slot))
                         for expert_id, local_slot in enumerate(
                             resident_maps_list_by_rank[inactive_rank])
                         if int(local_slot) >= 0),
                        key=lambda item: item[1],
                    )
                    inactive_runtime_pairs_by_rank[
                        inactive_rank] = inactive_runtime_pairs
                    inactive_export_count_by_rank[inactive_rank] = len(
                        inactive_runtime_pairs)
                if trace_module:
                    logger.info(
                        "Elastic shrink payload paired inactive slots ready: rank=%s "
                        "layer=%s module_idx=%s inactive_exports=%s",
                        current_rank, module.layer_idx, payload_module_count,
                        inactive_export_count_by_rank)

                if (sum(active_free_count_by_rank.values()) != sum(
                        inactive_export_count_by_rank.values())):
                    raise RuntimeError(
                        "Paired redundant shrink requires total active free "
                        "slots to match total exiting resident experts at "
                        f"layer={module.layer_idx}: free_total="
                        f"{sum(active_free_count_by_rank.values())} "
                        f"export_total={sum(inactive_export_count_by_rank.values())}")

                candidate_active_by_inactive: dict[int, list[int]] = {}
                for inactive_rank, export_count in (
                        inactive_export_count_by_rank.items()):
                    candidate_active_by_inactive[inactive_rank] = [
                        active_rank for active_rank, free_count in
                        active_free_count_by_rank.items() if free_count == export_count
                    ]

                pairing_by_inactive: dict[int, int] = {}
                used_active_ranks: set[int] = set()
                ordered_inactive_ranks = sorted(
                    inactive_ranks,
                    key=lambda rank: (len(candidate_active_by_inactive[rank]),
                                      -inactive_export_count_by_rank[rank], rank))

                def _pair_rank(idx: int) -> bool:
                    if idx >= len(ordered_inactive_ranks):
                        return True
                    inactive_rank = ordered_inactive_ranks[idx]
                    for active_rank in sorted(
                            candidate_active_by_inactive[inactive_rank]):
                        if active_rank in used_active_ranks:
                            continue
                        pairing_by_inactive[inactive_rank] = active_rank
                        used_active_ranks.add(active_rank)
                        if _pair_rank(idx + 1):
                            return True
                        used_active_ranks.remove(active_rank)
                        del pairing_by_inactive[inactive_rank]
                    return False

                if not _pair_rank(0):
                    raise RuntimeError(
                        "Paired redundant shrink could not build a one-to-one "
                        f"matching at layer={module.layer_idx}: "
                        f"active_free_count_by_rank={active_free_count_by_rank} "
                        f"inactive_export_count_by_rank={inactive_export_count_by_rank}")

                pairing_by_active = {
                    active_rank: inactive_rank
                    for inactive_rank, active_rank in pairing_by_inactive.items()
                }
                if trace_module:
                    logger.info(
                        "Elastic shrink payload paired matching ready: rank=%s "
                        "layer=%s module_idx=%s pairing_by_inactive=%s",
                        current_rank, module.layer_idx, payload_module_count,
                        pairing_by_inactive)

                for pair_idx, active_rank in enumerate(active_ranks):
                    inactive_rank = pairing_by_active.get(active_rank)
                    if inactive_rank is None:
                        raise RuntimeError(
                            "Paired redundant shrink missing inactive partner "
                            f"at layer={module.layer_idx}: rank={active_rank}")
                    active_runtime_slots = active_runtime_slots_by_rank[active_rank]
                    inactive_runtime_pairs = inactive_runtime_pairs_by_rank[
                        inactive_rank]
                    free_loaded_slots = active_free_slots_by_rank[active_rank]
                    if len(free_loaded_slots) != len(inactive_runtime_pairs):
                        raise RuntimeError(
                            "Paired redundant shrink found mismatched free/paired "
                            f"slots at layer={module.layer_idx}: "
                            f"active_rank={active_rank} inactive_rank={inactive_rank} "
                            f"free_loaded_slots={len(free_loaded_slots)} "
                            f"paired_runtime={len(inactive_runtime_pairs)}")

                    ordered_rank_assignments: list[Optional[tuple[int, int]]] = [
                        None for _ in range(target_per_rank)
                    ]
                    for expert_id, local_slot in active_runtime_slots.items():
                        ordered_rank_assignments[local_slot] = (
                            int(expert_id), int(local_slot))
                    for free_slot, (expert_id, inactive_local_slot) in zip(
                            free_loaded_slots, inactive_runtime_pairs):
                        prefilled_loaded_slot = int(
                            loaded_maps_list_by_rank[active_rank][int(expert_id)])
                        if int(prefilled_loaded_slot) == int(free_slot):
                            ordered_rank_assignments[free_slot] = (
                                int(expert_id), int(prefilled_loaded_slot))
                            paired_prefilled_hits += 1
                            continue
                        remote_source_rank, source_slot = _resolve_mode4_npu_source(
                            inactive_rank, int(expert_id),
                            int(inactive_local_slot))
                        ordered_rank_assignments[free_slot] = (
                            int(expert_id), -1)
                        cpu_import_source_rank[int(expert_id)] = int(inactive_rank)
                        cpu_import_target_rank[int(expert_id)] = active_rank
                        mode4_remote_source_rank[int(expert_id)] = int(
                            remote_source_rank)
                        remote_import_source_slot[int(expert_id)] = source_slot

                    if any(item is None for item in ordered_rank_assignments):
                        raise RuntimeError(
                            "Paired redundant shrink left unassigned local slots "
                            f"at layer={module.layer_idx}: rank={active_rank}")
                    finalized_assignments = [
                        item for item in ordered_rank_assignments if item is not None
                    ]
                    assignments[pair_idx] = finalized_assignments
                    ordered_assignments.append(finalized_assignments)
                    assigned_counts[pair_idx] = len(finalized_assignments)
                    for local_slot, (expert_id, _) in enumerate(
                            finalized_assignments):
                        runtime_log2phy_values[int(
                            expert_id)] = dense_offset + local_slot
                    dense_offset += len(finalized_assignments)
                if trace_module:
                    logger.info(
                        "Elastic shrink payload paired assignments ready: rank=%s "
                        "layer=%s module_idx=%s assigned_counts=%s "
                        "cpu_imports=%s",
                        current_rank, module.layer_idx, payload_module_count,
                        assigned_counts, len(cpu_import_source_rank))

                unique_runtime_slots = set(runtime_log2phy_values)
                if (len(unique_runtime_slots) != logical_num_experts
                        or any(value < 0 for value in runtime_log2phy_values)):
                    raise RuntimeError(
                        f"layer={module.layer_idx}: unique="
                        f"{len(unique_runtime_slots)} "
                        f"logical={logical_num_experts}")
                if trace_module:
                    logger.info(
                        "Elastic shrink payload paired runtime map validated: "
                        "rank=%s layer=%s module_idx=%s unique=%s",
                        current_rank, module.layer_idx, payload_module_count,
                        len(unique_runtime_slots))
                runtime_log2phy_cpu = torch.tensor(runtime_log2phy_values,
                                                   dtype=torch.int32)

                mode5_import_candidate_experts = {
                    int(expert_id)
                    for rank_assignments in ordered_assignments
                    for expert_id, local_id in rank_assignments
                    if int(local_id) < 0
                }
                if trace_module:
                    logger.info(
                        "Elastic shrink payload paired finalize enter: rank=%s "
                        "layer=%s module_idx=%s import_candidates=%s",
                        current_rank, module.layer_idx, payload_module_count,
                        len(mode5_import_candidate_experts))

                (mode5_remote_experts,
                 mode5_cpu_import_experts,
                 cpu_import_source_rank) = _finalize_mode5_import_partition(
                     cpu_import_source_rank,
                     cpu_import_target_rank,
                     remote_import_source_slot,
                     mode4_remote_source_rank,
                     mode5_import_candidate_experts)
                if trace_module:
                    logger.info(
                        "Elastic shrink payload paired finalize done: rank=%s "
                        "layer=%s module_idx=%s mode5_remote=%s mode5_cpu=%s "
                        "cpu_imports=%s",
                        current_rank, module.layer_idx, payload_module_count,
                        len(mode5_remote_experts), len(mode5_cpu_import_experts),
                        len(cpu_import_source_rank))
                module_store_start_t = time.perf_counter()
                self._lossless_shrink_payload[module.layer_idx] = {
                    "assignments": assignments,
                    "ordered_assignments": ordered_assignments,
                    "runtime_log2phy_cpu": runtime_log2phy_cpu,
                    "cpu_import_source_rank": cpu_import_source_rank,
                    "cpu_import_target_rank": cpu_import_target_rank,
                    "mode4_remote_source_rank": mode4_remote_source_rank,
                    "remote_import_source_slot": remote_import_source_slot,
                    "target_per_rank": target_per_rank,
                    "mode5_remote_experts": sorted(mode5_remote_experts),
                    "mode5_cpu_import_experts": sorted(mode5_cpu_import_experts),
                    "paired_prefilled_loaded_hits": paired_prefilled_hits,
                }
                payload_store_ms += (
                    time.perf_counter() - module_store_start_t) * 1000.0
                if trace_module:
                    logger.info(
                        "Elastic shrink payload module stored: rank=%s "
                        "layer=%s module_idx=%s path=paired assignments=%s "
                        "cpu_imports=%s",
                        current_rank, module.layer_idx, payload_module_count,
                        [len(items) for items in assignments],
                        len(cpu_import_source_rank))
                if module.layer_idx == 0 and current_rank == active_ranks[0]:
                    logger.info(
                        "Elastic paired redundant shrink plan: rank=%s active_ranks=%s inactive_ranks=%s target_per_rank=%s pairings=%s paired_imports=%s prefilled_hits=%s",
                        current_rank,
                        active_ranks,
                        inactive_ranks,
                        target_per_rank,
                        sorted((inactive_rank, active_rank)
                               for inactive_rank, active_rank in
                               pairing_by_inactive.items()),
                        len(cpu_import_source_rank),
                        paired_prefilled_hits,
                    )
                continue

            for expert_id in range(logical_num_experts):
                candidate_rank_indices = []
                for rank in active_ranks:
                    loaded_local_id = int(
                        gathered_loaded_maps_by_rank[rank][expert_id].item())
                    if loaded_local_id >= 0:
                        candidate_rank_indices.append(active_rank_to_idx[rank])

                if candidate_rank_indices:
                    preferred_candidates = [
                        rank_idx for rank_idx in candidate_rank_indices
                        if assigned_counts[rank_idx] < target_per_rank
                    ]
                    selected_rank_idx = -1
                    selected_world_rank = None
                    if preferred_candidates:
                        selected_rank_idx = min(
                            preferred_candidates,
                            key=lambda rank_idx:
                            (assigned_counts[rank_idx], rank_idx))
                        selected_world_rank = active_ranks[selected_rank_idx]
                    elif prefer_preloaded_local_slots:
                        underfull_rank_indices = [
                            rank_idx for rank_idx in range(len(active_ranks))
                            if assigned_counts[rank_idx] < target_per_rank
                        ]
                        if underfull_rank_indices:
                            selected_rank_idx = min(
                                underfull_rank_indices,
                                key=lambda rank_idx:
                                (assigned_counts[rank_idx], rank_idx))
                            selected_world_rank = active_ranks[selected_rank_idx]
                    if selected_rank_idx < 0 or selected_world_rank is None:
                        selected_rank_idx = min(
                            candidate_rank_indices,
                            key=lambda rank_idx:
                            (assigned_counts[rank_idx], rank_idx))
                        selected_world_rank = active_ranks[selected_rank_idx]
                    selected_resident_local_id = int(
                        gathered_resident_maps_by_rank[selected_world_rank]
                        [expert_id].item())
                    selected_loaded_local_id = int(
                        gathered_loaded_maps_by_rank[selected_world_rank]
                        [expert_id].item())
                    if (prefer_preloaded_local_slots
                            and selected_loaded_local_id >= 0):
                        selected_source_local_id = selected_loaded_local_id
                    else:
                        selected_source_local_id = selected_resident_local_id
                    mode4_needs_remote_source = (
                        envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE in (4, 5)
                        and hybrid_resident_capacity > 0
                        and int(selected_source_local_id) >= hybrid_resident_capacity
                    )
                    if mode4_needs_remote_source:
                        source_world_rank = None
                        source_slot = -1
                        # A follow-up shrink may select an expert that was
                        # logically assigned to a previously-active rank but is
                        # physically cached on an older inactive rank. Resolve
                        # through that rank's mode4 remote-source table instead
                        # of treating the active rank as a cache service.
                        for world_rank in source_ranks:
                            loaded_local_id = int(
                                gathered_loaded_maps_by_rank[world_rank][expert_id]
                                .item())
                            if loaded_local_id < 0:
                                continue
                            resolved_rank, resolved_slot = (
                                _resolve_mode4_npu_source(world_rank, expert_id,
                                                          int(loaded_local_id)))
                            if resolved_rank != selected_world_rank:
                                source_world_rank = resolved_rank
                                source_slot = resolved_slot
                                break
                        if source_world_rank is None:
                            source_world_rank, source_slot = (
                                _resolve_mode4_npu_source(selected_world_rank,
                                                          expert_id,
                                                          selected_source_local_id))
                        selected_source_local_id = -1
                        cpu_import_source_rank[expert_id] = selected_world_rank
                        cpu_import_target_rank[expert_id] = selected_world_rank
                        mode4_remote_source_rank[expert_id] = int(
                            source_world_rank)
                        remote_import_source_slot[expert_id] = source_slot
                    elif selected_source_local_id < 0:
                        cpu_source_world_rank = None
                        source_world_rank = None
                        source_slot = -1
                        for world_rank in source_ranks:
                            if world_rank == selected_world_rank:
                                continue
                            loaded_local_id = int(
                                gathered_loaded_maps_by_rank[world_rank][expert_id]
                                .item())
                            if loaded_local_id >= 0:
                                cpu_source_world_rank = world_rank
                                source_world_rank = world_rank
                                source_slot = int(loaded_local_id)
                                break
                        if source_world_rank is None:
                            cpu_source_world_rank = selected_world_rank
                            source_world_rank = selected_world_rank
                            source_slot = int(selected_loaded_local_id)
                        source_world_rank, source_slot = (
                            _resolve_mode4_npu_source(source_world_rank,
                                                      expert_id,
                                                      source_slot))
                        cpu_import_source_rank[expert_id] = int(
                            cpu_source_world_rank)
                        cpu_import_target_rank[expert_id] = selected_world_rank
                        mode4_remote_source_rank[expert_id] = int(
                            source_world_rank)
                        remote_import_source_slot[expert_id] = source_slot
                else:
                    source_world_rank = None
                    source_slot = -1
                    for world_rank in source_ranks:
                        loaded_local_id = int(
                            gathered_loaded_maps_by_rank[world_rank][expert_id].
                            item())
                        if loaded_local_id >= 0:
                            source_world_rank = world_rank
                            source_slot = int(loaded_local_id)
                            break
                    if source_world_rank is None:
                        raise RuntimeError(
                            f"expert {expert_id} at layer={module.layer_idx}. "
                            "Increase init redundancy or switch back to lossy mode."
                        )
                    if use_paired_zero_redundancy:
                        selected_world_rank = inactive_to_active_rank[
                            source_world_rank]
                        selected_rank_idx = active_rank_to_idx[
                            selected_world_rank]
                    else:
                        selected_rank_idx = min(
                            range(len(active_ranks)),
                            key=lambda rank_idx:
                            (assigned_counts[rank_idx], rank_idx))
                        selected_world_rank = active_ranks[selected_rank_idx]
                    selected_source_local_id = -1
                    cpu_source_world_rank = source_world_rank
                    source_world_rank, source_slot = _resolve_mode4_npu_source(
                        source_world_rank, expert_id, source_slot)
                    cpu_import_source_rank[expert_id] = int(cpu_source_world_rank)
                    cpu_import_target_rank[expert_id] = selected_world_rank
                    mode4_remote_source_rank[expert_id] = int(source_world_rank)
                    remote_import_source_slot[expert_id] = source_slot

                assignments[selected_rank_idx].append(
                    (expert_id, selected_source_local_id))
                assigned_counts[selected_rank_idx] += 1

            if use_paired_zero_redundancy:
                expected_local_experts = logical_num_experts // len(active_ranks)
                for rank_idx, count in enumerate(assigned_counts):
                    if count != expected_local_experts:
                        raise RuntimeError(
                            "Paired zero-redundancy shrink produced uneven "
                            f"assignment at layer={module.layer_idx}: "
                            f"rank={active_ranks[rank_idx]} count={count} "
                            f"expected={expected_local_experts}")

            ordered_assignments: list[list[tuple[int, int]]] = []
            runtime_log2phy_cpu = torch.full((logical_num_experts, ),
                                             -1,
                                             dtype=torch.int32)
            dense_offset = 0
            for rank_idx, rank in enumerate(active_ranks):
                current_runtime_slots = {
                    expert_id: int(local_slot)
                    for expert_id, local_slot in enumerate(
                        gathered_resident_maps_by_rank[rank].tolist())
                    if local_slot >= 0
                }
                rank_assignment_map = {
                    expert_id: local_id
                    for expert_id, local_id in assignments[rank_idx]
                }
                preserved_assignments = sorted(
                    [(expert_id, rank_assignment_map[expert_id])
                     for expert_id in rank_assignment_map
                     if expert_id in current_runtime_slots],
                    key=lambda item: current_runtime_slots[item[0]])
                preserved_expert_ids = {
                    expert_id for expert_id, _ in preserved_assignments
                }
                appended_assignments = sorted(
                    [(expert_id, local_id)
                     for expert_id, local_id in assignments[rank_idx]
                     if expert_id not in preserved_expert_ids],
                    key=lambda item: item[0])
                ordered_rank_assignments = (
                    preserved_assignments + appended_assignments)
                ordered_assignments.append(ordered_rank_assignments)
                for local_slot, (expert_id, _) in enumerate(
                        ordered_rank_assignments):
                    runtime_log2phy_cpu[expert_id] = dense_offset + local_slot
                dense_offset += len(ordered_rank_assignments)

            if int(torch.unique(runtime_log2phy_cpu).numel()) != logical_num_experts:
                raise RuntimeError(
                    f"layer={module.layer_idx}: unique="
                    f"{int(torch.unique(runtime_log2phy_cpu).numel())} "
                    f"logical={logical_num_experts}")

            mode5_import_candidate_experts = {
                int(expert_id)
                for rank_assignments in ordered_assignments
                for expert_id, local_id in rank_assignments
                if int(local_id) < 0
            }

            (mode5_remote_experts,
             mode5_cpu_import_experts,
             cpu_import_source_rank) = _finalize_mode5_import_partition(
                 cpu_import_source_rank,
                 cpu_import_target_rank,
                 remote_import_source_slot,
                 mode4_remote_source_rank,
                 mode5_import_candidate_experts)
            module_store_start_t = time.perf_counter()
            self._lossless_shrink_payload[module.layer_idx] = {
                "assignments": assignments,
                "ordered_assignments": ordered_assignments,
                "runtime_log2phy_cpu": runtime_log2phy_cpu,
                "cpu_import_source_rank": cpu_import_source_rank,
                "cpu_import_target_rank": cpu_import_target_rank,
                "mode4_remote_source_rank": mode4_remote_source_rank,
                "remote_import_source_slot": remote_import_source_slot,
                "target_per_rank": target_per_rank,
                "mode5_remote_experts": sorted(mode5_remote_experts),
                "mode5_cpu_import_experts": sorted(mode5_cpu_import_experts),
            }
            payload_store_ms += (
                time.perf_counter() - module_store_start_t) * 1000.0
            if trace_module:
                logger.info(
                    "Elastic shrink payload module stored: rank=%s layer=%s "
                    "module_idx=%s path=generic assignments=%s cpu_imports=%s "
                    "remote_imports=%s",
                    current_rank, module.layer_idx, payload_module_count,
                    [len(items) for items in assignments],
                    len(cpu_import_source_rank),
                    len(mode4_remote_source_rank))

        if current_rank == source_ranks[0] and payload_module_count > 0:
            logger.info(
                "Elastic shrink payload breakdown: rank=%s active_ranks=%s modules=%s barrier_ms=%.2f metadata_gather_ms=%.2f remote_state_gather_ms=%.2f store_ms=%.2f total_ms=%.2f",
                current_rank,
                active_ranks,
                payload_module_count,
                payload_barrier_ms,
                payload_metadata_gather_ms,
                payload_remote_state_gather_ms,
                payload_store_ms,
                payload_barrier_ms + payload_metadata_gather_ms +
                payload_remote_state_gather_ms + payload_store_ms)

    def _get_lossless_hybrid_import_chunk_size(self, module=None) -> int:
        chunk_size = int(
            envs_ascend.VLLM_ASCEND_LOSSLESS_HYBRID_IMPORT_CHUNK_EXPERTS)
        module_mode = (int(getattr(module, "elastic_execution_mode", 0))
                       if module is not None else 0)
        if module_mode == 5 and chunk_size == 1:
            # Mode5 keeps correctness by splitting CPU/NPU sources, but
            # per-expert CPU P2P chunks burn a lot of host-side handshake time.
            # When the generic knob is left at its conservative default, use a
            # modest mode5-specific batch size to amortize sends without
            # exploding temporary CPU staging memory.
            chunk_size = max(
                1,
                int(
                    os.getenv("VLLM_ASCEND_MODE5_HYBRID_IMPORT_CHUNK_EXPERTS",
                              "4")))
        return max(1, chunk_size)

    def _iter_lossless_hybrid_import_chunks(
            self, expert_ids: list[int], module=None) -> list[list[int]]:
        chunk_size = self._get_lossless_hybrid_import_chunk_size(module)
        return [
            expert_ids[idx:idx + chunk_size]
            for idx in range(0, len(expert_ids), chunk_size)
        ]

    def _export_lossless_expert_cpu_weight_batch(
            self, module,
            expert_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        if not expert_ids:
            w13_tail_shape = tuple(module.w13_weight.shape[1:])
            w2_tail_shape = tuple(module.w2_weight.shape[1:])
            return (torch.empty((0, ) + w13_tail_shape,
                                device="cpu",
                                dtype=module.w13_weight.dtype),
                    torch.empty((0, ) + w2_tail_shape,
                                device="cpu",
                                dtype=module.w2_weight.dtype))
        if hasattr(module, "export_lossless_expert_cpu_weights"):
            cpu_weights = module.export_lossless_expert_cpu_weights(
                [int(expert_id) for expert_id in expert_ids])
            missing_ids = [
                int(expert_id) for expert_id in expert_ids
                if int(expert_id) not in cpu_weights
            ]
            if missing_ids:
                raise RuntimeError(
                    "CPU export did not return all requested experts at "
                    f"layer={module.layer_idx}: missing={missing_ids[:16]} "
                    f"count={len(missing_ids)} requested={len(expert_ids)}")
            batch_w13 = torch.stack(
                [cpu_weights[int(expert_id)][0] for expert_id in expert_ids],
                dim=0).contiguous()
            batch_w2 = torch.stack(
                [cpu_weights[int(expert_id)][1] for expert_id in expert_ids],
                dim=0).contiguous()
            return batch_w13, batch_w2
        if hasattr(module, "ensure_lossless_cpu_shadow"):
            module.ensure_lossless_cpu_shadow()
        source_w13 = getattr(module, "lossless_cpu_w13_weight", None)
        source_w2 = getattr(module, "lossless_cpu_w2_weight", None)
        if source_w13 is None or source_w2 is None:
            source_w13 = module.w13_weight.detach().cpu()
            source_w2 = module.w2_weight.detach().cpu()
        cpu_shadow_slots = getattr(module, "lossless_cpu_shadow_local_slots", {})
        local_slots: list[int] = []
        missing_cpu_shadow_ids: list[int] = []
        if cpu_shadow_slots:
            for expert_id in expert_ids:
                cpu_slot = cpu_shadow_slots.get(int(expert_id))
                if cpu_slot is None:
                    missing_cpu_shadow_ids.append(int(expert_id))
                    continue
                local_slots.append(int(cpu_slot))
            if missing_cpu_shadow_ids:
                raise RuntimeError(
                    "CPU export requested experts that are not present in the "
                    f"CPU shadow at layer={module.layer_idx}: "
                    f"missing={missing_cpu_shadow_ids[:16]} "
                    f"count={len(missing_cpu_shadow_ids)} "
                    f"cpu_shadow_rows={int(source_w13.shape[0])}. "
                    "For mode=5 this usually means remote-NPU experts leaked "
                    "into the CPU import payload.")
        else:
            export_map = (
                module.loaded_expert_map
                if getattr(module, "loaded_expert_map", None) is not None
                else module.expert_map)
            if export_map is None:
                raise RuntimeError(
                    f"Missing export_map at layer={module.layer_idx}.")
            local_slots = [
                int(export_map[int(expert_id)].item()) for expert_id in expert_ids
            ]
        if any(local_slot < 0 for local_slot in local_slots):
            raise RuntimeError(
                f"Invalid CPU export slot at layer={module.layer_idx}: "
                f"expert_ids={expert_ids} local_slots={local_slots}")
        max_slot = max(local_slots) if local_slots else -1
        if (max_slot >= int(source_w13.shape[0])
                or max_slot >= int(source_w2.shape[0])):
            raise RuntimeError(
                "CPU export slot exceeds available CPU shadow rows at "
                f"layer={module.layer_idx}: expert_ids={expert_ids[:16]} "
                f"local_slots={local_slots[:16]} max_slot={max_slot} "
                f"w13_rows={int(source_w13.shape[0])} "
                f"w2_rows={int(source_w2.shape[0])}.")
        export_index = torch.tensor(local_slots, device="cpu", dtype=torch.long)
        return (source_w13.index_select(0, export_index).contiguous(),
                source_w2.index_select(0, export_index).contiguous())

    def _export_lossless_expert_cpu_weight_dict(
            self, module,
            expert_ids: list[int]) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        if not expert_ids:
            return {}
        ordered_ids = [int(expert_id) for expert_id in expert_ids]
        if hasattr(module, "export_lossless_expert_cpu_weights"):
            cpu_weights = module.export_lossless_expert_cpu_weights(ordered_ids)
            missing_ids = [
                expert_id for expert_id in ordered_ids if expert_id not in cpu_weights
            ]
            if missing_ids:
                raise RuntimeError(
                    "CPU export did not return all requested experts at "
                    f"layer={module.layer_idx}: missing={missing_ids[:16]} "
                    f"count={len(missing_ids)} requested={len(ordered_ids)}")
            return {
                expert_id: cpu_weights[expert_id]
                for expert_id in ordered_ids
            }
        batch_w13, batch_w2 = self._export_lossless_expert_cpu_weight_batch(
            module, ordered_ids)
        return {
            expert_id: (batch_w13[idx].detach(), batch_w2[idx].detach())
            for idx, expert_id in enumerate(ordered_ids)
        }

    def _get_lossless_hybrid_cpu_p2p_send_buffers(
            self, module, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        cache = getattr(self, "_lossless_hybrid_cpu_p2p_send_buffer_cache", None)
        if cache is None:
            cache = {}
            self._lossless_hybrid_cpu_p2p_send_buffer_cache = cache
        key = (
            int(getattr(module, "layer_idx", -1)),
            int(rows),
            tuple(module.w13_weight.shape[1:]),
            tuple(module.w2_weight.shape[1:]),
            str(module.w13_weight.dtype),
            str(module.w2_weight.dtype),
        )
        cached = cache.get(key)
        if cached is None:
            cached = (
                torch.empty((rows, ) + tuple(module.w13_weight.shape[1:]),
                            device="cpu",
                            dtype=module.w13_weight.dtype),
                torch.empty((rows, ) + tuple(module.w2_weight.shape[1:]),
                            device="cpu",
                            dtype=module.w2_weight.dtype),
            )
            cache[key] = cached
        return cached

    def _get_lossless_hybrid_cpu_p2p_recv_buffers(
            self, module, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        cache = getattr(self, "_lossless_hybrid_cpu_p2p_recv_buffer_cache", None)
        if cache is None:
            cache = {}
            self._lossless_hybrid_cpu_p2p_recv_buffer_cache = cache
        key = (
            int(getattr(module, "layer_idx", -1)),
            int(rows),
            tuple(module.w13_weight.shape[1:]),
            tuple(module.w2_weight.shape[1:]),
            str(module.w13_weight.dtype),
            str(module.w2_weight.dtype),
        )
        cached = cache.get(key)
        if cached is None:
            cached = (
                torch.empty((rows, ) + tuple(module.w13_weight.shape[1:]),
                            device="cpu",
                            dtype=module.w13_weight.dtype),
                torch.empty((rows, ) + tuple(module.w2_weight.shape[1:]),
                            device="cpu",
                            dtype=module.w2_weight.dtype),
            )
            cache[key] = cached
        return cached

    def _use_lossless_hybrid_cpu_p2p_flat_buffer(self, module) -> bool:
        # This experiment regressed rebuild time badly enough to outweigh the
        # modest preload savings. Keep the helper dormant until a better
        # implementation is available.
        return False

    def _get_lossless_hybrid_cpu_p2p_flat_send_buffers(
            self, module, rows: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cache = getattr(self, "_lossless_hybrid_cpu_p2p_flat_send_buffer_cache",
                        None)
        if cache is None:
            cache = {}
            self._lossless_hybrid_cpu_p2p_flat_send_buffer_cache = cache
        w13_shape = (rows, ) + tuple(module.w13_weight.shape[1:])
        w2_shape = (rows, ) + tuple(module.w2_weight.shape[1:])
        w13_numel = int(math.prod(w13_shape))
        w2_numel = int(math.prod(w2_shape))
        key = (
            int(getattr(module, "layer_idx", -1)),
            int(rows),
            tuple(module.w13_weight.shape[1:]),
            tuple(module.w2_weight.shape[1:]),
            str(module.w13_weight.dtype),
            str(module.w2_weight.dtype),
        )
        cached = cache.get(key)
        if cached is None:
            flat = torch.empty((w13_numel + w2_numel, ),
                               device="cpu",
                               dtype=module.w13_weight.dtype)
            send_w13 = flat[:w13_numel].view(w13_shape)
            send_w2 = flat[w13_numel:w13_numel + w2_numel].view(w2_shape)
            cached = (flat, send_w13, send_w2)
            cache[key] = cached
        return cached

    def _get_lossless_hybrid_cpu_p2p_flat_recv_buffers(
            self, module, rows: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cache = getattr(self, "_lossless_hybrid_cpu_p2p_flat_recv_buffer_cache",
                        None)
        if cache is None:
            cache = {}
            self._lossless_hybrid_cpu_p2p_flat_recv_buffer_cache = cache
        w13_shape = (rows, ) + tuple(module.w13_weight.shape[1:])
        w2_shape = (rows, ) + tuple(module.w2_weight.shape[1:])
        w13_numel = int(math.prod(w13_shape))
        w2_numel = int(math.prod(w2_shape))
        key = (
            int(getattr(module, "layer_idx", -1)),
            int(rows),
            tuple(module.w13_weight.shape[1:]),
            tuple(module.w2_weight.shape[1:]),
            str(module.w13_weight.dtype),
            str(module.w2_weight.dtype),
        )
        cached = cache.get(key)
        if cached is None:
            flat = torch.empty((w13_numel + w2_numel, ),
                               device="cpu",
                               dtype=module.w13_weight.dtype)
            recv_w13 = flat[:w13_numel].view(w13_shape)
            recv_w2 = flat[w13_numel:w13_numel + w2_numel].view(w2_shape)
            cached = (flat, recv_w13, recv_w2)
            cache[key] = cached
        return cached

    def _mode4_fetch_remote_experts_to_slot(
            self,
            layer,
            remote_assignments: list[tuple[int, int, int, int]],
            dst_w13: torch.Tensor,
            dst_w2: torch.Tensor,
            *,
            timing_events: Optional[dict[str, object]] = None,
            async_copy: bool = False) -> None:
        if not remote_assignments:
            return
        world_group = get_world_group()
        cpu_group = world_group.cpu_group
        device_group = world_group.device_group
        assignments_by_rank: dict[int, list[tuple[int, int, int]]] = {}
        request_tag = 0
        assignment_rows: list[tuple[int, int, int, int, int]] = []
        for assignment in remote_assignments:
            if len(assignment) == 5:
                slot_idx, remote_rank, remote_slot, expert_id, layer_idx = assignment
            else:
                slot_idx, remote_rank, remote_slot, expert_id = assignment
                layer_idx = int(getattr(layer, "layer_idx", 0))
            assignment_rows.append((int(slot_idx), int(remote_rank),
                                    int(remote_slot), int(expert_id),
                                    int(layer_idx)))
        for slot_idx, remote_rank, remote_slot, expert_id, layer_idx in assignment_rows:
            assignments_by_rank.setdefault(int(remote_rank), []).append(
                (int(slot_idx), int(remote_slot), int(expert_id),
                 int(layer_idx)))
        remote_items = list(sorted(assignments_by_rank.items()))
        execution_mode = int(getattr(layer, "elastic_execution_mode", 4))
        # Mode5 has multiple remote cache ranks once the active group shrinks
        # below 8. Serial fetch can deadlock because every owner waits for one
        # HCCL payload before issuing the next cache-rank request. Keep all
        # remote requests/recvs in flight so cache ranks can make progress
        # independently.
        parallel_remote_fetch_default = "1"
        parallel_remote_fetch_env = (
            "VLLM_ASCEND_MODE5_PARALLEL_REMOTE_FETCH"
            if execution_mode == 5 else "VLLM_ASCEND_MODE4_PARALLEL_REMOTE_FETCH")
        parallel_remote_fetch = (
            len(remote_items) > 1
            and os.getenv(parallel_remote_fetch_env,
                          parallel_remote_fetch_default).lower()
            in ("1", "true", "yes", "on"))
        pending_recvs: list[tuple[object, torch.Tensor, int,
                                  list[tuple[int, int, int, int]]]] = []
        pending_control_msgs: list[tuple[int, list[tuple[int, int, int, int]],
                                         list[object], torch.Tensor]] = []
        request_cache = getattr(self, "_mode4_remote_request_buffer_cache",
                                None)
        if request_cache is None:
            request_cache = {}
            self._mode4_remote_request_buffer_cache = request_cache
        for remote_rank, assignments in remote_items:
            fetch_log_key = (
                int(execution_mode),
                int(getattr(layer, "layer_idx", -1)),
                tuple(sorted(int(rank) for rank in assignments_by_rank)),
                int(len(remote_assignments)),
            )
            begin_logged = getattr(self, "_mode4_fetch_begin_logged_keys",
                                   set())
            if (getattr(layer, "layer_idx", -1) == 0
                    and fetch_log_key not in begin_logged):
                logger.info(
                    "Mode%s remote-NPU double-buffer fetch begin: rank=%s layer=%s remote_rank=%s remote_experts=%s remote_rank_count=%s parallel=%s env=%s",
                    execution_mode,
                    self.rank,
                    getattr(layer, "layer_idx", -1),
                    remote_rank,
                    len(assignments),
                    len(remote_items),
                    int(parallel_remote_fetch),
                    parallel_remote_fetch_env,
                )
                begin_logged.add(fetch_log_key)
                self._mode4_fetch_begin_logged_keys = begin_logged
            request_rows = len(assignments)
            request_cols = 3
            if (execution_mode == 5
                    and _mode5_single_control_message_remote()):
                # Mode5 requests are always 3-column rows. Collapse shape and
                # payload into a single CPU control message to reduce host-side
                # send/wait overhead per remote cache rank.
                if int(request_rows) > 128:
                    raise RuntimeError(
                        "Mode5 remote request exceeds fixed control capacity: "
                        f"rows={int(request_rows)} max_rows=128 "
                        f"layer={getattr(layer, 'layer_idx', -1)} "
                        f"remote_rank={remote_rank}")
                request = torch.tensor(
                    [[int(layer_idx), int(remote_slot), int(expert_id)]
                     for _slot_idx, remote_slot, expert_id, layer_idx in
                     assignments],
                    device="cpu",
                    dtype=torch.int64,
                )
                control = _mode4_get_request_cpu_buffer(
                    request_cache,
                    ("control_send", int(remote_rank), 129, request_cols),
                    129,
                    request_cols,
                )
                control.zero_()
                control[0, 0] = int(request_rows)
                control[0, 1] = int(request_cols)
                control[1:1 + int(request.shape[0])].copy_(
                    request, non_blocking=False)
                cpu_send_reqs = [
                    torch.distributed.isend(control,
                                            dst=remote_rank,
                                            group=cpu_group,
                                            tag=request_tag)
                ]
            else:
                request_key = ("request", int(remote_rank), request_rows,
                               request_cols)
                request = _mode4_get_request_cpu_buffer(request_cache,
                                                        request_key,
                                                        request_rows,
                                                        request_cols)
                request_src = _mode4_build_request_cpu_tensor(
                    assignments, mode5_assignments=True)
                request.copy_(request_src, non_blocking=False)
                shape = torch.tensor([int(request.shape[0]),
                                      int(request.shape[1])],
                                     device="cpu",
                                     dtype=torch.int64)
                cpu_send_reqs = [
                    torch.distributed.isend(shape,
                                            dst=remote_rank,
                                            group=cpu_group,
                                            tag=request_tag),
                    torch.distributed.isend(request,
                                            dst=remote_rank,
                                            group=cpu_group,
                                            tag=request_tag),
                ]
            recv_cache = self._mode4_remote_recv_buffer_cache
            rows = len(assignments)
            recv_key_flat = ("recv_flat", remote_rank,
                             _mode4_flat_payload_signature(
                                 dst_w13, dst_w2, rows))
            recv_flat = _mode4_get_flat_payload(recv_cache, recv_key_flat,
                                                dst_w13, dst_w2, rows)
            pending_control_msgs.append((int(remote_rank), assignments,
                                         cpu_send_reqs, recv_flat))
        # Keep stage-8/4 build-sources behavior intact while avoiding an
        # unnecessary global barrier on owner-side control sends. We only need
        # per-rank ordering between "control send for rank R" and
        # "payload recv for rank R"; earlier/later ranks do not need to wait on
        # each other before posting device irecv.
        request_logged = getattr(self, "_mode4_fetch_request_logged_keys",
                                 set())
        pending_waited_recvs: list[tuple[object, torch.Tensor, int,
                                         list[tuple[int, int, int, int]]]] = []
        for remote_rank, assignments, cpu_send_reqs, recv_flat in pending_control_msgs:
            for req in cpu_send_reqs:
                req.wait()
            request_log_key = fetch_log_key + (int(remote_rank), )
            if (getattr(layer, "layer_idx", -1) == 0
                    and request_log_key not in request_logged):
                logger.info(
                    "Mode%s remote-NPU double-buffer request sent: rank=%s layer=%s remote_rank=%s remote_experts=%s remote_rank_count=%s parallel=%s",
                    execution_mode,
                    self.rank,
                    getattr(layer, "layer_idx", -1),
                    remote_rank,
                    len(assignments),
                    len(remote_items),
                    int(parallel_remote_fetch),
                )
                request_logged.add(request_log_key)
                self._mode4_fetch_request_logged_keys = request_logged
            req_flat = torch.distributed.irecv(recv_flat,
                                               src=remote_rank,
                                               group=device_group)
            pending_waited_recvs.append((req_flat, recv_flat, int(remote_rank),
                                         assignments))
        if parallel_remote_fetch:
            pending_recvs.extend(pending_waited_recvs)
        else:
            for req_flat, recv_flat, _remote_rank, assignments in pending_waited_recvs:
                req_flat.wait()
                pending_recvs.append((None, recv_flat, _remote_rank,
                                      assignments))
                for _req, _recv_flat, _remote_rank2, _assignments in pending_recvs:
                    self._copy_mode4_remote_fetch_payload_to_slot(
                        _recv_flat, _assignments, dst_w13, dst_w2, async_copy)
                pending_recvs.clear()
        if pending_recvs:
            for req_flat, recv_flat, _remote_rank, assignments in pending_recvs:
                if req_flat is not None:
                    req_flat.wait()
                self._copy_mode4_remote_fetch_payload_to_slot(
                    recv_flat, assignments, dst_w13, dst_w2, async_copy)
            pending_recvs.clear()
        fetch_done_logged = getattr(self, "_mode4_fetch_logged_keys", set())
        if (getattr(layer, "layer_idx", -1) == 0
                and fetch_log_key not in fetch_done_logged):
            logger.info(
                "Mode%s remote-NPU double-buffer fetch: rank=%s layer=%s remote_ranks=%s remote_experts=%s parallel=%s",
                execution_mode,
                self.rank,
                getattr(layer, "layer_idx", -1),
                sorted(assignments_by_rank),
                len(remote_assignments),
                int(parallel_remote_fetch),
            )
            fetch_done_logged.add(fetch_log_key)
            self._mode4_fetch_logged_keys = fetch_done_logged

    def _copy_mode4_remote_fetch_payload_to_slot(
            self,
            recv_flat: torch.Tensor,
            assignments: list[tuple[int, int, int, int]],
            dst_w13: torch.Tensor,
            dst_w2: torch.Tensor,
            async_copy: bool) -> None:
        rows = len(assignments)
        w13_elems = int(dst_w13[0].numel())
        w2_elems = int(dst_w2[0].numel())
        recv_w13 = recv_flat[:rows * w13_elems].view(
            (rows, ) + tuple(dst_w13.shape[1:]))
        recv_w2 = recv_flat[rows * w13_elems:rows *
                            (w13_elems + w2_elems)].view(
                                (rows, ) + tuple(dst_w2.shape[1:]))
        slot_ids = [
            int(slot_idx)
            for slot_idx, _remote_slot, _expert_id, _layer_idx in assignments
        ]
        if not slot_ids:
            return
        # Remote payload rows are already contiguous in recv_w13/recv_w2. Copy
        # them back to the runtime slot using the longest contiguous slot runs
        # we can find instead of falling back to per-row scatter for every
        # non-prefix window.
        run_row_start = 0
        run_slot_start = slot_ids[0]
        prev_slot = slot_ids[0]
        for row_idx, slot_idx in enumerate(slot_ids[1:], start=1):
            if slot_idx == prev_slot + 1:
                prev_slot = slot_idx
                continue
            run_len = row_idx - run_row_start
            dst_w13[run_slot_start:run_slot_start + run_len].copy_(
                recv_w13[run_row_start:run_row_start + run_len],
                non_blocking=async_copy)
            dst_w2[run_slot_start:run_slot_start + run_len].copy_(
                recv_w2[run_row_start:run_row_start + run_len],
                non_blocking=async_copy)
            run_row_start = row_idx
            run_slot_start = slot_idx
            prev_slot = slot_idx
        run_len = len(slot_ids) - run_row_start
        dst_w13[run_slot_start:run_slot_start + run_len].copy_(
            recv_w13[run_row_start:run_row_start + run_len],
            non_blocking=async_copy)
        dst_w2[run_slot_start:run_slot_start + run_len].copy_(
            recv_w2[run_row_start:run_row_start + run_len],
            non_blocking=async_copy)

    def _mode4_warmup_remote_payload_fetch(
            self, active_ranks: list[int], world_group) -> None:
        if not _env_flag("VLLM_ASCEND_MODE4_WARMUP_REMOTE_PAYLOAD_FETCH",
                         "1"):
            return
        if self.rank not in set(int(rank) for rank in active_ranks):
            return
        model_runner = getattr(self, "model_runner", None)
        model = getattr(model_runner, "model", None) if model_runner else None
        if model is None:
            return
        layers = {
            int(module.layer_idx): module
            for module in model.modules()
            if _is_ascend_fused_moe_module(module)
        }
        if not layers:
            return
        payloads = getattr(self, "_lossless_shrink_payload", {})
        if not payloads:
            return
        block_layers = int(os.getenv("VLLM_ASCEND_MODE4_BLOCK_PREFETCH_LAYERS",
                                     "1"))
        if block_layers <= 1:
            return
        active_idx = list(active_ranks).index(self.rank)
        layer_indices = sorted(int(layer_idx) for layer_idx in payloads)
        block_start = min(layer_indices) + block_layers
        if block_start > max(layer_indices):
            return
        request_rows: list[tuple[int, int, int]] = []
        remote_rank: Optional[int] = None
        for layer_idx in range(block_start, block_start + block_layers):
            payload = payloads.get(int(layer_idx))
            if payload is None:
                continue
            ordered = payload.get("ordered_assignments", [])
            if active_idx >= len(ordered):
                continue
            source_rank_by_expert = payload.get("cpu_import_source_rank", {})
            remote_source_rank_by_expert = _mode4_remote_source_rank_map(payload)
            source_slot_by_expert = payload.get("remote_import_source_slot", {})
            target_rank_by_expert = payload.get("cpu_import_target_rank", {})
            for expert_id, _local_slot in ordered[active_idx]:
                expert_id = int(expert_id)
                if target_rank_by_expert.get(expert_id) != self.rank:
                    continue
                if expert_id not in source_rank_by_expert:
                    continue
                source_rank = int(
                    remote_source_rank_by_expert.get(
                        expert_id, source_rank_by_expert[expert_id]))
                if remote_rank is None:
                    remote_rank = source_rank
                elif remote_rank != source_rank:
                    # The first version warms only the common one-cache-rank
                    # shrink-to-8 path. Later floors can still use the generic
                    # fetch path safely.
                    return
                if expert_id not in source_slot_by_expert:
                    continue
                request_rows.append((int(layer_idx),
                                     int(source_slot_by_expert[expert_id]),
                                     expert_id))
        if remote_rank is None or not request_rows:
            return
        first_layer = layers.get(block_start)
        if first_layer is None:
            return
        rows = len(request_rows)
        w13_ref = getattr(first_layer, "w13_weight", None)
        w2_ref = getattr(first_layer, "w2_weight", None)
        if w13_ref is None or w2_ref is None:
            return
        recv_key = ("warmup_recv_flat", int(remote_rank), rows,
                    _mode4_flat_payload_signature(w13_ref, w2_ref, rows))
        recv_flat = _mode4_get_flat_payload(
            self._mode4_remote_recv_buffer_cache, recv_key, w13_ref, w2_ref,
            rows)
        cpu_group = world_group.cpu_group
        device_group = world_group.device_group
        request_cache = getattr(self, "_mode4_remote_request_buffer_cache",
                                None)
        if request_cache is None:
            request_cache = {}
            self._mode4_remote_request_buffer_cache = request_cache
        request = _mode4_get_request_cpu_buffer(request_cache,
                                                ("warmup_request",
                                                 int(remote_rank), rows, 3),
                                                rows, 3)
        request_src = _mode4_build_request_cpu_tensor(request_rows)
        request.copy_(request_src, non_blocking=False)
        warmup_start_t = time.perf_counter()
        if (int(envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE) == 5
                and _mode5_single_control_message_remote()):
            if rows > 128:
                raise RuntimeError(
                    "Mode5 warmup remote request exceeds fixed control "
                    f"capacity: rows={rows} max_rows=128 remote_rank={remote_rank}")
            control = _mode4_get_request_cpu_buffer(request_cache,
                                                    ("warmup_control",
                                                     int(remote_rank), 129, 3),
                                                    129, 3)
            control[0, 0] = rows
            control[0, 1] = 3
            control[1:1 + rows].copy_(request, non_blocking=False)
            reqs = [
                torch.distributed.isend(control,
                                        dst=int(remote_rank),
                                        group=cpu_group,
                                        tag=0),
            ]
        else:
            shape = torch.tensor([rows, 3], device="cpu", dtype=torch.int64)
            reqs = [
                torch.distributed.isend(shape,
                                        dst=int(remote_rank),
                                        group=cpu_group,
                                        tag=0),
                torch.distributed.isend(request,
                                        dst=int(remote_rank),
                                        group=cpu_group,
                                        tag=0),
            ]
        for req in reqs:
            req.wait()
        recv_req = torch.distributed.irecv(recv_flat,
                                           src=int(remote_rank),
                                           group=device_group)
        recv_req.wait()
        if torch.npu.is_available():
            torch.npu.synchronize()
        logger.info(
            "Mode4 remote payload warmup done: rank=%s remote_rank=%s block_start=%s rows=%s total_ms=%.2f",
            self.rank,
            remote_rank,
            block_start,
            rows,
            (time.perf_counter() - warmup_start_t) * 1000.0,
        )

    def _mode4_prime_next_block_runtime_slot(
            self, active_ranks: list[int]) -> None:
        if (int(envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE) == 5
                and not _env_flag(
                    "VLLM_ASCEND_MODE5_PRIME_NEXT_BLOCK_SLOT", "1")):
            logger.info(
                "Mode5 next-block slot prime skipped: rank=%s reason=mode5_disabled",
                self.rank)
            return
        if not _env_flag("VLLM_ASCEND_MODE4_PRIME_NEXT_BLOCK_SLOT", "1"):
            return
        if self.rank not in set(int(rank) for rank in active_ranks):
            return
        model_runner = getattr(self, "model_runner", None)
        model = getattr(model_runner, "model", None) if model_runner else None
        if model is None:
            return
        block_layers = int(os.getenv("VLLM_ASCEND_MODE4_BLOCK_PREFETCH_LAYERS",
                                     "1"))
        if block_layers <= 1:
            return
        prefetch_stream = getattr(model_runner, "moe_prefetch_stream", None)
        if prefetch_stream is None:
            logger.info(
                "Mode4 next-block slot prime skipped: rank=%s reason=no_prefetch_stream",
                self.rank)
            return
        try:
            from vllm_ascend.ascend_forward_context import set_ascend_forward_context
            from vllm.forward_context import BatchDescriptor
            from vllm.config import CUDAGraphMode
            from vllm_ascend.ops.fused_moe import Mode3DoubleBufferManager
        except Exception:
            logger.exception(
                "Mode4 next-block slot prime failed to import helpers: rank=%s",
                self.rank)
            raise

        num_tokens = int(
            os.getenv("VLLM_ASCEND_MODE4_PRIME_NEXT_BLOCK_TOKENS", "32"))
        num_tokens = max(num_tokens, 1)
        num_tokens_across_dp = torch.full(
            (int(getattr(model_runner, "dp_size", 1)), ),
            num_tokens,
            dtype=torch.int64)
        prime_start_t = time.perf_counter()
        with set_ascend_forward_context(
                None,
                self.vllm_config,
                num_tokens=num_tokens,
                num_tokens_across_dp=num_tokens_across_dp,
                with_prefill=False,
                reserved_mc2_mask=getattr(model_runner, "reserved_mc2_mask",
                                          None),
                moe_comm_type=None,
                num_actual_tokens=num_tokens,
                aclgraph_runtime_mode=CUDAGraphMode.NONE,
                batch_descriptor=BatchDescriptor(num_tokens=num_tokens,
                                                 uniform_decode=False),
                prefetch_stream=getattr(model_runner, "prefetch_stream", None),
                moe_prefetch_stream=prefetch_stream,
                model_instance=model):
            manager = Mode3DoubleBufferManager(model, prefetch_stream)
            target_layer = manager.layer_lookup.get(block_layers)
            if target_layer is None:
                logger.info(
                    "Mode4 next-block slot prime skipped: rank=%s reason=no_target_layer block_start=%s",
                    self.rank, block_layers)
                return
            slot_id = manager._slot_id_for_runtime_layer(target_layer)
            manager.prepare_mode4_block_slot(target_layer,
                                             slot_id,
                                             async_copy=False,
                                             reason="post_shrink_prime")
        if torch.npu.is_available():
            torch.npu.synchronize()
        logger.info(
            "Mode4 next-block slot primed: rank=%s block_start=%s block_layers=%s total_ms=%.2f",
            self.rank, block_layers, block_layers,
            (time.perf_counter() - prime_start_t) * 1000.0)

    def _ensure_mode4_double_buffer_manager(self) -> None:
        if not self._has_mode4_remote_npu_lightweight_module():
            return
        model_runner = getattr(self, "model_runner", None)
        model = getattr(model_runner, "model", None) if model_runner else None
        if model is None:
            return
        prefetch_stream = getattr(model_runner, "moe_prefetch_stream", None)
        if prefetch_stream is None:
            prefetch_stream = torch.npu.Stream(device=getattr(model_runner,
                                                             "device", None))
            setattr(model_runner, "moe_prefetch_stream", prefetch_stream)
            logger.info(
                "Mode4 double-buffer manager created fallback moe prefetch stream: rank=%s",
                self.rank)
        try:
            from vllm_ascend.ops.fused_moe import Mode3DoubleBufferManager
        except Exception:
            logger.exception(
                "Mode4 double-buffer manager init failed to import helper: rank=%s",
                self.rank)
            raise
        manager = getattr(model, "_mode3_double_buffer_manager", None)
        if manager is None:
            manager = Mode3DoubleBufferManager(model, prefetch_stream)
            setattr(model, "_mode3_double_buffer_manager", manager)
        for module in model.modules():
            if _is_ascend_fused_moe_module(module):
                setattr(module, "_mode3_double_buffer_manager", manager)

    def _mode4_build_prepacked_remote_payloads(
            self,
            owner_ranks: list[int],
            expert_cache: dict[tuple[int, int], tuple[torch.Tensor,
                                                     torch.Tensor]]) -> dict[
                                                         tuple[int, tuple[
                                                             tuple[int, int,
                                                                   int],
                                                             ...]],
                                                         torch.Tensor]:
        block_layers = int(os.getenv("VLLM_ASCEND_MODE4_BLOCK_PREFETCH_LAYERS",
                                     "1"))
        if block_layers <= 1:
            return {}
        payloads = getattr(self, "_lossless_shrink_payload", {})
        if not payloads or not owner_ranks:
            return {}
        layers=self._availability_snapshot_layers
        owner_rank_set = {int(rank) for rank in owner_ranks}
        layer_indices = sorted(int(layer_idx) for layer_idx in payloads)
        if not layer_indices:
            return {}
        first_payload = payloads[layer_indices[0]]
        target_per_rank = int(first_payload.get("target_per_rank", 0))
        if target_per_rank <= 0:
            assignments = first_payload.get("ordered_assignments", [])
            target_per_rank = len(assignments[0]) if assignments else 0
        if target_per_rank <= 0:
            return {}
        prepacked: dict[tuple[int, tuple[tuple[int, int, int], ...]],
                        torch.Tensor] = {}
        send_cache = self._mode4_remote_send_buffer_cache
        block_starts = range(min(layer_indices), max(layer_indices) + 1,
                             block_layers)
        for owner_rank in sorted(owner_rank_set):
            owner_idx = owner_rank % len(payloads[layer_indices[0]].get(
                "ordered_assignments", []) or [0])
            for idx, rank_assignments in enumerate(
                    first_payload.get("ordered_assignments", [])):
                for expert_id, _slot in rank_assignments:
                    if first_payload.get("cpu_import_target_rank", {}).get(
                            int(expert_id)) == owner_rank:
                        owner_idx = idx
                        break
                else:
                    continue
                break
            for block_start in block_starts:
                request_rows: list[tuple[int, int, int]] = []
                send_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
                for layer_idx in range(int(block_start),
                                       int(block_start) + block_layers):
                    payload = payloads.get(int(layer_idx))
                    if payload is None:
                        continue
                    ordered = payload.get("ordered_assignments", [])
                    if owner_idx >= len(ordered):
                        continue
                    source_rank_by_expert = payload.get(
                        "cpu_import_source_rank", {})
                    source_slot_by_expert = payload.get(
                        "remote_import_source_slot", {})
                    target_rank_by_expert = payload.get(
                        "cpu_import_target_rank", {})
                    for expert_id, _local_slot in ordered[owner_idx]:
                        expert_id = int(expert_id)
                        if target_rank_by_expert.get(expert_id) != owner_rank:
                            continue
                        if int(source_rank_by_expert.get(expert_id, -1)) != self.rank:
                            continue
                        if expert_id not in source_slot_by_expert:
                            continue
                        remote_slot = int(source_slot_by_expert[expert_id])
                        cached_pair = expert_cache.get((int(layer_idx),
                                                        remote_slot))
                        if cached_pair is None:
                            continue
                        request_rows.append((int(layer_idx), remote_slot,
                                             expert_id))
                        send_batches.append(cached_pair)
                if not send_batches:
                    continue
                first_w13, first_w2 = send_batches[0]
                rows = len(send_batches)
                send_key_flat = ("prepack_flat", int(owner_rank),
                                 int(block_start),
                                 _mode4_flat_payload_signature(
                                     first_w13, first_w2, rows))
                flat_payload = _mode4_get_flat_payload(
                    send_cache, send_key_flat, first_w13, first_w2, rows)
                w13_elems = int(first_w13.numel())
                w2_elems = int(first_w2.numel())
                batch_w13 = flat_payload[:rows * w13_elems].view(
                    (rows, ) + tuple(first_w13.shape))
                batch_w2 = flat_payload[rows * w13_elems:rows *
                                        (w13_elems + w2_elems)].view(
                                            (rows, ) + tuple(first_w2.shape))
                _mode4_pack_remote_request_rows_to_flat_payload(
                    batch_w13,
                    batch_w2,
                    request_rows,
                    layers,
                    expert_cache,
                )
                request_key = (int(owner_rank), tuple(request_rows))
                prepacked[request_key] = flat_payload
        logger.info(
            "Mode4 remote cache prepacked flat payloads: rank=%s owners=%s entries=%s block_layers=%s",
            self.rank,
            owner_ranks,
            len(prepacked),
            block_layers,
        )
        return prepacked

    def _mode4_remote_cache_service_loop(self,
                                         active_ranks: list[int],
                                         world_group) -> None:
        torch.npu.set_device(self.model_runner.device)
        execution_mode = int(envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE)
        mode_name = f"Mode{execution_mode}" if execution_mode in (4, 5) else "Mode4"
        cpu_group = world_group.cpu_group
        device_group = world_group.device_group
        model_runner = getattr(self, "model_runner", None)
        model = getattr(model_runner, "model", None) if model_runner else None
        if model is None:
            return
        layers = {
            int(module.layer_idx): module
            for module in model.modules()
            if _is_ascend_fused_moe_module(module)
        }
        if execution_mode == 5:
            owner_ranks = sorted({
                int(target_rank)
                for payload in getattr(self, "_lossless_shrink_payload",
                                       {}).values()
                for target_rank, source_rank in
                _mode5_remote_cache_owner_edges(payload)
                if int(source_rank) == int(self.rank)
            })
        else:
            owner_ranks = sorted({
                int(target_rank)
                for payload in getattr(self, "_lossless_shrink_payload",
                                       {}).values()
                for expert_id, source_rank in _mode4_remote_source_rank_map(
                    payload).items()
                for target_rank in [payload.get("cpu_import_target_rank",
                                                {}).get(expert_id)]
                if int(source_rank) == int(self.rank) and target_rank is not None
            })
        if not owner_ranks:
            return
        stop_event = getattr(self, "_mode4_remote_cache_stop_event", None)
        if stop_event is None:
            return
        first_layer = layers.get(min(layers)) if layers else None
        if first_layer is not None:
            w13_device = getattr(first_layer, "w13_weight", torch.empty(0)).device
            w2_device = getattr(first_layer, "w2_weight", torch.empty(0)).device
            logger.info(
                "%s remote cache weight residency: rank=%s layer=%s w13_device=%s w2_device=%s owners=%s",
                mode_name,
                self.rank,
                getattr(first_layer, "layer_idx", -1),
                w13_device,
                w2_device,
                owner_ranks,
            )
            if w13_device.type != "npu" or w2_device.type != "npu":
                raise RuntimeError(
                    "Mode4 remote cache requires NPU-resident expert weights "
                    f"before service starts. rank={self.rank} "
                    f"layer={getattr(first_layer, 'layer_idx', -1)} "
                    f"w13_device={w13_device} w2_device={w2_device}. "
                    "Set VLLM_ASCEND_MODE4_KEEP_WEIGHTS_OUT_OF_SLEEP_POOL=1 "
                    "or disable the sleep-pool weight offload path for mode=4.")
        expert_cache: dict[tuple[int, int], tuple[torch.Tensor,
                                                 torch.Tensor]] = {}
        payloads = getattr(self, "_lossless_shrink_payload", {})
        self._availability_snapshot_layers={}
        for layer_idx, module in layers.items():
            if module is None:
                continue
            payload = payloads.get(int(layer_idx), {})
            remote_source_rank_by_expert = _mode4_remote_source_rank_map(
                payload)
            source_slot_by_expert = payload.get("remote_import_source_slot", {})
            if execution_mode == 5:
                requested_slots = sorted({
                    int(source_slot_by_expert[expert_id])
                    for expert_id, source_rank in
                    remote_source_rank_by_expert.items()
                    if int(source_rank) == self.rank
                    and expert_id in source_slot_by_expert
                    and int(source_slot_by_expert[expert_id]) >= 0
                })
            else:
                requested_slots = sorted({
                    int(source_slot_by_expert[expert_id])
                    for expert_id, source_rank in
                    remote_source_rank_by_expert.items()
                    if int(source_rank) == self.rank
                    and expert_id in source_slot_by_expert
                })
            if execution_mode == 5:
                needed_slots = requested_slots
            else:
                primary_slots = {
                    int(local_slot)
                    for local_slot in getattr(
                        module, "lossless_mode3_primary_prefix_local_slots",
                        {}).values()
                    if int(local_slot) >= 0
                }
                resident_capacity = 0
                if hasattr(module, "_get_hybrid_resident_capacity"):
                    try:
                        resident_capacity = int(
                            module._get_hybrid_resident_capacity())
                    except Exception:
                        resident_capacity = 0
                if not primary_slots and resident_capacity > 0:
                    primary_slots = set(range(resident_capacity))
                needed_slots = sorted(primary_slots) if primary_slots \
                    else requested_slots
            if not needed_slots:
                continue
            rows=max(needed_slots)+1
            snapshot=SimpleNamespace(w13_weight=module.w13_weight[:rows].clone(memory_format=torch.contiguous_format),
                w2_weight=module.w2_weight[:rows].clone(memory_format=torch.contiguous_format))
            self._availability_snapshot_layers[int(layer_idx)]=snapshot
            for remote_slot in needed_slots:
                raw_w13 = snapshot.w13_weight[remote_slot:remote_slot + 1]
                raw_w2 = snapshot.w2_weight[remote_slot:remote_slot + 1]
                send_w13 = raw_w13.contiguous()
                send_w2 = raw_w2.contiguous()
                if send_w13.device.type != "npu" or send_w2.device.type != "npu":
                    raise RuntimeError(
                        "Mode4 remote cache snapshot must stay NPU-resident: "
                        f"rank={self.rank} layer={layer_idx} slot={remote_slot} "
                        f"w13_weight_device={module.w13_weight.device} "
                        f"w2_weight_device={module.w2_weight.device} "
                        f"send_w13_device={send_w13.device} "
                        f"send_w2_device={send_w2.device}")
                expert_cache[(int(layer_idx), int(remote_slot))] = (
                    send_w13, send_w2)
        torch.npu.synchronize()
        layers=self._availability_snapshot_layers
        self._mode4_remote_expert_tensor_cache = expert_cache
        self._availability_snapshot_ready.set()
        if execution_mode == 5 and not expert_cache:
            logger.info(
                "Mode5 remote cache service skipped empty expert cache: rank=%s owner_ranks=%s active_ranks=%s",
                self.rank, owner_ranks, active_ranks)
            return
        if not getattr(self, "_mode4_cache_snapshot_logged", False):
            retained_bytes = sum(
                int(w13.numel()) * int(w13.element_size()) +
                int(w2.numel()) * int(w2.element_size())
                for w13, w2 in expert_cache.values())
            logger.info(
                "%s remote cache NPU snapshot built: rank=%s layers=%s entries=%s retained_expert_bytes=%s sidecar_shareable=false",
                mode_name,
                self.rank,
                len({layer_idx for layer_idx, _slot in expert_cache}),
                len(expert_cache),
                retained_bytes,
            )
            self._mode4_cache_snapshot_logged = True
        if execution_mode == 5:
            # Mode5 already retains NPU-resident expert snapshots on cache
            # ranks. Prepacking every request shape into additional flat payload
            # tensors burns HBM and has repeatedly left too little slack for the
            # later HCCL send workspace on low-floor stages. Keep the cache
            # empty and build per-request flat payloads on demand instead.
            self._mode4_remote_prepacked_payload_cache = {}
        else:
            self._mode4_remote_prepacked_payload_cache = (
                self._mode4_build_prepacked_remote_payloads(owner_ranks,
                                                            expert_cache))
        request_cache = getattr(self, "_mode4_remote_request_buffer_cache",
                                None)
        if request_cache is None:
            request_cache = {}
            self._mode4_remote_request_buffer_cache = request_cache
        logger.info(
            "%s remote cache service owners: rank=%s owner_ranks=%s listen=any_source",
            mode_name, self.rank, owner_ranks)
        while not stop_event.is_set():
            try:
                if execution_mode == 5 and _mode5_single_control_message_remote():
                    control = _mode4_get_request_cpu_buffer(
                        request_cache,
                        ("control_recv", 129, 3),
                        129, 3)
                    owner_rank = torch.distributed.recv(control,
                                                        src=None,
                                                        group=cpu_group,
                                                        tag=0)
                    if owner_rank is None:
                        logger.warning(
                            "%s remote cache recv returned no source rank: rank=%s",
                            mode_name, self.rank)
                        continue
                    owner_rank = int(owner_rank)
                    rows = int(control[0, 0].item())
                    cols = int(control[0, 1].item())
                    if rows <= 0 or cols <= 0:
                        logger.info(
                            "%s remote cache stop sentinel received: rank=%s owner_rank=%s rows=%s cols=%s",
                            mode_name, self.rank, owner_rank, rows, cols)
                        stop_event.set()
                        return
                    request = control[1:1 + rows, :cols]
                else:
                    shape = torch.empty((2, ), device="cpu", dtype=torch.int64)
                    owner_rank = torch.distributed.recv(shape,
                                                        src=None,
                                                        group=cpu_group,
                                                        tag=0)
                    if owner_rank is None:
                        logger.warning(
                            "%s remote cache recv returned no source rank: rank=%s",
                            mode_name, self.rank)
                        continue
                    owner_rank = int(owner_rank)
                    rows = int(shape[0].item())
                    cols = int(shape[1].item())
                    if rows <= 0 or cols <= 0:
                        logger.info(
                            "%s remote cache stop sentinel received: rank=%s owner_rank=%s rows=%s cols=%s",
                            mode_name, self.rank, owner_rank, rows, cols)
                        stop_event.set()
                        return
                    request = _mode4_get_request_cpu_buffer(
                        request_cache,
                        ("request_recv", int(owner_rank), int(rows),
                         int(cols)),
                        rows,
                        cols)
                    torch.distributed.recv(request,
                                           src=owner_rank,
                                           group=cpu_group,
                                           tag=0)
                if not getattr(self, "_mode4_cache_request_logged", False):
                    first_row = ([int(request[0, col].item())
                                  for col in range(int(cols))]
                                 if rows > 0 else [])
                    logger.info(
                        "%s remote cache request received: rank=%s owner_rank=%s rows=%s cols=%s first=%s",
                        mode_name,
                        self.rank,
                        owner_rank,
                        rows,
                        cols,
                        first_row,
                    )
                    self._mode4_cache_request_logged = True
                request_rows = tuple(
                    (int(request[row_idx, 0].item()),
                     int(request[row_idx, 1].item()),
                     int(request[row_idx, 2].item()))
                    for row_idx in range(int(rows)))
                if execution_mode != 5:
                    prepacked_payload = (
                        self._mode4_remote_prepacked_payload_cache.get(
                            (int(owner_rank), request_rows)))
                    if prepacked_payload is not None:
                        if not getattr(self, "_mode4_cache_prepacked_logged",
                                       False):
                            logger.info(
                                "%s remote cache prepacked send begin: rank=%s owner_rank=%s rows=%s payload_shape=%s",
                                mode_name,
                                self.rank,
                                owner_rank,
                                rows,
                                tuple(prepacked_payload.shape),
                            )
                            self._mode4_cache_prepacked_logged = True
                        req_flat = torch.distributed.isend(
                            prepacked_payload,
                            dst=owner_rank,
                            group=device_group)
                        req_flat.wait()
                        continue
                rows = len(request_rows)
                first_w13 = None
                first_w2 = None
                first_layer = None
                first_slot = None
                first_expert = None
                for layer_idx, remote_slot, expert_id in request_rows:
                    cached_pair = expert_cache.get((layer_idx, remote_slot))
                    if cached_pair is None:
                        raise RuntimeError(
                            f"{mode_name} cache rank missing NPU snapshot: "
                            f"rank={self.rank} owner_rank={owner_rank} "
                            f"layer={layer_idx} remote_slot={remote_slot} "
                            f"expert_id={expert_id}")
                    send_w13, send_w2 = cached_pair
                    if send_w13.device.type != "npu" or send_w2.device.type != "npu":
                        raise RuntimeError(
                            f"{mode_name} remote cache send tensor is not NPU-resident: "
                            f"rank={self.rank} owner_rank={owner_rank} "
                            f"layer={layer_idx} remote_slot={remote_slot} "
                            f"expert_id={expert_id} "
                            f"send_w13_device={send_w13.device} "
                            f"send_w2_device={send_w2.device}")
                    if first_w13 is None:
                        first_w13, first_w2 = send_w13, send_w2
                        first_layer = layer_idx
                        first_slot = remote_slot
                        first_expert = expert_id
                if first_w13 is None or first_w2 is None:
                    continue
                send_cache = self._mode4_remote_send_buffer_cache
                send_key_flat = ("send_flat", owner_rank,
                                 _mode4_flat_payload_signature(
                                     first_w13, first_w2, rows))
                flat_payload = _mode4_get_flat_payload(
                    send_cache, send_key_flat, first_w13, first_w2, rows)
                w13_elems = int(first_w13.numel())
                w2_elems = int(first_w2.numel())
                batch_w13 = flat_payload[:rows * w13_elems].view(
                    (rows, ) + tuple(first_w13.shape))
                batch_w2 = flat_payload[rows * w13_elems:rows *
                                        (w13_elems + w2_elems)].view(
                                            (rows, ) + tuple(first_w2.shape))
                _mode4_pack_remote_request_rows_to_flat_payload(
                    batch_w13,
                    batch_w2,
                    list(request_rows),
                    layers,
                    expert_cache,
                )
                if not getattr(self, "_mode4_cache_send_logged", False):
                    logger.info(
                        "%s remote cache device flat send begin: rank=%s owner_rank=%s layer=%s first_remote_slot=%s first_expert_id=%s rows=%s payload_device=%s payload_shape=%s w13_shape=%s w2_shape=%s",
                        mode_name,
                        self.rank,
                        owner_rank,
                        first_layer,
                        first_slot,
                        first_expert,
                        int(rows),
                        flat_payload.device,
                        tuple(flat_payload.shape),
                        tuple(batch_w13.shape),
                        tuple(batch_w2.shape),
                    )
                    self._mode4_cache_send_logged = True
                req_flat = torch.distributed.isend(flat_payload,
                                                   dst=owner_rank,
                                                   group=device_group)
                req_flat.wait()
                if not getattr(self, "_mode4_cache_send_done_logged", False):
                    logger.info(
                        "%s remote cache device send done: rank=%s owner_rank=%s rows=%s",
                        mode_name,
                        self.rank,
                        owner_rank,
                        rows,
                    )
                    self._mode4_cache_send_done_logged = True
            except Exception as exc:
                if stop_event.is_set():
                    return
                self._availability_remote_error=repr(exc)
                logger.exception(
                    "%s remote cache service failed: rank=%s error=%s",
                    mode_name, self.rank, exc)
                return

    def _start_mode4_remote_cache_service(self, active_ranks: list[int],
                                          world_group) -> None:
        execution_mode = int(envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE)
        mode_name = f"Mode{execution_mode}" if execution_mode in (4, 5) \
            else "Mode4"
        current_rank = torch.distributed.get_rank()
        owner_to_cache: dict[int, set[int]] = {}
        cache_to_owner: dict[int, set[int]] = {}
        for payload in getattr(self, "_lossless_shrink_payload",
                               {}).values():
            if execution_mode == 5:
                owner_edges = _mode5_remote_cache_owner_edges(payload)
                for target_rank, source_rank in owner_edges:
                    owner_to_cache.setdefault(int(target_rank), set()).add(
                        int(source_rank))
                    cache_to_owner.setdefault(int(source_rank), set()).add(
                        int(target_rank))
                continue
            source_rank_by_expert = _mode4_remote_source_rank_map(payload)
            target_rank_by_expert = payload.get("cpu_import_target_rank", {})
            for expert_id, source_rank in source_rank_by_expert.items():
                expert_id = int(expert_id)
                target_rank = target_rank_by_expert.get(expert_id)
                if source_rank is None or target_rank is None:
                    continue
                source_rank = int(source_rank)
                target_rank = int(target_rank)
                if source_rank == target_rank:
                    continue
                owner_to_cache.setdefault(target_rank, set()).add(source_rank)
                cache_to_owner.setdefault(source_rank, set()).add(target_rank)
        self._mode4_owned_cache_ranks = sorted(
            owner_to_cache.get(int(current_rank), set()))
        self._mode4_cache_owner_ranks = sorted(
            cache_to_owner.get(int(current_rank), set()))
        self._mode4_owner_to_cache_ranks = {
            int(owner_rank): sorted(int(rank) for rank in cache_ranks)
            for owner_rank, cache_ranks in owner_to_cache.items()
        }
        self._mode4_cache_to_owner_ranks = {
            int(cache_rank): sorted(int(rank) for rank in owner_ranks)
            for cache_rank, owner_ranks in cache_to_owner.items()
        }
        # These are per shrink-window diagnostics. Reset them so a second or
        # third rollout step does not become a silent failure if the remote
        # fetch protocol stalls before the first real decode.
        for attr in (
                "_mode4_fetch_begin_logged",
                "_mode4_fetch_request_logged",
                "_mode4_fetch_logged",
                "_mode4_cache_snapshot_logged",
                "_mode4_cache_request_logged",
                "_mode4_cache_send_logged",
                "_mode4_cache_send_done_logged",
                "_mode4_cache_prepacked_logged",
        ):
            if hasattr(self, attr):
                setattr(self, attr, False)
        if self.rank in active_ranks:
            return
        thread = getattr(self, "_mode4_remote_cache_thread", None)
        if execution_mode == 5 and thread is not None and thread.is_alive():
            # Mode5 changes the CPU/remote-NPU split at every cascade shrink
            # stage. The cache service snapshots its owner set and prepacked
            # payload table at startup, so reusing a stage-8 service for
            # stage-4/2/1 can leave some requests unmatched on the HCCL path.
            # Wake the local listener with a self-sentinel; setting the event
            # alone is not enough because the service is blocked in recv().
            if _mode5_single_control_message_remote():
                sentinel = torch.zeros((129, 3),
                                       device="cpu",
                                       dtype=torch.int64)
            else:
                sentinel = torch.zeros((2, ),
                                       device="cpu",
                                       dtype=torch.int64)
            try:
                req = torch.distributed.isend(sentinel,
                                              dst=int(self.rank),
                                              group=world_group.cpu_group,
                                              tag=0)
                req.wait()
            except Exception as exc:
                logger.warning(
                    "Mode5 stale remote cache self-sentinel failed: rank=%s active_ranks=%s error=%s",
                    self.rank, active_ranks, exc)
            stop_event = getattr(self, "_mode4_remote_cache_stop_event", None)
            if stop_event is not None:
                stop_event.set()
            timeout_s = float(os.getenv(
                "VLLM_ASCEND_MODE5_CACHE_STAGE_STOP_TIMEOUT_S", "30"))
            thread.join(timeout=timeout_s)
            if thread.is_alive():
                raise RuntimeError(
                    "Mode5 stale remote expert cache service did not stop "
                    f"before stage restart: rank={self.rank} "
                    f"active_ranks={active_ranks} "
                    f"owners={getattr(self, '_mode4_cache_owner_ranks', [])} "
                    f"timeout_s={timeout_s}")
            logger.info(
                "Mode5 stale remote expert cache service stopped before restart: rank=%s active_ranks=%s",
                self.rank, active_ranks)
            self._mode4_remote_cache_thread = None
            self._mode4_remote_cache_stop_event = None
            self._mode4_remote_expert_tensor_cache = {}
            self._mode4_remote_recv_buffer_cache = {}
            self._mode4_remote_send_buffer_cache = {}
            self._mode4_remote_prepacked_payload_cache = {}
        if execution_mode == 5 and not self._mode4_cache_owner_ranks:
            # Mode5 changes the remote/CPU split at every shrink stage. Do not
            # leave empty inactive-rank listeners around: they can keep old HCCL
            # receive state alive and collide with the next stage.
            logger.info(
                "Mode5 remote expert cache service skipped: rank=%s active_ranks=%s owners=[]",
                self.rank, active_ranks)
            return
        # Follow-up shrinks (8->4->2->1) can still need cache ranks from older
        # stages. Keep an existing service alive instead of creating a second
        # listener on the same CPU/HCCL control path; each cache rank snapshots
        # all resident prefix slots, so it can serve later-stage owners too.
        thread = getattr(self, "_mode4_remote_cache_thread", None)
        if thread is not None and thread.is_alive():
            logger.info(
                "%s remote expert cache service reused: rank=%s active_ranks=%s owners=%s",
                mode_name, self.rank, active_ranks,
                getattr(self, "_mode4_cache_owner_ranks", []))
            return
        thread = getattr(self, "_mode4_remote_cache_thread", None)
        if thread is not None and thread.is_alive():
            logger.info(
                "%s remote expert cache service reused after stale-stop attempt: rank=%s active_ranks=%s owners=%s",
                mode_name, self.rank, active_ranks,
                getattr(self, "_mode4_cache_owner_ranks", []))
            return
        stop_event = threading.Event()
        self._mode4_remote_cache_stop_event = stop_event
        thread = threading.Thread(target=self._mode4_remote_cache_service_loop,
                                  args=(list(active_ranks), world_group),
                                  daemon=True,
                                  name=f"mode4-remote-cache-rank{self.rank}")
        self._mode4_remote_cache_thread = thread
        thread.start()
        model_runner = getattr(self, "model_runner", None)
        model = getattr(model_runner, "model", None) if model_runner else None
        layer_count = (
            sum(1 for module in model.modules()
                if _is_ascend_fused_moe_module(module))
            if model is not None else 0)
        logger.info(
            "%s remote expert cache service started: rank=%s active_ranks=%s owners=%s layers=%s sidecar_shareable=false",
            mode_name, self.rank,
            active_ranks,
            getattr(self, "_mode4_cache_owner_ranks", []),
            layer_count,
        )

    def _send_mode4_remote_cache_stop_sentinels(self, world_group) -> None:
        if world_group is None:
            return
        execution_mode = int(envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE)
        mode_name = f"Mode{execution_mode}" if execution_mode in (4, 5) \
            else "Mode4"
        active_attr = getattr(self, "_elastic_current_active_ranks", None)
        if active_attr is None:
            return
        current_active = sorted(
            int(rank) for rank in active_attr)
        if not current_active:
            return
        # A cache service is blocked in CPU recv(src=None), so setting the local
        # stop_event is insufficient.  Mode5 has stage-specific remote/CPU
        # ownership and services from earlier cascade stages may no longer be in
        # the final owner map. During restore, all ranks have reached the same
        # point, so the current active leader can safely send a sentinel to every
        # detached/cache rank. This avoids leaving stale recv(src=None) service
        # threads alive into the next rollout step.
        if int(self.rank) != int(current_active[0]):
            return
        mapped_cache_ranks = sorted({
            int(cache_rank)
            for owner_rank in current_active
            for cache_rank in getattr(self, "_mode4_owner_to_cache_ranks",
                                      {}).get(int(owner_rank), [])
        })
        if mapped_cache_ranks:
            cache_ranks = mapped_cache_ranks
        else:
            world_size = torch.distributed.get_world_size()
            cache_ranks = [
                int(rank) for rank in range(world_size)
                if int(rank) not in set(current_active)
            ]
        if not cache_ranks:
            logger.info(
                "%s remote cache stop skipped: rank=%s active_ranks=%s cache_ranks=[]",
                mode_name, self.rank, current_active)
            return
        if execution_mode == 5 and _mode5_single_control_message_remote():
            sentinel = torch.zeros((129, 3), device="cpu", dtype=torch.int64)
        else:
            sentinel = torch.zeros((2, ), device="cpu", dtype=torch.int64)
        reqs = []
        failed: list[tuple[int, str]] = []
        for cache_rank in cache_ranks:
            try:
                reqs.append((
                    cache_rank,
                    torch.distributed.isend(sentinel,
                                            dst=int(cache_rank),
                                            group=world_group.cpu_group,
                                            tag=0)))
            except Exception as exc:
                failed.append((int(cache_rank), str(exc)))
        for cache_rank, req in reqs:
            try:
                req.wait()
            except Exception as exc:
                failed.append((int(cache_rank), str(exc)))
        if failed:
            logger.warning(
                "%s remote cache stop sentinel failed: rank=%s active_ranks=%s cache_ranks=%s failed=%s",
                mode_name, self.rank, current_active, cache_ranks, failed[:8])
        else:
            logger.info(
                "%s remote cache stop sentinels issued: rank=%s active_ranks=%s cache_ranks=%s",
                mode_name, self.rank, current_active, cache_ranks)

    def _join_mode4_remote_cache_service(self) -> None:
        stop_event = getattr(self, "_mode4_remote_cache_stop_event", None)
        if stop_event is not None:
            stop_event.set()
        thread = getattr(self, "_mode4_remote_cache_thread", None)
        if thread is not None and thread.is_alive():
            thread.join(timeout=float(os.getenv(
                "VLLM_ASCEND_MODE4_CACHE_STOP_TIMEOUT_S", "5")))
            if thread.is_alive():
                logger.warning(
                    "Mode%s remote expert cache service did not stop cleanly: rank=%s thread=%s",
                    envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE,
                    self.rank, thread.name)

    def _stop_mode4_remote_cache_service(self, world_group=None) -> None:
        try:
            self._send_mode4_remote_cache_stop_sentinels(world_group)
        finally:
            self._join_mode4_remote_cache_service()
        self._mode4_remote_cache_thread = None
        self._mode4_remote_cache_stop_event = None
        self._mode4_remote_expert_tensor_cache = {}
        self._mode4_remote_recv_buffer_cache = {}
        self._mode4_remote_send_buffer_cache = {}
        self._mode4_remote_prepacked_payload_cache = {}
        self._mode4_owned_cache_ranks = []
        self._mode4_cache_owner_ranks = []
        self._mode4_owner_to_cache_ranks = {}
        self._mode4_cache_to_owner_ranks = {}

    def _stream_lossless_hybrid_import_weights_p2p(
            self,
            module,
            active_ranks: list[int],
            source_cpu_group,
            source_device_group,
            local_needed_cpu_import_ids: set[int],
            cpu_import_source_rank: dict[int, int],
            cpu_import_target_rank: dict[int, int],
            cpu_import_expert_filter: Optional[set[int]] = None,
            participate_only: bool = False
    ) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor]], dict[int, int],
               dict[str, float | str]]:
        stream_import_start_t = time.perf_counter()
        current_rank = torch.distributed.get_rank()
        transfer_mode = self._get_lossless_hybrid_import_mode()
        use_flat_cpu_p2p = (
            transfer_mode == "cpu_p2p"
            and self._use_lossless_hybrid_cpu_p2p_flat_buffer(module))
        local_cpu_import_weights: dict[int, tuple[torch.Tensor,
                                                  torch.Tensor]] = {}
        local_direct_import_slots: dict[int, int] = {}
        stream_import_stats: dict[str, float | str] = {
            "transfer_mode": ("cpu_p2p_flat"
                               if use_flat_cpu_p2p else transfer_mode),
            "transfer_pairs": 0.0,
            "remote_experts": 0.0,
            "local_only_experts": 0.0,
            "chunks": 0.0,
            "local_copy_export_ms": 0.0,
            "send_export_ms": 0.0,
            "send_pack_copy_ms": 0.0,
            "send_to_device_ms": 0.0,
            "send_wait_ms": 0.0,
            "recv_wait_ms": 0.0,
            "recv_to_cpu_ms": 0.0,
            "recv_store_ms": 0.0,
            "total_ms": 0.0,
        }
        transfer_ids_by_pair: dict[tuple[int, int], list[int]] = {}
        local_only_ids: list[int] = []
        if cpu_import_expert_filter is not None:
            cpu_import_expert_filter = set(
                int(expert_id) for expert_id in cpu_import_expert_filter)

        for expert_id, source_rank in cpu_import_source_rank.items():
            expert_id = int(expert_id)
            if (cpu_import_expert_filter is not None
                    and expert_id not in cpu_import_expert_filter):
                continue
            target_rank = cpu_import_target_rank.get(expert_id)
            if source_rank is None or target_rank is None:
                continue
            if source_rank == target_rank:
                local_only_ids.append(expert_id)
                continue
            transfer_ids_by_pair.setdefault((int(source_rank), int(target_rank)),
                                            []).append(expert_id)

        for pair in transfer_ids_by_pair:
            transfer_ids_by_pair[pair].sort()

        stream_import_stats["transfer_pairs"] = float(
            len(transfer_ids_by_pair))
        stream_import_stats["remote_experts"] = float(
            sum(len(expert_ids)
                for expert_ids in transfer_ids_by_pair.values()))

        valid_source_ranks = sorted(
            int(rank) for rank in cpu_import_source_rank.values()
            if rank is not None)
        chunk_experts = self._get_lossless_hybrid_import_chunk_size(module)
        if (module.layer_idx == 0 and valid_source_ranks
                and current_rank == valid_source_ranks[0]):
            remote_expert_count = sum(
                len(expert_ids) for expert_ids in transfer_ids_by_pair.values())
            logger.info(
                "Elastic lossless hybrid import path: rank=%s layer=%s active_ranks=%s mode=%s transfer_pairs=%s remote_experts=%s local_only=%s chunk_experts=%s",
                self.rank,
                module.layer_idx,
                active_ranks,
                transfer_mode,
                len(transfer_ids_by_pair),
                remote_expert_count,
                len(local_only_ids),
                chunk_experts,
            )

        local_copy_ids = sorted(
            expert_id for expert_id in local_only_ids
            if cpu_import_target_rank.get(expert_id) == current_rank
            and expert_id in local_needed_cpu_import_ids)
        stream_import_stats["local_only_experts"] = float(len(local_copy_ids))
        if local_copy_ids and not participate_only:
            local_copy_export_start_t = time.perf_counter()
            local_cpu_import_weights.update(
                self._export_lossless_expert_cpu_weight_dict(
                    module, local_copy_ids))
            stream_import_stats["local_copy_export_ms"] += (
                time.perf_counter() - local_copy_export_start_t) * 1000.0

        w13_tail_shape = tuple(module.w13_weight.shape[1:])
        w2_tail_shape = tuple(module.w2_weight.shape[1:])
        w13_dtype = module.w13_weight.dtype
        w2_dtype = module.w2_weight.dtype
        npu_device = (module.expert_map.device
                      if module.expert_map is not None else module.w13_weight.device)

        for (source_rank, target_rank), expert_ids in sorted(
                transfer_ids_by_pair.items()):
            expert_chunks = list(
                self._iter_lossless_hybrid_import_chunks(
                    expert_ids, module=module))
            stream_import_stats["chunks"] += float(len(expert_chunks))
            if current_rank == source_rank:
                for expert_chunk in expert_chunks:
                    if transfer_mode == "cpu_p2p":
                        if use_flat_cpu_p2p:
                            send_flat, send_w13, send_w2 = (
                                self._get_lossless_hybrid_cpu_p2p_flat_send_buffers(
                                    module, len(expert_chunk)))
                        else:
                            send_w13, send_w2 = (
                                self._get_lossless_hybrid_cpu_p2p_send_buffers(
                                    module, len(expert_chunk)))
                        send_export_start_t = time.perf_counter()
                        send_cpu_weights = (
                            self._export_lossless_expert_cpu_weight_dict(
                                module, expert_chunk))
                        stream_import_stats["send_export_ms"] += (
                            time.perf_counter() - send_export_start_t) * 1000.0
                        send_pack_copy_start_t = time.perf_counter()
                        for row_idx, expert_id in enumerate(expert_chunk):
                            source_w13, source_w2 = send_cpu_weights[int(
                                expert_id)]
                            send_w13[row_idx].copy_(source_w13,
                                                    non_blocking=False)
                            send_w2[row_idx].copy_(source_w2,
                                                   non_blocking=False)
                        stream_import_stats["send_pack_copy_ms"] += (
                            time.perf_counter() -
                            send_pack_copy_start_t) * 1000.0
                        send_group = source_cpu_group
                    else:
                        send_export_start_t = time.perf_counter()
                        send_cpu_w13, send_cpu_w2 = (
                            self._export_lossless_expert_cpu_weight_batch(
                                module, expert_chunk))
                        stream_import_stats["send_export_ms"] += (
                            time.perf_counter() - send_export_start_t) * 1000.0
                        send_to_device_start_t = time.perf_counter()
                        send_w13 = send_cpu_w13.to(device=npu_device,
                                                   non_blocking=False)
                        send_w2 = send_cpu_w2.to(device=npu_device,
                                                 non_blocking=False)
                        stream_import_stats["send_to_device_ms"] += (
                            time.perf_counter() -
                            send_to_device_start_t) * 1000.0
                        send_group = source_device_group
                    send_wait_start_t = time.perf_counter()
                    if transfer_mode == "cpu_p2p" and use_flat_cpu_p2p:
                        send_req = torch.distributed.isend(send_flat,
                                                           dst=target_rank,
                                                           group=send_group)
                        send_req.wait()
                    else:
                        send_req_w13 = torch.distributed.isend(send_w13,
                                                               dst=target_rank,
                                                               group=send_group)
                        send_req_w2 = torch.distributed.isend(send_w2,
                                                              dst=target_rank,
                                                              group=send_group)
                        send_req_w13.wait()
                        send_req_w2.wait()
                    stream_import_stats["send_wait_ms"] += (
                        time.perf_counter() - send_wait_start_t) * 1000.0

            if (not participate_only) and current_rank == target_rank:
                for expert_chunk in expert_chunks:
                    if not all(expert_id in local_needed_cpu_import_ids
                               for expert_id in expert_chunk):
                        continue
                    recv_shape_w13 = (len(expert_chunk), ) + w13_tail_shape
                    recv_shape_w2 = (len(expert_chunk), ) + w2_tail_shape
                    if transfer_mode == "cpu_p2p":
                        if use_flat_cpu_p2p:
                            recv_flat, recv_w13, recv_w2 = (
                                self._get_lossless_hybrid_cpu_p2p_flat_recv_buffers(
                                    module, len(expert_chunk)))
                        else:
                            recv_w13, recv_w2 = (
                                self._get_lossless_hybrid_cpu_p2p_recv_buffers(
                                    module, len(expert_chunk)))
                        recv_group = source_cpu_group
                    else:
                        recv_w13 = torch.empty(recv_shape_w13,
                                               device=npu_device,
                                               dtype=w13_dtype)
                        recv_w2 = torch.empty(recv_shape_w2,
                                              device=npu_device,
                                              dtype=w2_dtype)
                        recv_group = source_device_group
                    recv_wait_start_t = time.perf_counter()
                    if transfer_mode == "cpu_p2p" and use_flat_cpu_p2p:
                        recv_req = torch.distributed.irecv(recv_flat,
                                                           src=source_rank,
                                                           group=recv_group)
                        recv_req.wait()
                    else:
                        recv_req_w13 = torch.distributed.irecv(recv_w13,
                                                               src=source_rank,
                                                               group=recv_group)
                        recv_req_w2 = torch.distributed.irecv(recv_w2,
                                                              src=source_rank,
                                                              group=recv_group)
                        recv_req_w13.wait()
                        recv_req_w2.wait()
                    stream_import_stats["recv_wait_ms"] += (
                        time.perf_counter() - recv_wait_start_t) * 1000.0
                    if transfer_mode != "cpu_p2p":
                        recv_to_cpu_start_t = time.perf_counter()
                        recv_w13 = recv_w13.detach().cpu()
                        recv_w2 = recv_w2.detach().cpu()
                        stream_import_stats["recv_to_cpu_ms"] += (
                            time.perf_counter() -
                            recv_to_cpu_start_t) * 1000.0
                    recv_store_start_t = time.perf_counter()
                    self._store_lossless_import_cpu_batch(
                        local_cpu_import_weights, expert_chunk, recv_w13,
                        recv_w2)
                    stream_import_stats["recv_store_ms"] += (
                        time.perf_counter() - recv_store_start_t) * 1000.0

        stream_import_stats["total_ms"] = (
            time.perf_counter() - stream_import_start_t) * 1000.0
        return (local_cpu_import_weights, local_direct_import_slots,
                stream_import_stats)

    def _stream_lossless_layer_cpu_import_weights(
            self,
            module,
            payload: dict,
            active_ranks: list[int],
            world_group,
            participate_only: bool = False
    ) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor]], dict[int, int],
               dict[str, float | str]]:
        current_rank = torch.distributed.get_rank()
        (source_ranks, source_cpu_group,
         source_device_group) = self._get_shrink_source_group_state(world_group)
        world_size = world_group.world_size
        previous_active_ranks = self._get_previous_active_ranks_for_shrink(
            world_size)
        active_rank_to_idx = {rank: idx for idx, rank in enumerate(active_ranks)}
        my_active_idx = active_rank_to_idx.get(current_rank)
        ordered_assignments = payload.get("ordered_assignments",
                                          payload["assignments"])

        cpu_import_source_rank = {
            int(expert_id): int(source_rank)
            for expert_id, source_rank in payload["cpu_import_source_rank"].items()
            if source_rank is not None
        }
        cpu_import_target_rank = {
            int(expert_id): int(target_rank)
            for expert_id, target_rank in payload.get(
                "cpu_import_target_rank", {}).items()
            if target_rank is not None
        }
        source_slot_by_expert = {
            int(expert_id): int(source_slot)
            for expert_id, source_slot in payload.get(
                "remote_import_source_slot", {}).items()
            if source_slot is not None
        }
        mode5_cpu_import_experts = (
            set(int(expert_id)
                for expert_id in payload.get("mode5_cpu_import_experts", []))
            if int(getattr(module, "elastic_execution_mode", 0)) == 5 else None)
        local_needed_cpu_import_ids = set()
        local_import_slot_by_expert: dict[int, int] = {}
        if my_active_idx is not None:
            local_import_slot_by_expert = {
                expert_id: local_slot
                for local_slot, (expert_id, source_local_id) in enumerate(
                    ordered_assignments[my_active_idx])
                if source_local_id < 0
            }
            local_needed_cpu_import_ids = {
                expert_id for expert_id, source_rank in cpu_import_source_rank.items()
                if source_rank is not None and any(
                    assigned_expert_id == expert_id
                    for assigned_expert_id, _ in payload["assignments"][my_active_idx])
            }

        module_mode = int(getattr(module, "elastic_execution_mode", 0))
        if module_mode == 5 and local_needed_cpu_import_ids:
            existing_cpu_shadow = set(
                int(expert_id) for expert_id in getattr(
                    module, "lossless_cpu_shadow_local_slots", {}).keys())
            local_needed_cpu_import_ids = {
                int(expert_id)
                for expert_id in local_needed_cpu_import_ids
                if int(expert_id) not in existing_cpu_shadow
            }

        local_cpu_import_weights: dict[int, tuple[torch.Tensor,
                                                  torch.Tensor]] = {}
        local_direct_import_slots: dict[int, int] = {}
        export_ids_per_source_rank: dict[int, list[int]] = {}
        for expert_id, source_rank in cpu_import_source_rank.items():
            export_ids_per_source_rank.setdefault(source_rank, []).append(expert_id)
        all_import_slot_by_expert: dict[int, int] = {}
        for target_rank, target_idx in active_rank_to_idx.items():
            if target_idx >= len(ordered_assignments):
                continue
            for local_slot, (expert_id, source_local_id) in enumerate(
                    ordered_assignments[target_idx]):
                if source_local_id < 0:
                    all_import_slot_by_expert[int(expert_id)] = int(local_slot)
        for source_rank in export_ids_per_source_rank:
            export_ids_per_source_rank[source_rank].sort(
                key=lambda expert_id: (
                    int(source_slot_by_expert.get(int(expert_id), 1 << 30)),
                    int(all_import_slot_by_expert.get(int(expert_id),
                                                      1 << 30)),
                    int(expert_id),
                ))

        target_owned_local_expert_count = 0
        if ordered_assignments:
            target_owned_local_expert_count = max(
                len(assignments) for assignments in ordered_assignments)
        use_hybrid_cpu_swap = False
        if module_mode in (3, 4, 5):
            # Match _refresh_elastic_parallel_state(): all zero-redundancy
            # double-buffer modes use the hybrid ownership/import path even
            # when the first shrink target exactly fits the resident capacity.
            use_hybrid_cpu_swap = True
        elif (hasattr(module, "should_activate_lossless_hybrid_for_target")
              and module.should_activate_lossless_hybrid_for_target(
                  target_owned_local_expert_count, len(active_ranks))):
            use_hybrid_cpu_swap = True
        loaded_weight_capacity = int(getattr(module, "loaded_weight_capacity", 0))
        w13_rows = int(module.w13_weight.shape[0])
        w2_rows = int(module.w2_weight.shape[0])
        can_direct_fill_loaded_slots = (
            target_owned_local_expert_count > 0
            and loaded_weight_capacity >= target_owned_local_expert_count
            and w13_rows >= target_owned_local_expert_count
            and w2_rows >= target_owned_local_expert_count
        )
        hybrid_resident_capacity = 0
        if (envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE == 2
                and hasattr(module, "_get_hybrid_resident_capacity")):
            hybrid_resident_capacity = int(
                module._get_hybrid_resident_capacity())
        requires_redundant_direct_npu = (
            int(getattr(module, "global_redundant_expert_num", 0)) > 0
            and not use_hybrid_cpu_swap
            and len(previous_active_ranks) == 2 * len(active_ranks)
            and set(active_ranks).issubset(set(previous_active_ranks))
            and target_owned_local_expert_count > 0
            and (
                envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE == 1
                or (
                    envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE == 2
                    and hybrid_resident_capacity > 0
                    and target_owned_local_expert_count
                    <= hybrid_resident_capacity
                )
            ))
        use_direct_npu_slot_import = (
            requires_redundant_direct_npu
            and can_direct_fill_loaded_slots
        )
        if requires_redundant_direct_npu and not can_direct_fill_loaded_slots:
            raise RuntimeError(
                "Redundant-expert elastic shrink requires preloaded NPU slot "
                f"capacity at layer={module.layer_idx}, but got "
                f"target_owned_local={target_owned_local_expert_count}, "
                f"loaded_weight_capacity={loaded_weight_capacity}, "
                f"w13_rows={w13_rows}, w2_rows={w2_rows}."
            )

        if use_hybrid_cpu_swap:
            valid_source_ranks = sorted(
                int(rank) for rank in cpu_import_source_rank.values()
                if rank is not None)
            if (module.layer_idx == 0 and valid_source_ranks
                    and current_rank == valid_source_ranks[0]):
                resident_capacity = (
                    module._get_hybrid_resident_capacity()
                    if hasattr(module, "_get_hybrid_resident_capacity") else -1)
                logger.info(
                    "Elastic shrink preload selected hybrid import path: rank=%s layer=%s active_ranks=%s target_owned_local=%s resident_capacity=%s",
                    self.rank,
                    module.layer_idx,
                    active_ranks,
                    target_owned_local_expert_count,
                    resident_capacity,
                )
            return self._stream_lossless_hybrid_import_weights_p2p(
                module=module,
                active_ranks=active_ranks,
                source_cpu_group=source_cpu_group,
                source_device_group=source_device_group,
                local_needed_cpu_import_ids=local_needed_cpu_import_ids,
                cpu_import_source_rank=cpu_import_source_rank,
                cpu_import_target_rank=cpu_import_target_rank,
                cpu_import_expert_filter=mode5_cpu_import_experts,
                participate_only=participate_only)

        execution_mode = int(envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE)
        zero_redundancy_paired_npu_import = (
            execution_mode != 3
            and getattr(module, "global_redundant_expert_num", 0) <= 0
            and len(previous_active_ranks) == 2 * len(active_ranks)
            and set(active_ranks).issubset(set(previous_active_ranks)))
        disable_direct_npu_import = _env_flag(
            "VLLM_ASCEND_MODE1_DISABLE_DIRECT_NPU_IMPORT", "0")
        use_npu_import = (
            not disable_direct_npu_import
            and (zero_redundancy_paired_npu_import
                 or use_direct_npu_slot_import)
        )
        if (disable_direct_npu_import and module.layer_idx == 0
                and cpu_import_source_rank and current_rank == source_ranks[0]):
            logger.info(
                "Elastic shrink direct NPU import disabled by env: "
                "rank=%s layer=%s active_ranks=%s target_owned_local=%s "
                "zero_redundancy_pair=%s redundant_direct=%s; "
                "falling back to object_broadcast import",
                self.rank,
                module.layer_idx,
                active_ranks,
                target_owned_local_expert_count,
                zero_redundancy_paired_npu_import,
                use_direct_npu_slot_import,
            )

        if use_npu_import:
            import_start = time.perf_counter()
            direct_stats: dict[str, float | str] = {
                "transfer_mode": "direct_npu",
                "transfer_pairs": 0.0,
                "remote_experts": float(len(local_needed_cpu_import_ids)),
                "local_only_experts": 0.0,
                "chunks": 0.0,
                "slot_cache_refresh_ms": 0.0,
                "dry_run_export_ms": 0.0,
                "send_export_ms": 0.0,
                "send_export_source_select_ms": 0.0,
                "send_export_runtime_slot_map_ms": 0.0,
                "send_export_runtime_slot_cpu_hits": 0.0,
                "send_export_runtime_slot_npu_items": 0.0,
                "send_export_slot_cpu_hits": 0.0,
                "send_export_slot_npu_items": 0.0,
                "send_export_contiguous_chunks": 0.0,
                "send_export_index_select_chunks": 0.0,
                "slot_map_expert_cpu_ready": 0.0,
                "slot_map_loaded_cpu_ready": 0.0,
                "slot_map_diag_expert_cpu_ready": 0.0,
                "slot_map_diag_loaded_cpu_ready": 0.0,
                "send_export_map_ms": 0.0,
                "send_export_view_ms": 0.0,
                "send_export_alias_w13_ms": 0.0,
                "send_export_alias_w2_ms": 0.0,
                "send_pack_copy_ms": 0.0,
                "send_to_device_ms": 0.0,
                "send_post_ms": 0.0,
                "send_wait_ms": 0.0,
                "recv_alias_ms": 0.0,
                "recv_post_ms": 0.0,
                "recv_wait_ms": 0.0,
                "recv_to_cpu_ms": 0.0,
                "recv_store_ms": 0.0,
                "recv_direct_slot_chunks": 0.0,
                "recv_temp_buffer_chunks": 0.0,
            }
            w13_tail_shape = tuple(module.w13_weight.shape[1:])
            w2_tail_shape = tuple(module.w2_weight.shape[1:])
            # A paired shrink (16->8, 8->4, 4->2) with enough preallocated
            # loaded slots must receive directly into those slots.  Otherwise
            # the import silently falls back to temporary buffers and later CPU
            # materialization, which breaks the expected floor layout and can
            # leave the next MC2/runtime state inconsistent.
            direct_fill_preallocated_loaded = (
                bool(
                    getattr(module,
                            "lossless_zero_redundancy_preallocated_loaded",
                            False))
                or use_direct_npu_slot_import
                or (zero_redundancy_paired_npu_import
                    and can_direct_fill_loaded_slots))
            allow_scalar_direct_npu_import = _env_flag(
                "VLLM_ASCEND_MODE1_ALLOW_SCALAR_DIRECT_NPU_IMPORT", "0")
            batch_direct_npu_import = (
                direct_fill_preallocated_loaded and (
                    _env_flag("VLLM_ASCEND_MODE1_BATCH_DIRECT_NPU_IMPORT",
                              "1")
                    or not allow_scalar_direct_npu_import))
            batch_experts = max(1, int(os.environ.get(
                "VLLM_ASCEND_MODE1_DIRECT_NPU_IMPORT_BATCH_EXPERTS", "8")))
            direct_verify_log = _env_flag(
                "VLLM_ASCEND_MODE1_DIRECT_NPU_IMPORT_VERIFY_LOG", "0")
            direct_verify_values = max(
                1,
                int(
                    os.environ.get(
                        "VLLM_ASCEND_MODE1_DIRECT_NPU_IMPORT_VERIFY_VALUES",
                        "8")))
            row_trace_log = _env_flag(
                "VLLM_ASCEND_MODE1_DIRECT_NPU_IMPORT_ROW_TRACE_LOG", "0")
            row_trace_layers = _env_int_set(
                "VLLM_ASCEND_MODE1_DIRECT_NPU_IMPORT_ROW_TRACE_LAYERS", "0")
            row_trace_active_rank_limit = max(
                1,
                int(
                    os.environ.get(
                        "VLLM_ASCEND_MODE1_DIRECT_NPU_IMPORT_ROW_TRACE_ACTIVE_RANK_LIMIT",
                        "8")))
            row_trace_rows = max(
                1,
                int(
                    os.environ.get(
                        "VLLM_ASCEND_MODE1_DIRECT_NPU_IMPORT_ROW_TRACE_ROWS",
                        "8")))
            direct_row_trace_enabled = (
                direct_verify_log
                and row_trace_log
                and int(module.layer_idx) in row_trace_layers
                and len(active_ranks) <= row_trace_active_rank_limit)
            if (module.layer_idx == 0 and current_rank == source_ranks[0]
                    and cpu_import_source_rank):
                logger.info(
                    "Elastic shrink preload selected direct NPU import path: rank=%s layer=%s active_ranks=%s target_owned_local=%s loaded_capacity=%s direct_fill=%s redundancy=%s zero_pair=%s slot_direct=%s can_direct_fill=%s batch=%s batch_experts=%s allow_scalar=%s",
                    self.rank,
                    module.layer_idx,
                    active_ranks,
                    target_owned_local_expert_count,
                    int(getattr(module, "loaded_weight_capacity", 0)),
                    direct_fill_preallocated_loaded,
                    int(getattr(module, "global_redundant_expert_num", 0)),
                    zero_redundancy_paired_npu_import,
                    use_direct_npu_slot_import,
                    can_direct_fill_loaded_slots,
                    batch_direct_npu_import,
                    batch_experts,
                    allow_scalar_direct_npu_import,
                )
            slot_map_status_fn = getattr(
                module, "lossless_export_slot_map_status", None)
            if callable(slot_map_status_fn):
                slot_map_status = slot_map_status_fn()
                direct_stats["slot_map_expert_cpu_ready"] = (
                    1.0 if slot_map_status.get("expert_cpu_ready") else 0.0)
                direct_stats["slot_map_loaded_cpu_ready"] = (
                    1.0 if slot_map_status.get("loaded_cpu_ready") else 0.0)
                direct_stats["slot_map_diag_expert_cpu_ready"] = (
                    1.0 if slot_map_status.get("diag_expert_cpu_ready") else 0.0)
                direct_stats["slot_map_diag_loaded_cpu_ready"] = (
                    1.0 if slot_map_status.get("diag_loaded_cpu_ready") else 0.0)
                if (module.layer_idx == 0 and current_rank in source_ranks
                        and len(active_ranks) == 2):
                    logger.info(
                        "Elastic shrink direct NPU export slot-map status: "
                        "rank=%s active_ranks=%s layer=%s source_rank=%s "
                        "status=%s",
                        self.rank, active_ranks, module.layer_idx,
                        current_rank, slot_map_status)
            recv_w13 = None
            recv_w2 = None
            if not direct_fill_preallocated_loaded:
                recv_w13 = torch.empty((1, ) + w13_tail_shape,
                                       device=module.expert_map.device,
                                       dtype=module.w13_weight.dtype)
                recv_w2 = torch.empty((1, ) + w2_tail_shape,
                                      device=module.expert_map.device,
                                      dtype=module.w2_weight.dtype)
            if (_env_flag(
                    "VLLM_ASCEND_MODE1_DIAG_REFRESH_NPU_EXPORT_SLOT_CACHE",
                    "0")
                    and current_rank in source_ranks):
                refresh_fn = getattr(
                    module, "refresh_lossless_npu_export_slot_cache", None)
                if callable(refresh_fn):
                    slot_cache_start_t = time.perf_counter()
                    slot_cache_stats = refresh_fn()
                    slot_cache_refresh_ms = (
                        time.perf_counter() - slot_cache_start_t) * 1000.0
                    direct_stats["slot_cache_refresh_ms"] = (
                        float(direct_stats["slot_cache_refresh_ms"]) +
                        slot_cache_refresh_ms)
                    if len(active_ranks) == 2 and module.layer_idx == 0:
                        logger.info(
                            "Elastic shrink direct NPU export slot-cache refresh: "
                            "rank=%s active_ranks=%s layer=%s "
                            "refresh_ms=%.2f stats=%s",
                            self.rank, active_ranks, module.layer_idx,
                            slot_cache_refresh_ms, slot_cache_stats)
            if (len(active_ranks) == 2 and module.layer_idx == 0
                    and _env_flag(
                        "VLLM_ASCEND_MODE1_DIAG_DIRECT_NPU_EXPORT_DRY_RUN",
                        "0")):
                for source_rank in source_ranks:
                    source_export_ids = export_ids_per_source_rank.get(
                        source_rank, [])
                    if current_rank != source_rank or not source_export_ids:
                        continue
                    dry_expert_id = source_export_ids[0]
                    dry_target_rank = cpu_import_target_rank.get(dry_expert_id)
                    dry_run_start_t = time.perf_counter()
                    dry_w13, dry_w2 = module.export_lossless_expert_npu_weights(
                        [dry_expert_id])
                    dry_run_ms = (
                        time.perf_counter() - dry_run_start_t) * 1000.0
                    direct_stats["dry_run_export_ms"] = (
                        float(direct_stats["dry_run_export_ms"]) + dry_run_ms)
                    dry_debug = getattr(
                        module, "_last_lossless_npu_export_debug", {})
                    logger.info(
                        "Elastic shrink direct NPU export dry-run: rank=%s "
                        "active_ranks=%s layer=%s source_rank=%s target_rank=%s "
                        "expert_id=%s export_ms=%.2f debug=%s",
                        self.rank, active_ranks, module.layer_idx, source_rank,
                        dry_target_rank, dry_expert_id, dry_run_ms, dry_debug)
                    del dry_w13, dry_w2
            def _build_contiguous_direct_npu_chunks(
                    expert_ids: list[int]) -> list[list[int]]:
                if not expert_ids:
                    return []
                missing_source_slots = [
                    int(expert_id) for expert_id in expert_ids
                    if int(expert_id) not in source_slot_by_expert
                ]
                missing_target_slots = [
                    int(expert_id) for expert_id in expert_ids
                    if int(expert_id) not in all_import_slot_by_expert
                ]
                invalid_source_slots = [
                    int(expert_id) for expert_id in expert_ids
                    if int(expert_id) in source_slot_by_expert
                    and int(source_slot_by_expert[int(expert_id)]) < 0
                ]
                invalid_target_slots = [
                    int(expert_id) for expert_id in expert_ids
                    if int(expert_id) in all_import_slot_by_expert
                    and int(all_import_slot_by_expert[int(expert_id)]) < 0
                ]
                if (missing_source_slots or missing_target_slots
                        or invalid_source_slots or invalid_target_slots):
                    raise RuntimeError(
                        "Mode1 batch direct NPU import requires source and "
                        "target slot metadata to avoid the known slow "
                        "index_select/scalar fallback paths. "
                        f"layer={module.layer_idx} "
                        f"missing_source_slots={missing_source_slots[:16]} "
                        f"missing_target_slots={missing_target_slots[:16]} "
                        f"invalid_source_slots={invalid_source_slots[:16]} "
                        f"invalid_target_slots={invalid_target_slots[:16]} "
                        f"count_source={len(missing_source_slots)} "
                        f"count_target={len(missing_target_slots)} "
                        f"count_invalid_source={len(invalid_source_slots)} "
                        f"count_invalid_target={len(invalid_target_slots)}")
                ordered_ids = sorted(
                    [int(expert_id) for expert_id in expert_ids],
                    key=lambda expert_id: (
                        int(source_slot_by_expert[int(expert_id)]),
                        int(all_import_slot_by_expert[int(expert_id)]),
                        int(expert_id),
                    ))
                chunks: list[list[int]] = []
                current: list[int] = []
                prev_source_slot: int | None = None
                prev_target_slot: int | None = None
                for expert_id in ordered_ids:
                    source_slot = int(source_slot_by_expert[int(expert_id)])
                    target_slot = int(all_import_slot_by_expert[int(expert_id)])
                    starts_new_chunk = (
                        not current or len(current) >= batch_experts
                        or prev_source_slot is None
                        or prev_target_slot is None
                        or source_slot != prev_source_slot + 1
                        or target_slot != prev_target_slot + 1)
                    if starts_new_chunk:
                        if current:
                            chunks.append(current)
                        current = [expert_id]
                    else:
                        current.append(expert_id)
                    prev_source_slot = source_slot
                    prev_target_slot = target_slot
                if current:
                    chunks.append(current)
                return chunks

            if batch_direct_npu_import:
                for source_rank in source_ranks:
                    source_export_ids = export_ids_per_source_rank.get(
                        source_rank, [])
                    if not source_export_ids:
                        continue
                    export_ids_by_target: dict[int, list[int]] = {}
                    for expert_id in source_export_ids:
                        target_rank = cpu_import_target_rank.get(expert_id)
                        if target_rank is None:
                            raise RuntimeError(
                                f"Missing lossless NPU import target for expert {expert_id} "
                                f"at layer={module.layer_idx}.")
                        export_ids_by_target.setdefault(
                            int(target_rank), []).append(int(expert_id))
                    for target_rank in sorted(export_ids_by_target):
                        target_export_ids = _build_contiguous_direct_npu_chunks(
                            export_ids_by_target[target_rank])
                        if (len(active_ranks) == 2 and module.layer_idx == 0
                                and current_rank == source_rank):
                            chunk_plan = []
                            for chunk_ids_for_log in target_export_ids[:8]:
                                first_expert = int(chunk_ids_for_log[0])
                                last_expert = int(chunk_ids_for_log[-1])
                                chunk_plan.append({
                                    "rows": len(chunk_ids_for_log),
                                    "experts": (first_expert, last_expert),
                                    "source_slots": (
                                        int(source_slot_by_expert[first_expert]),
                                        int(source_slot_by_expert[last_expert])),
                                    "target_slots": (
                                        int(all_import_slot_by_expert[
                                            first_expert]),
                                        int(all_import_slot_by_expert[
                                            last_expert])),
                                })
                            logger.info(
                                "Elastic shrink direct NPU batch chunk plan: "
                                "rank=%s active_ranks=%s layer=%s "
                                "source_rank=%s target_rank=%s experts=%s "
                                "chunks=%s batch_experts=%s plan_head=%s",
                                self.rank, active_ranks, module.layer_idx,
                                source_rank, target_rank,
                                len(export_ids_by_target[target_rank]),
                                len(target_export_ids), batch_experts,
                                chunk_plan)
                        for chunk_ids in target_export_ids:
                            chunk_rows = len(chunk_ids)
                            if current_rank == source_rank:
                                export_start_t = time.perf_counter()
                                first_expert = int(chunk_ids[0])
                                source_start_slot = int(
                                    source_slot_by_expert[first_expert])
                                allow_direct_source_range_import = _env_flag(
                                    "VLLM_ASCEND_MODE1_ALLOW_DIRECT_SOURCE_RANGE_IMPORT",
                                    "1")
                                send_range_fn = getattr(
                                    module,
                                    "get_lossless_expert_npu_slot_range_send_buffers",
                                    None)
                                used_direct_source_range = False
                                if (allow_direct_source_range_import
                                        and callable(send_range_fn)):
                                    export_w13, export_w2 = send_range_fn(
                                        source_start_slot, chunk_rows)
                                    used_direct_source_range = True
                                else:
                                    export_w13, export_w2 = (
                                        module.
                                        export_lossless_expert_npu_weights(
                                            chunk_ids))
                                export_ms = (
                                    time.perf_counter() - export_start_t
                                ) * 1000.0
                                direct_stats["send_export_ms"] = (
                                    float(direct_stats["send_export_ms"]) +
                                    export_ms)
                                if used_direct_source_range:
                                    direct_stats["send_export_view_ms"] = (
                                        float(direct_stats[
                                            "send_export_view_ms"]) + export_ms)
                                    direct_stats[
                                        "send_export_contiguous_chunks"] = (
                                            float(direct_stats[
                                                "send_export_contiguous_chunks"])
                                            + 1.0)
                                else:
                                    direct_stats["send_pack_copy_ms"] = (
                                        float(direct_stats[
                                            "send_pack_copy_ms"]) + export_ms)
                                export_debug = (
                                    {}
                                    if used_direct_source_range else getattr(
                                        module,
                                        "_last_lossless_npu_export_debug", {}))
                                if export_debug:
                                    direct_stats["send_export_source_select_ms"] = (
                                        float(direct_stats[
                                            "send_export_source_select_ms"]) +
                                        float(export_debug.get(
                                            "source_select_ms", 0.0)))
                                    direct_stats[
                                        "send_export_runtime_slot_map_ms"] = (
                                            float(direct_stats[
                                                "send_export_runtime_slot_map_ms"])
                                            + float(export_debug.get(
                                                "runtime_slot_map_ms", 0.0)))
                                    runtime_lookup_source = str(
                                        export_debug.get(
                                            "runtime_slot_lookup_source", ""))
                                    export_lookup_source = str(
                                        export_debug.get(
                                            "export_slot_lookup_source", ""))
                                    if runtime_lookup_source.endswith("_cpu"):
                                        direct_stats[
                                            "send_export_runtime_slot_cpu_hits"] = (
                                                float(direct_stats[
                                                    "send_export_runtime_slot_cpu_hits"])
                                                + float(chunk_rows))
                                    elif runtime_lookup_source == "npu_item":
                                        direct_stats[
                                            "send_export_runtime_slot_npu_items"] = (
                                                float(direct_stats[
                                                    "send_export_runtime_slot_npu_items"])
                                                + float(chunk_rows))
                                    if export_lookup_source.endswith("_cpu"):
                                        direct_stats[
                                            "send_export_slot_cpu_hits"] = (
                                                float(direct_stats[
                                                    "send_export_slot_cpu_hits"])
                                                + float(chunk_rows))
                                    elif export_lookup_source == "npu_item":
                                        direct_stats[
                                            "send_export_slot_npu_items"] = (
                                                float(direct_stats[
                                                    "send_export_slot_npu_items"])
                                                + float(chunk_rows))
                                    direct_stats["send_export_map_ms"] = (
                                        float(direct_stats[
                                            "send_export_map_ms"]) +
                                        float(export_debug.get("map_ms", 0.0)))
                                    direct_stats["send_export_view_ms"] = (
                                        float(direct_stats[
                                            "send_export_view_ms"]) +
                                        float(export_debug.get("view_ms", 0.0)))
                                    direct_stats["send_export_alias_w13_ms"] = (
                                        float(direct_stats[
                                            "send_export_alias_w13_ms"]) +
                                        float(export_debug.get(
                                            "alias_w13_ms", 0.0)))
                                    direct_stats["send_export_alias_w2_ms"] = (
                                        float(direct_stats[
                                            "send_export_alias_w2_ms"]) +
                                        float(export_debug.get(
                                            "alias_w2_ms", 0.0)))
                                    if export_debug.get(
                                            "local_slots_contiguous", False):
                                        direct_stats[
                                            "send_export_contiguous_chunks"] = (
                                                float(direct_stats[
                                                    "send_export_contiguous_chunks"])
                                                + 1.0)
                                    else:
                                        direct_stats[
                                            "send_export_index_select_chunks"] = (
                                                float(direct_stats[
                                                    "send_export_index_select_chunks"])
                                            + 1.0)
                                if (direct_verify_log and module.layer_idx == 0
                                        and (len(active_ranks) <= 2
                                             or direct_row_trace_enabled)):
                                    first_target_slot = int(
                                        all_import_slot_by_expert[first_expert])
                                    trace_rows = list(
                                        range(min(chunk_rows, row_trace_rows)))
                                    source_rows = [
                                        source_start_slot + row
                                        for row in trace_rows
                                    ]
                                    logger.warning(
                                        "Mode1 direct NPU import send verify: "
                                        "rank=%s active_ranks=%s layer=%s "
                                        "source_rank=%s target_rank=%s "
                                        "experts=%s first_expert=%s "
                                        "source_slot=%s target_slot=%s "
                                        "direct_source_range=%s export_meta_w13=%s "
                                        "export_meta_w2=%s source_w13_rows=%s "
                                        "source_w2_rows=%s export_w13_rows=%s "
                                        "export_w2_rows=%s export_debug=%s",
                                        self.rank,
                                        active_ranks,
                                        module.layer_idx,
                                        source_rank,
                                        target_rank,
                                        list(map(int, chunk_ids[:8])),
                                        first_expert,
                                        source_start_slot,
                                        first_target_slot,
                                        used_direct_source_range,
                                        _mode1_diag_tensor_meta(export_w13),
                                        _mode1_diag_tensor_meta(export_w2),
                                        _mode1_diag_tensor_rows_stats(
                                            module.w13_weight,
                                            source_rows,
                                            sample_values=direct_verify_values),
                                        _mode1_diag_tensor_rows_stats(
                                            module.w2_weight,
                                            source_rows,
                                            sample_values=direct_verify_values),
                                        _mode1_diag_tensor_rows_stats(
                                            export_w13,
                                            trace_rows,
                                            sample_values=direct_verify_values),
                                        _mode1_diag_tensor_rows_stats(
                                            export_w2,
                                            trace_rows,
                                            sample_values=direct_verify_values),
                                        export_debug,
                                    )
                                send_post_start_t = time.perf_counter()
                                send_w13 = torch.distributed.isend(
                                    export_w13,
                                    dst=target_rank,
                                    group=source_device_group)
                                send_w2 = torch.distributed.isend(
                                    export_w2,
                                    dst=target_rank,
                                    group=source_device_group)
                                direct_stats["send_post_ms"] = (
                                    float(direct_stats["send_post_ms"]) +
                                    (time.perf_counter() - send_post_start_t) *
                                    1000.0)
                                send_wait_start_t = time.perf_counter()
                                send_w13.wait()
                                send_w2.wait()
                                direct_stats["send_wait_ms"] = (
                                    float(direct_stats["send_wait_ms"]) +
                                    (time.perf_counter() -
                                     send_wait_start_t) * 1000.0)
                                direct_stats["transfer_pairs"] = (
                                    float(direct_stats["transfer_pairs"]) +
                                    float(chunk_rows))
                                direct_stats["chunks"] = (
                                    float(direct_stats["chunks"]) + 1.0)
                                del export_w13, export_w2
                                continue
                            if (participate_only
                                    or current_rank != target_rank):
                                continue
                            missing_ids = [
                                expert_id for expert_id in chunk_ids
                                if expert_id not in local_needed_cpu_import_ids
                            ]
                            if missing_ids:
                                raise RuntimeError(
                                    "Direct NPU batch import target is missing "
                                    f"local slots at layer={module.layer_idx}: "
                                    f"rank={self.rank} source_rank={source_rank} "
                                    f"target_rank={target_rank} missing={missing_ids[:8]}")
                            target_slots = [
                                local_import_slot_by_expert[int(expert_id)]
                                for expert_id in chunk_ids
                            ]
                            contiguous_slots = (
                                target_slots == list(
                                    range(target_slots[0],
                                          target_slots[0] + chunk_rows))
                            )
                            recv_alias_start_t = time.perf_counter()
                            direct_recv_to_slots = False
                            if contiguous_slots:
                                recv_range_fn = getattr(
                                    module,
                                    "get_lossless_expert_npu_slot_range_recv_buffers",
                                    None)
                                if callable(recv_range_fn):
                                    recv_target_w13, recv_target_w2 = recv_range_fn(
                                        int(target_slots[0]), int(chunk_rows))
                                    direct_recv_to_slots = True
                                    direct_stats["recv_direct_slot_chunks"] = (
                                        float(direct_stats[
                                            "recv_direct_slot_chunks"]) + 1.0)
                                else:
                                    recv_target_w13 = torch.empty(
                                        (chunk_rows, ) + w13_tail_shape,
                                        device=module.w13_weight.device,
                                        dtype=module.w13_weight.dtype)
                                    recv_target_w2 = torch.empty(
                                        (chunk_rows, ) + w2_tail_shape,
                                        device=module.w2_weight.device,
                                        dtype=module.w2_weight.dtype)
                                    direct_stats["recv_temp_buffer_chunks"] = (
                                        float(direct_stats[
                                            "recv_temp_buffer_chunks"]) + 1.0)
                            else:
                                recv_target_w13 = torch.empty(
                                    (chunk_rows, ) + w13_tail_shape,
                                    device=module.w13_weight.device,
                                    dtype=module.w13_weight.dtype)
                                recv_target_w2 = torch.empty(
                                    (chunk_rows, ) + w2_tail_shape,
                                    device=module.w2_weight.device,
                                    dtype=module.w2_weight.dtype)
                                direct_stats["recv_temp_buffer_chunks"] = (
                                    float(direct_stats[
                                        "recv_temp_buffer_chunks"]) + 1.0)
                            direct_stats["recv_alias_ms"] = (
                                float(direct_stats["recv_alias_ms"]) +
                                (time.perf_counter() - recv_alias_start_t) *
                                1000.0)
                            trace_rows = list(
                                range(min(chunk_rows, row_trace_rows)))
                            target_trace_rows = [
                                int(target_slots[row])
                                for row in trace_rows
                            ]
                            if direct_row_trace_enabled:
                                logger.warning(
                                    "Mode1 direct NPU import recv before: "
                                    "rank=%s active_ranks=%s layer=%s "
                                    "source_rank=%s target_rank=%s experts=%s "
                                    "target_slots=%s direct_recv_to_slots=%s "
                                    "contiguous_slots=%s recv_meta_w13=%s "
                                    "recv_meta_w2=%s target_before_w13_rows=%s "
                                    "target_before_w2_rows=%s",
                                    self.rank,
                                    active_ranks,
                                    module.layer_idx,
                                    source_rank,
                                    target_rank,
                                    list(map(int, chunk_ids[:row_trace_rows])),
                                    target_trace_rows,
                                    direct_recv_to_slots,
                                    contiguous_slots,
                                    _mode1_diag_tensor_meta(recv_target_w13),
                                    _mode1_diag_tensor_meta(recv_target_w2),
                                    _mode1_diag_tensor_rows_stats(
                                        module.w13_weight,
                                        target_trace_rows,
                                        sample_values=direct_verify_values),
                                    _mode1_diag_tensor_rows_stats(
                                        module.w2_weight,
                                        target_trace_rows,
                                        sample_values=direct_verify_values),
                                )
                            recv_post_start_t = time.perf_counter()
                            recv_req_w13 = torch.distributed.irecv(
                                recv_target_w13,
                                src=source_rank,
                                group=source_device_group)
                            recv_req_w2 = torch.distributed.irecv(
                                recv_target_w2,
                                src=source_rank,
                                group=source_device_group)
                            direct_stats["recv_post_ms"] = (
                                float(direct_stats["recv_post_ms"]) +
                                (time.perf_counter() - recv_post_start_t) *
                                1000.0)
                            recv_wait_start_t = time.perf_counter()
                            recv_req_w13.wait()
                            recv_req_w2.wait()
                            direct_stats["recv_wait_ms"] = (
                                float(direct_stats["recv_wait_ms"]) +
                                (time.perf_counter() - recv_wait_start_t) *
                                1000.0)
                            if direct_row_trace_enabled:
                                logger.warning(
                                    "Mode1 direct NPU import recv after_irecv: "
                                    "rank=%s active_ranks=%s layer=%s "
                                    "source_rank=%s target_rank=%s experts=%s "
                                    "target_slots=%s direct_recv_to_slots=%s "
                                    "recv_w13_rows=%s recv_w2_rows=%s "
                                    "target_after_irecv_w13_rows=%s "
                                    "target_after_irecv_w2_rows=%s",
                                    self.rank,
                                    active_ranks,
                                    module.layer_idx,
                                    source_rank,
                                    target_rank,
                                    list(map(int, chunk_ids[:row_trace_rows])),
                                    target_trace_rows,
                                    direct_recv_to_slots,
                                    _mode1_diag_tensor_rows_stats(
                                        recv_target_w13,
                                        trace_rows,
                                        sample_values=direct_verify_values),
                                    _mode1_diag_tensor_rows_stats(
                                        recv_target_w2,
                                        trace_rows,
                                        sample_values=direct_verify_values),
                                    _mode1_diag_tensor_rows_stats(
                                        module.w13_weight,
                                        target_trace_rows,
                                        sample_values=direct_verify_values),
                                    _mode1_diag_tensor_rows_stats(
                                        module.w2_weight,
                                        target_trace_rows,
                                        sample_values=direct_verify_values),
                                )
                            store_start_t = time.perf_counter()
                            if direct_recv_to_slots:
                                pass
                            elif contiguous_slots:
                                first_slot = target_slots[0]
                                module.w13_weight[
                                    first_slot:first_slot + chunk_rows].copy_(
                                        recv_target_w13)
                                module.w2_weight[
                                    first_slot:first_slot + chunk_rows].copy_(
                                        recv_target_w2)
                            else:
                                for row_idx, target_slot in enumerate(
                                        target_slots):
                                    module.w13_weight[
                                        target_slot:target_slot + 1].copy_(
                                            recv_target_w13[
                                                row_idx:row_idx + 1])
                                    module.w2_weight[
                                        target_slot:target_slot + 1].copy_(
                                            recv_target_w2[row_idx:row_idx +
                                                           1])
                            direct_stats["recv_store_ms"] = (
                                float(direct_stats["recv_store_ms"]) +
                                (time.perf_counter() - store_start_t) *
                                1000.0)
                            if direct_row_trace_enabled:
                                logger.warning(
                                    "Mode1 direct NPU import recv after_store: "
                                    "rank=%s active_ranks=%s layer=%s "
                                    "source_rank=%s target_rank=%s experts=%s "
                                    "target_slots=%s direct_recv_to_slots=%s "
                                    "target_after_store_w13_rows=%s "
                                    "target_after_store_w2_rows=%s",
                                    self.rank,
                                    active_ranks,
                                    module.layer_idx,
                                    source_rank,
                                    target_rank,
                                    list(map(int, chunk_ids[:row_trace_rows])),
                                    target_trace_rows,
                                    direct_recv_to_slots,
                                    _mode1_diag_tensor_rows_stats(
                                        module.w13_weight,
                                        target_trace_rows,
                                        sample_values=direct_verify_values),
                                    _mode1_diag_tensor_rows_stats(
                                        module.w2_weight,
                                        target_trace_rows,
                                        sample_values=direct_verify_values),
                                )
                            for expert_id, target_slot in zip(
                                    chunk_ids, target_slots):
                                local_direct_import_slots[int(expert_id)] = (
                                    int(target_slot))
                            if (direct_verify_log and module.layer_idx == 0
                                    and len(active_ranks) <= 2):
                                first_expert = int(chunk_ids[0])
                                first_slot = int(target_slots[0])
                                logger.warning(
                                    "Mode1 direct NPU import recv verify: "
                                    "rank=%s active_ranks=%s layer=%s "
                                    "source_rank=%s target_rank=%s "
                                    "experts=%s first_expert=%s target_slot=%s "
                                    "direct_recv_to_slots=%s contiguous_slots=%s "
                                    "w13_slot=%s w2_slot=%s",
                                    self.rank,
                                    active_ranks,
                                    module.layer_idx,
                                    source_rank,
                                    target_rank,
                                    list(map(int, chunk_ids[:8])),
                                    first_expert,
                                    first_slot,
                                    direct_recv_to_slots,
                                    contiguous_slots,
                                    _mode1_diag_tensor_row_stats(
                                        module.w13_weight,
                                        first_slot,
                                        sample_values=direct_verify_values),
                                    _mode1_diag_tensor_row_stats(
                                        module.w2_weight,
                                        first_slot,
                                        sample_values=direct_verify_values),
                                )
                            direct_stats["transfer_pairs"] = (
                                float(direct_stats["transfer_pairs"]) +
                                float(chunk_rows))
                            direct_stats["chunks"] = (
                                float(direct_stats["chunks"]) + 1.0)
                            del recv_target_w13, recv_target_w2
            else:
                for source_rank in source_ranks:
                    source_export_ids = export_ids_per_source_rank.get(
                        source_rank, [])
                    if not source_export_ids:
                        continue
                    for expert_id in source_export_ids:
                        target_rank = cpu_import_target_rank.get(expert_id)
                        if target_rank is None:
                            raise RuntimeError(
                                f"Missing lossless NPU import target for expert {expert_id} "
                                f"at layer={module.layer_idx}.")
                        if current_rank == source_rank:
                            export_start_t = time.perf_counter()
                            export_w13, export_w2 = module.export_lossless_expert_npu_weights(
                                [expert_id])
                            export_ms = (
                                time.perf_counter() - export_start_t) * 1000.0
                            direct_stats["send_export_ms"] = (
                                float(direct_stats["send_export_ms"]) + export_ms)
                            export_debug = getattr(
                                module, "_last_lossless_npu_export_debug", {})
                            if export_debug:
                                direct_stats["send_export_source_select_ms"] = (
                                    float(direct_stats[
                                        "send_export_source_select_ms"]) +
                                    float(
                                        export_debug.get("source_select_ms", 0.0)))
                                direct_stats["send_export_runtime_slot_map_ms"] = (
                                    float(direct_stats[
                                        "send_export_runtime_slot_map_ms"]) +
                                    float(
                                        export_debug.get("runtime_slot_map_ms",
                                                         0.0)))
                                runtime_lookup_source = str(
                                    export_debug.get("runtime_slot_lookup_source",
                                                     ""))
                                export_lookup_source = str(
                                    export_debug.get("export_slot_lookup_source",
                                                     ""))
                                if runtime_lookup_source.endswith("_cpu"):
                                    direct_stats[
                                        "send_export_runtime_slot_cpu_hits"] = (
                                            float(direct_stats[
                                                "send_export_runtime_slot_cpu_hits"])
                                            + 1.0)
                                elif runtime_lookup_source == "npu_item":
                                    direct_stats[
                                        "send_export_runtime_slot_npu_items"] = (
                                            float(direct_stats[
                                                "send_export_runtime_slot_npu_items"])
                                            + 1.0)
                                if export_lookup_source.endswith("_cpu"):
                                    direct_stats["send_export_slot_cpu_hits"] = (
                                        float(direct_stats[
                                            "send_export_slot_cpu_hits"]) + 1.0)
                                elif export_lookup_source == "npu_item":
                                    direct_stats["send_export_slot_npu_items"] = (
                                        float(direct_stats[
                                            "send_export_slot_npu_items"]) + 1.0)
                                direct_stats["send_export_map_ms"] = (
                                    float(direct_stats["send_export_map_ms"]) +
                                    float(export_debug.get("map_ms", 0.0)))
                                direct_stats["send_export_view_ms"] = (
                                    float(direct_stats["send_export_view_ms"]) +
                                    float(export_debug.get("view_ms", 0.0)))
                                direct_stats["send_export_alias_w13_ms"] = (
                                    float(direct_stats["send_export_alias_w13_ms"]) +
                                    float(export_debug.get("alias_w13_ms", 0.0)))
                                direct_stats["send_export_alias_w2_ms"] = (
                                    float(direct_stats["send_export_alias_w2_ms"]) +
                                    float(export_debug.get("alias_w2_ms", 0.0)))
                            if (direct_verify_log and module.layer_idx == 0
                                    and len(active_ranks) <= 2):
                                source_slot = int(
                                    source_slot_by_expert.get(int(expert_id), -1))
                                target_slot = int(
                                    all_import_slot_by_expert.get(int(expert_id),
                                                                  -1))
                                logger.warning(
                                    "Mode1 direct NPU scalar send verify: "
                                    "rank=%s active_ranks=%s layer=%s "
                                    "source_rank=%s target_rank=%s expert=%s "
                                    "source_slot=%s target_slot=%s w13=%s w2=%s",
                                    self.rank,
                                    active_ranks,
                                    module.layer_idx,
                                    source_rank,
                                    target_rank,
                                    int(expert_id),
                                    source_slot,
                                    target_slot,
                                    _mode1_diag_tensor_row_stats(
                                        export_w13,
                                        0,
                                        sample_values=direct_verify_values),
                                    _mode1_diag_tensor_row_stats(
                                        export_w2,
                                        0,
                                        sample_values=direct_verify_values),
                                )
                            slow_export_threshold_ms = float(os.environ.get(
                                "VLLM_ASCEND_MODE1_DIAG_SLOW_EXPORT_LOG_MS",
                                "1000"))
                            if (len(active_ranks) == 2
                                    and export_ms >= slow_export_threshold_ms):
                                logger.info(
                                    "Elastic shrink direct NPU slow export: "
                                    "rank=%s active_ranks=%s layer=%s "
                                    "source_rank=%s target_rank=%s expert_id=%s "
                                    "export_ms=%.2f debug=%s",
                                    self.rank, active_ranks, module.layer_idx,
                                    source_rank, target_rank, expert_id,
                                    export_ms, export_debug)
                            send_post_start_t = time.perf_counter()
                            send_w13 = torch.distributed.isend(
                                export_w13,
                                dst=target_rank,
                                group=source_device_group)
                            send_w2 = torch.distributed.isend(
                                export_w2,
                                dst=target_rank,
                                group=source_device_group)
                            direct_stats["send_post_ms"] = (
                                float(direct_stats["send_post_ms"]) +
                                (time.perf_counter() - send_post_start_t) *
                                1000.0)
                            send_wait_start_t = time.perf_counter()
                            send_w13.wait()
                            send_w2.wait()
                            direct_stats["send_wait_ms"] = (
                                float(direct_stats["send_wait_ms"]) +
                                (time.perf_counter() - send_wait_start_t) *
                                1000.0)
                            direct_stats["transfer_pairs"] = (
                                float(direct_stats["transfer_pairs"]) + 1.0)
                            continue
                        if ((not participate_only)
                                and current_rank == target_rank
                                and expert_id in local_needed_cpu_import_ids):
                            recv_alias_start_t = time.perf_counter()
                            if direct_fill_preallocated_loaded:
                                target_slot = local_import_slot_by_expert[expert_id]
                                recv_buf_fn = getattr(
                                    module,
                                    "get_lossless_expert_npu_slot_recv_buffers",
                                    None)
                                if callable(recv_buf_fn):
                                    recv_target_w13, recv_target_w2 = recv_buf_fn(
                                        target_slot)
                                else:
                                    recv_target_w13 = module.w13_weight[
                                        target_slot:target_slot + 1]
                                    recv_target_w2 = module.w2_weight[
                                        target_slot:target_slot + 1]
                            else:
                                recv_target_w13 = recv_w13
                                recv_target_w2 = recv_w2
                            direct_stats["recv_alias_ms"] = (
                                float(direct_stats["recv_alias_ms"]) +
                                (time.perf_counter() - recv_alias_start_t) *
                                1000.0)
                            recv_post_start_t = time.perf_counter()
                            recv_req_w13 = torch.distributed.irecv(
                                recv_target_w13,
                                src=source_rank,
                                group=source_device_group)
                            recv_req_w2 = torch.distributed.irecv(
                                recv_target_w2,
                                src=source_rank,
                                group=source_device_group)
                            direct_stats["recv_post_ms"] = (
                                float(direct_stats["recv_post_ms"]) +
                                (time.perf_counter() - recv_post_start_t) *
                                1000.0)
                            recv_wait_start_t = time.perf_counter()
                            recv_req_w13.wait()
                            recv_req_w2.wait()
                            direct_stats["recv_wait_ms"] = (
                                float(direct_stats["recv_wait_ms"]) +
                                (time.perf_counter() - recv_wait_start_t) *
                                1000.0)
                            if not direct_fill_preallocated_loaded:
                                assert recv_w13 is not None and recv_w2 is not None
                                local_cpu_import_weights[expert_id] = (
                                    recv_w13[0].detach().cpu(),
                                    recv_w2[0].detach().cpu(),
                                )
                            else:
                                local_direct_import_slots[expert_id] = target_slot
                                if (direct_verify_log and module.layer_idx == 0
                                        and len(active_ranks) <= 2):
                                    logger.warning(
                                        "Mode1 direct NPU scalar recv verify: "
                                        "rank=%s active_ranks=%s layer=%s "
                                        "source_rank=%s target_rank=%s expert=%s "
                                        "target_slot=%s w13_slot=%s w2_slot=%s",
                                        self.rank,
                                        active_ranks,
                                        module.layer_idx,
                                        source_rank,
                                        target_rank,
                                        int(expert_id),
                                        int(target_slot),
                                        _mode1_diag_tensor_row_stats(
                                            module.w13_weight,
                                            int(target_slot),
                                            sample_values=direct_verify_values),
                                        _mode1_diag_tensor_row_stats(
                                            module.w2_weight,
                                            int(target_slot),
                                            sample_values=direct_verify_values),
                                    )
            if (not participate_only and my_active_idx is not None
                    and module.layer_idx == 0 and local_needed_cpu_import_ids):
                if (direct_verify_log and _env_flag(
                        "VLLM_ASCEND_MODE1_DIRECT_NPU_IMPORT_POSTCHECK_LOG",
                        "1")):
                    try:
                        loaded_map_values: list[int] = []
                        expert_map_values: list[int] = []
                        log2phy_values: list[int] = []
                        loaded_map = getattr(module, "loaded_expert_map", None)
                        expert_map = getattr(module, "expert_map", None)
                        log2phy = getattr(module, "log2phy", None)
                        if torch.is_tensor(loaded_map):
                            loaded_map_values = [
                                int(v)
                                for v in loaded_map.detach().cpu().tolist()
                            ]
                        if torch.is_tensor(expert_map):
                            expert_map_values = [
                                int(v)
                                for v in expert_map.detach().cpu().tolist()
                            ]
                        if torch.is_tensor(log2phy):
                            log2phy_values = [
                                int(v) for v in log2phy.detach().cpu().tolist()
                            ]
                        imported_experts = sorted(
                            int(expert_id)
                            for expert_id in local_needed_cpu_import_ids
                            if int(expert_id) in local_direct_import_slots)
                        sample_limit = max(
                            1,
                            int(
                                os.environ.get(
                                    "VLLM_ASCEND_MODE1_DIRECT_NPU_IMPORT_POSTCHECK_EXPERTS",
                                    "16")))
                        local_num_hint = max(
                            1, int(getattr(module, "local_num_experts", 1)))
                        rows: list[dict[str, object]] = []
                        slot_mismatches: list[dict[str, int]] = []
                        zero_like_w13 = 0
                        zero_like_w2 = 0
                        for expert_id in imported_experts[:sample_limit]:
                            target_slot = int(
                                local_direct_import_slots.get(expert_id, -1))
                            expected_slot = int(
                                local_import_slot_by_expert.get(expert_id, -1))
                            loaded_slot = (
                                loaded_map_values[expert_id]
                                if expert_id < len(loaded_map_values) else None)
                            active_slot = (
                                expert_map_values[expert_id]
                                if expert_id < len(expert_map_values) else None)
                            log2phy_slot = (
                                log2phy_values[expert_id]
                                if expert_id < len(log2phy_values) else None)
                            w13_stats = _mode1_diag_tensor_row_stats(
                                module.w13_weight,
                                target_slot,
                                sample_values=direct_verify_values)
                            w2_stats = _mode1_diag_tensor_row_stats(
                                module.w2_weight,
                                target_slot,
                                sample_values=direct_verify_values)
                            if bool(w13_stats.get("zero_like", False)):
                                zero_like_w13 += 1
                            if bool(w2_stats.get("zero_like", False)):
                                zero_like_w2 += 1
                            if target_slot != expected_slot:
                                slot_mismatches.append({
                                    "expert": expert_id,
                                    "target_slot": target_slot,
                                    "expected_slot": expected_slot,
                                })
                            rows.append({
                                "expert": expert_id,
                                "primary_owner_rank_hint": (
                                    expert_id // local_num_hint),
                                "primary_owner_slot_hint": (
                                    expert_id % local_num_hint),
                                "source_rank": int(
                                    cpu_import_source_rank.get(expert_id, -1)),
                                "target_rank": int(
                                    cpu_import_target_rank.get(expert_id, -1)),
                                "target_slot": target_slot,
                                "expected_slot": expected_slot,
                                "loaded_map_slot": loaded_slot,
                                "active_map_slot": active_slot,
                                "log2phy": log2phy_slot,
                                "w13_slot": w13_stats,
                                "w2_slot": w2_stats,
                            })
                        logger.warning(
                            "Mode1 direct NPU import postcheck: rank=%s "
                            "active_ranks=%s layer=%s imported=%s "
                            "needed=%s direct_slots=%s loaded_capacity=%s "
                            "target_owned_local=%s zero_like_w13=%s "
                            "zero_like_w2=%s slot_mismatches=%s rows=%s",
                            self.rank,
                            active_ranks,
                            module.layer_idx,
                            len(imported_experts),
                            len(local_needed_cpu_import_ids),
                            len(local_direct_import_slots),
                            int(getattr(module, "loaded_weight_capacity", -1)),
                            target_owned_local_expert_count,
                            zero_like_w13,
                            zero_like_w2,
                            slot_mismatches[:8],
                            rows,
                        )
                    except Exception:
                        logger.exception(
                            "Mode1 direct NPU import postcheck failed: rank=%s "
                            "active_ranks=%s layer=%s",
                            self.rank,
                            active_ranks,
                            module.layer_idx,
                        )
            direct_stats["total_ms"] = (
                time.perf_counter() - import_start) * 1000.0
            return (local_cpu_import_weights, local_direct_import_slots,
                    direct_stats)

        if (requires_redundant_direct_npu and cpu_import_source_rank
                and not disable_direct_npu_import):
            raise RuntimeError(
                "Redundant-expert elastic shrink fell back to CPU/object import "
                f"at layer={module.layer_idx}. This mode requires direct NPU "
                "P2P into preloaded expert slots."
            )

        for source_rank in source_ranks:
            source_export_ids = export_ids_per_source_rank.get(source_rank, [])
            source_payload = None
            if current_rank == source_rank and source_export_ids:
                source_payload = module.export_lossless_expert_cpu_weights(
                    source_export_ids)
            object_list = [source_payload]
            torch.distributed.broadcast_object_list(object_list,
                                                    src=source_rank,
                                                    group=source_cpu_group)
            received_payload = object_list[0]
            if (not participate_only) and local_needed_cpu_import_ids and received_payload:
                for expert_id in local_needed_cpu_import_ids:
                    if cpu_import_source_rank.get(expert_id) != source_rank:
                        continue
                    if expert_id not in received_payload:
                        raise RuntimeError(
                            f"from rank {source_rank} at layer={module.layer_idx}."
                        )
                    local_cpu_import_weights[expert_id] = received_payload[expert_id]
            del object_list
            del received_payload

        return (local_cpu_import_weights, local_direct_import_slots, {
            "transfer_mode": "object_broadcast",
        })

    def _preload_lossless_shrink_import_weights(self, active_ranks: list[int],
                                                world_group) -> None:
        self._lossless_preloaded_cpu_import_weights = {}
        self._lossless_preloaded_direct_import_slots = {}
        model_runner = getattr(self, "model_runner", None)
        model = getattr(model_runner, "model", None) if model_runner else None
        if model is None:
            return

        lossless_shrink_payload = getattr(self, "_lossless_shrink_payload", {})
        preload_module_count = 0
        preload_filter_cpu_payload_ms = 0.0
        preload_stream_import_ms = 0.0
        preload_store_ms = 0.0
        if (len(active_ranks) == 2 and _env_flag(
                "VLLM_ASCEND_MODE1_DIAG_PRELOAD_ENTRY_SYNC", "0")):
            preload_sync_start_t = time.perf_counter()
            torch.npu.synchronize()
            preload_sync_ms = (
                time.perf_counter() - preload_sync_start_t) * 1000.0
            logger.info(
                "Elastic shrink preload entry sync: rank=%s active_ranks=%s "
                "sync_ms=%.2f",
                self.rank, active_ranks, preload_sync_ms)
        for module in model.modules():
            if not _is_ascend_fused_moe_module(module):
                continue
            use_lossless_mode = (
                envs_ascend.VLLM_ASCEND_ELASTIC_MOE_MODE == "lossless"
                and getattr(module, "elastic_moe_mode", "lossy") == "lossless")
            if not use_lossless_mode:
                continue
            preload_module_count += 1
            payload = lossless_shrink_payload.get(module.layer_idx)
            if payload is None:
                raise RuntimeError(
                    f"Missing lossless shrink payload for layer={module.layer_idx}.")
            if int(getattr(module, "elastic_execution_mode", 0)) == 4:
                remote_sources = payload.get("cpu_import_source_rank", {})
                if module.layer_idx == 0:
                    logger.info(
                        "Mode4 remote-NPU cache preload skipped: rank=%s active_ranks=%s remote_sources=%s",
                        self.rank,
                        active_ranks,
                        len(remote_sources),
                    )
                self._lossless_preloaded_cpu_import_weights[module.layer_idx] = {}
                self._lossless_preloaded_direct_import_slots[module.layer_idx] = {}
                continue
            filter_cpu_payload_start_t = time.perf_counter()
            cpu_payload = (
                _mode5_filter_cpu_payload(payload)
                if int(getattr(module, "elastic_execution_mode", 0)) == 5
                else payload)
            preload_filter_cpu_payload_ms += (
                time.perf_counter() - filter_cpu_payload_start_t) * 1000.0
            if (int(getattr(module, "elastic_execution_mode", 0)) == 5
                    and module.layer_idx == 0):
                logger.info(
                    "Mode5 shrink preload CPU-shadow plan: rank=%s active_ranks=%s total_missing=%s remote_npu=%s cpu_shadow_import=%s",
                    self.rank,
                    active_ranks,
                    len(payload.get("cpu_import_source_rank", {})),
                    len(payload.get("mode5_remote_experts", [])),
                    len(cpu_payload.get("cpu_import_source_rank", {})),
                )
            stream_import_trace = _env_flag(
                "VLLM_ASCEND_MODE1_DIAG_PRELOAD_LAYER_TIMING", "0")
            if stream_import_trace and len(active_ranks) == 2:
                logger.info(
                    "Elastic shrink stream import layer enter: rank=%s active_ranks=%s layer=%s",
                    self.rank, active_ranks, module.layer_idx)
            stream_import_start_t = time.perf_counter()
            cpu_imports, direct_import_slots, stream_import_stats = (
                self._stream_lossless_layer_cpu_import_weights(
                    module, cpu_payload, active_ranks, world_group))
            stream_import_ms = (
                time.perf_counter() - stream_import_start_t) * 1000.0
            preload_stream_import_ms += stream_import_ms
            slow_layer_threshold_ms = float(os.environ.get(
                "VLLM_ASCEND_MODE1_DIAG_SLOW_PRELOAD_LAYER_LOG_MS",
                "1000"))
            log_first_preload_layer = _env_flag(
                "VLLM_ASCEND_MODE1_LOG_FIRST_PRELOAD_LAYER_TIMING", "0")
            log_stream_import_layer = (
                stream_import_trace
                or (preload_module_count == 1 and log_first_preload_layer)
                or (len(active_ranks) == 2
                    and stream_import_ms >= slow_layer_threshold_ms))
            if log_stream_import_layer:
                logger.info(
                    "Elastic shrink stream import breakdown: rank=%s active_ranks=%s layer=%s mode=%s transfer_pairs=%s remote_experts=%s local_only_experts=%s chunks=%s local_copy_export_ms=%.2f slot_cache_refresh_ms=%.2f dry_run_export_ms=%.2f send_export_ms=%.2f send_export_source_select_ms=%.2f send_export_runtime_slot_map_ms=%.2f send_export_runtime_slot_cpu_hits=%s send_export_runtime_slot_npu_items=%s send_export_slot_cpu_hits=%s send_export_slot_npu_items=%s send_export_contiguous_chunks=%s send_export_index_select_chunks=%s slot_map_expert_cpu_ready=%s slot_map_loaded_cpu_ready=%s slot_map_diag_expert_cpu_ready=%s slot_map_diag_loaded_cpu_ready=%s send_export_map_ms=%.2f send_export_view_ms=%.2f send_export_alias_w13_ms=%.2f send_export_alias_w2_ms=%.2f send_pack_copy_ms=%.2f send_to_device_ms=%.2f send_post_ms=%.2f send_wait_ms=%.2f recv_alias_ms=%.2f recv_post_ms=%.2f recv_wait_ms=%.2f recv_to_cpu_ms=%.2f recv_store_ms=%.2f recv_direct_slot_chunks=%s recv_temp_buffer_chunks=%s total_ms=%.2f wall_ms=%.2f",
                    self.rank,
                    active_ranks,
                    module.layer_idx,
                    stream_import_stats.get("transfer_mode", "unknown"),
                    int(stream_import_stats.get("transfer_pairs", 0.0)),
                    int(stream_import_stats.get("remote_experts", 0.0)),
                    int(stream_import_stats.get("local_only_experts", 0.0)),
                    int(stream_import_stats.get("chunks", 0.0)),
                    float(stream_import_stats.get("local_copy_export_ms", 0.0)),
                    float(
                        stream_import_stats.get("slot_cache_refresh_ms", 0.0)),
                    float(stream_import_stats.get("dry_run_export_ms", 0.0)),
                    float(stream_import_stats.get("send_export_ms", 0.0)),
                    float(
                        stream_import_stats.get(
                            "send_export_source_select_ms", 0.0)),
                    float(
                        stream_import_stats.get(
                            "send_export_runtime_slot_map_ms", 0.0)),
                    int(
                        stream_import_stats.get(
                            "send_export_runtime_slot_cpu_hits", 0.0)),
                    int(
                        stream_import_stats.get(
                            "send_export_runtime_slot_npu_items", 0.0)),
                    int(
                        stream_import_stats.get("send_export_slot_cpu_hits",
                                                0.0)),
                    int(
                        stream_import_stats.get("send_export_slot_npu_items",
                                                0.0)),
                    int(
                        stream_import_stats.get(
                            "send_export_contiguous_chunks", 0.0)),
                    int(
                        stream_import_stats.get(
                            "send_export_index_select_chunks", 0.0)),
                    int(
                        stream_import_stats.get("slot_map_expert_cpu_ready",
                                                0.0)),
                    int(
                        stream_import_stats.get("slot_map_loaded_cpu_ready",
                                                0.0)),
                    int(
                        stream_import_stats.get(
                            "slot_map_diag_expert_cpu_ready", 0.0)),
                    int(
                        stream_import_stats.get(
                            "slot_map_diag_loaded_cpu_ready", 0.0)),
                    float(stream_import_stats.get("send_export_map_ms", 0.0)),
                    float(stream_import_stats.get("send_export_view_ms", 0.0)),
                    float(
                        stream_import_stats.get("send_export_alias_w13_ms",
                                                0.0)),
                    float(
                        stream_import_stats.get("send_export_alias_w2_ms",
                                                0.0)),
                    float(stream_import_stats.get("send_pack_copy_ms", 0.0)),
                    float(stream_import_stats.get("send_to_device_ms", 0.0)),
                    float(stream_import_stats.get("send_post_ms", 0.0)),
                    float(stream_import_stats.get("send_wait_ms", 0.0)),
                    float(stream_import_stats.get("recv_alias_ms", 0.0)),
                    float(stream_import_stats.get("recv_post_ms", 0.0)),
                    float(stream_import_stats.get("recv_wait_ms", 0.0)),
                    float(stream_import_stats.get("recv_to_cpu_ms", 0.0)),
                    float(stream_import_stats.get("recv_store_ms", 0.0)),
                    int(
                        stream_import_stats.get("recv_direct_slot_chunks",
                                                0.0)),
                    int(
                        stream_import_stats.get("recv_temp_buffer_chunks",
                                                0.0)),
                    float(stream_import_stats.get("total_ms", 0.0)),
                    stream_import_ms,
                )
            if (getattr(module, "elastic_execution_mode", 0) == 4
                    and cpu_imports):
                raise RuntimeError(
                    "Mode4 remote-NPU path must not stage expert weights "
                    f"through CPU: layer={module.layer_idx} "
                    f"cpu_imports={len(cpu_imports)} "
                    f"direct_import_slots={len(direct_import_slots)}")
            if (getattr(module, "elastic_execution_mode", 0) == 4
                    and module.layer_idx == 0):
                logger.info(
                    "Mode4 shrink preload summary: rank=%s active_ranks=%s "
                    "direct_remote_slots=%s cpu_imports=%s",
                    self.rank,
                    active_ranks,
                    len(direct_import_slots),
                    len(cpu_imports),
                )
            store_preload_start_t = time.perf_counter()
            self._lossless_preloaded_cpu_import_weights[module.layer_idx] = (
                cpu_imports)
            self._lossless_preloaded_direct_import_slots[module.layer_idx] = (
                direct_import_slots)
            preload_store_ms += (
                time.perf_counter() - store_preload_start_t) * 1000.0

        if preload_module_count > 0:
            logger.info(
                "Elastic shrink preload breakdown: rank=%s active_ranks=%s modules=%s filter_cpu_payload_ms=%.2f stream_import_ms=%.2f store_ms=%.2f total_ms=%.2f",
                self.rank,
                active_ranks,
                preload_module_count,
                preload_filter_cpu_payload_ms,
                preload_stream_import_ms,
                preload_store_ms,
                preload_filter_cpu_payload_ms + preload_stream_import_ms +
                preload_store_ms)

    def _mode1_source_cpu_p2p_barrier(self, source_ranks: list[int],
                                      world_group, tag: int) -> None:
        """Barrier previous active ranks without depending on stale DP groups.

        Mode=1 floor shrink may intentionally destroy the previous floor's
        cached DP/EP/MC2 groups before active ranks refresh per-layer Moe
        dispatchers. A collective barrier on that previous DP CPU group is not
        safe after the drop. Use the stable full-world CPU group for a tiny P2P
        fan-in/fan-out barrier among only the source ranks.
        """
        if not torch.distributed.is_initialized():
            return
        ranks = sorted(set(int(rank) for rank in source_ranks))
        if len(ranks) <= 1:
            return
        current_rank = int(torch.distributed.get_rank())
        if current_rank not in ranks:
            return

        cpu_group = getattr(world_group, "cpu_group", None)
        if cpu_group is None:
            return

        root_rank = ranks[0]
        token = torch.ones(1, dtype=torch.int32, device="cpu")
        ack = torch.empty(1, dtype=torch.int32, device="cpu")
        if current_rank == root_rank:
            for peer_rank in ranks[1:]:
                torch.distributed.recv(token,
                                       src=peer_rank,
                                       group=cpu_group,
                                       tag=tag)
            for peer_rank in ranks[1:]:
                torch.distributed.send(token,
                                       dst=peer_rank,
                                       group=cpu_group,
                                       tag=tag + 1)
        else:
            torch.distributed.send(token,
                                   dst=root_rank,
                                   group=cpu_group,
                                   tag=tag)
            torch.distributed.recv(ack,
                                   src=root_rank,
                                   group=cpu_group,
                                   tag=tag + 1)

    def _mode1_fixed_topology_group_reuse_enabled(self) -> bool:
        if int(envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE) != 1:
            return False
        if not envs_ascend.VLLM_ASCEND_ENABLE_ELASTIC_PARALLEL_SHRINK:
            return False
        target_policy = os.getenv(
            "VLLM_ASCEND_SHRINK_AWARE_TARGET_POLICY",
            "natural").lower().strip()
        if target_policy not in ("planned", "fixed", "plan"):
            return False
        if self._is_mode1_low_floor_elastic_runtime():
            return True
        # Only explicit planned-floor caching should keep floor-8/4 groups
        # resident while the current step runs full-world. Precreate alone is
        # a KV sizing aid, not a cross-step residency request.
        return self._mode1_planned_floor_group_cache_enabled()

    def _mode1_planned_floor_group_cache_enabled(self) -> bool:
        return _env_flag(
            "VLLM_ASCEND_MODE1_PARITY_CACHE_PLANNED_FLOOR_GROUPS", "0")

    def _has_mode4_remote_npu_lightweight_module(
            self,
            exact_floor: Optional[int] = None,
            max_floor: Optional[int] = None) -> bool:
        model_runner = getattr(self, "model_runner", None)
        model = getattr(model_runner, "model", None) if model_runner else None
        if model is None:
            return False
        for module in model.modules():
            if not _module_is_mode4_remote_npu_lightweight(module):
                continue
            configured_floor = _module_configured_elastic_floor(module)
            if configured_floor is None:
                continue
            configured_floor = int(configured_floor)
            if exact_floor is not None and configured_floor != exact_floor:
                continue
            if max_floor is not None and configured_floor > max_floor:
                continue
            return True
        return False

    def _reset_mode4_double_buffer_runtime_slots(self, reason: str) -> None:
        """Drop logical bindings while keeping the persistent NPU slot tensors.

        Mode4 intentionally reuses the large two-slot NPU buffers across rollout
        steps. The contents are only valid for a specific shrink window though:
        active ranks, cache ranks, and remote expert placement can all change
        between steps. Resetting the runtime metadata here forces the next
        forward to repopulate from the current remote placement map instead of
        treating an old slot as a prefetch hit.
        """
        self._drain_mode4_double_buffer_prefetch(
            f"before_runtime_slot_reset:{reason}")
        model_runner = getattr(self, "model_runner", None)
        model = getattr(model_runner, "model", None) if model_runner else None
        if model is None:
            return
        reset_slots = 0
        seen: set[int] = set()
        candidates = [model, getattr(model, "model", None)]
        for candidate in candidates:
            if candidate is None or id(candidate) in seen:
                continue
            seen.add(id(candidate))
            slots = getattr(candidate, "_mode4_remote_npu_double_buffer_slots",
                            None)
            if not slots:
                continue
            for slot in slots:
                reset_fn = getattr(slot, "reset_runtime_state", None)
                if callable(reset_fn):
                    reset_fn()
                    reset_slots += 1
        if reset_slots:
            logger.info(
                "Mode4 double-buffer runtime slots reset: rank=%s reason=%s slots=%s",
                self.rank,
                reason,
                reset_slots,
            )

    def _drain_mode4_double_buffer_prefetch(self, reason: str) -> None:
        """Wait for outstanding mode4/mode5 double-buffer transfers.

        The slot tensors are persistent, while the logical slot bindings are
        rebuilt at every shrink/restore boundary.  If we reset the metadata or
        rebuild HCCL groups while a prefetch stream is still receiving remote
        payloads, a cache rank can keep sending into an old request while the
        active rank has already moved on to the next stage.  Drain only at those
        boundaries; normal layer-to-layer overlap is left untouched.
        """
        if not self._has_mode4_remote_npu_lightweight_module():
            return
        model_runner = getattr(self, "model_runner", None)
        model = getattr(model_runner, "model", None) if model_runner else None
        if model is None:
            return
        seen: set[int] = set()
        slots = []
        for candidate in (model, getattr(model, "model", None)):
            if candidate is None or id(candidate) in seen:
                continue
            seen.add(id(candidate))
            candidate_slots = getattr(
                candidate, "_mode4_remote_npu_double_buffer_slots", None)
            if candidate_slots:
                slots.extend(candidate_slots)
        if not slots:
            return

        start_t = time.perf_counter()
        drained_slots = 0
        errors: list[str] = []
        for slot in slots:
            needs_drain = bool(getattr(slot, "inflight_prefetch", False))
            needs_drain = needs_drain or bool(
                getattr(slot, "has_async_cpu_copy", False))
            needs_drain = needs_drain or bool(
                getattr(slot, "has_async_cpu_pack", False))
            needs_drain = needs_drain or bool(
                getattr(slot, "has_async_cpu_direct", False))
            if not needs_drain:
                continue
            for event_name in ("ready_event", "cpu_ready_event",
                               "cpu_pack_event"):
                event = getattr(slot, event_name, None)
                if event is None:
                    continue
                try:
                    event.synchronize()
                except Exception as exc:
                    errors.append(f"{event_name}:{exc}")
            drained_slots += 1
        if drained_slots:
            try:
                torch.npu.synchronize()
            except Exception as exc:
                errors.append(f"npu_synchronize:{exc}")
            logger.info(
                "Mode4 double-buffer prefetch drain done: rank=%s reason=%s slots=%s total_ms=%.2f errors=%s",
                self.rank,
                reason,
                drained_slots,
                (time.perf_counter() - start_t) * 1000.0,
                errors[:4],
            )

    def _mode1_current_floor_override(self) -> Optional[int]:
        raw_floor = os.getenv("VLLM_ASCEND_MODE1_PARITY_CURRENT_FLOOR")
        if raw_floor is None:
            return None
        try:
            return int(raw_floor)
        except (TypeError, ValueError):
            return None

    def _mode1_current_floor_is_full_world(
            self, world_size: Optional[int] = None) -> bool:
        floor = self._mode1_current_floor_override()
        if floor is None:
            return False
        if world_size is None:
            for env_name in ("WORLD_SIZE", "RAY_LOCAL_WORLD_SIZE"):
                raw_world_size = os.getenv(env_name)
                if raw_world_size is None:
                    continue
                try:
                    world_size = int(raw_world_size)
                    break
                except (TypeError, ValueError):
                    world_size = None
            if world_size is None:
                if not (torch.distributed.is_available()
                        and torch.distributed.is_initialized()):
                    return False
                world_size = int(torch.distributed.get_world_size())
        return int(world_size) > 0 and floor >= int(world_size)

    def _is_mode1_low_floor_elastic_runtime(
            self, max_floor: Optional[int] = 8) -> bool:
        if int(envs_ascend.VLLM_ASCEND_ELASTIC_EXECUTION_MODE) != 1:
            return False
        if not envs_ascend.VLLM_ASCEND_ENABLE_ELASTIC_PARALLEL_SHRINK:
            return False
        floor = self._mode1_current_floor_override()
        if floor is None:
            floor = envs_ascend.VLLM_ASCEND_ELASTIC_MIN_COMPUTE_GROUP_SIZE
            if floor is None:
                return False
            try:
                floor = int(floor)
            except (TypeError, ValueError):
                return False
        if self._mode1_current_floor_is_full_world():
            return False
        if floor <= 0:
            return False
        if max_floor is not None and floor > int(max_floor):
            return False
        return True
