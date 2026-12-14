"""Opt-in source-to-execution audit for unquantized Qwen MoE reloads."""
import re
import hashlib
import os

import torch


class MoEWeightValueAudit:
    def __init__(self, model):
        self.experts = model.model.layers[0].mlp.experts
        self.expected = {}
        self._availability_layers=model.model.layers
        self._availability_layer_samples={}

    def capture(self, weights):
        for name, value in weights:
            if os.getenv("ADAFLOOR_EXPERT_AVAILABILITY_STUDY") == "1":
                all_match=re.fullmatch(
                    r"model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight",name)
                if all_match:
                    layer_id,expert=int(all_match[1]),int(all_match[2])
                    owner=self._availability_layers[layer_id].mlp.experts
                    if owner._map_global_expert_id_to_local_expert_id(expert)>=0:
                        flat=value.detach().reshape(-1)
                        indices=torch.tensor([i*(flat.numel()-1)//31 for i in range(32)],
                                             device=flat.device,dtype=torch.long)
                        sample=flat.index_select(0,indices).cpu().contiguous()
                        digest=hashlib.sha256(sample.view(torch.uint8).numpy().tobytes()).hexdigest()
                        self._availability_layer_samples.setdefault(layer_id,{})[(expert,all_match[3])]=(digest,tuple(value.shape))
            match = re.fullmatch(
                r"model\.layers\.0\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight",
                name)
            if match:
                expert_id = int(match[1])
                if self.experts._map_global_expert_id_to_local_expert_id(expert_id) >= 0:
                    self.expected[(expert_id, match[2])] = value.detach().cpu().clone()
            yield name, value

    def install_loader_probe(self):
        self._loaders = []
        for parameter in (self.experts.w13_weight, self.experts.w2_weight):
            original = parameter.weight_loader
            self._loaders.append((parameter, original))
            def probe(param, loaded_weight, weight_name, *, shard_id,
                      expert_id, return_success=False, _original=original):
                slot = self.experts._map_global_expert_id_to_local_expert_id(expert_id)
                result = _original(param, loaded_weight, weight_name,
                                   shard_id=shard_id, expert_id=expert_id,
                                   return_success=return_success)
                if slot >= 0:
                    data = param[slot]
                    if shard_id != "w2":
                        size = data.shape[0] // 2
                        data = data.narrow(0, size if shard_id == "w3" else 0, size)
                    print("MOE_LOADER_WRITE", {
                        "rank": self.experts.ep_rank, "expert": expert_id,
                        "slot": slot, "shard": shard_id,
                        "loader_owner_is_experts": getattr(_original, "__self__", None) is self.experts,
                        "parameter_ptr": param.data_ptr(), "view_ptr": data.data_ptr(),
                        "source_shape": tuple(loaded_weight.shape), "view_shape": tuple(data.shape),
                        "source_head": loaded_weight.detach().reshape(-1)[:8].cpu().float().tolist(),
                        "target_head": data.detach().reshape(-1)[:8].cpu().float().tolist(),
                    }, flush=True)
                return result
            parameter.weight_loader = probe

    def restore_loader_probe(self):
        for parameter, original in self._loaders:
            parameter.weight_loader = original
        self._loaders = []

    def check(self, stage):
        if not self.expected:
            raise RuntimeError("MoE value audit captured no local layer-0 weights")
        failures = []
        for (expert_id, projection), expected in self.expected.items():
            slot = self.experts._map_global_expert_id_to_local_expert_id(expert_id)
            parameter = (self.experts.w2_weight if projection == "down_proj"
                         else self.experts.w13_weight)
            actual = parameter[slot].detach().cpu()
            if projection == "down_proj":
                if actual.shape != expected.shape:
                    actual = actual.t()
            else:
                width, hidden = expected.shape
                if actual.shape == (hidden, 2 * width):
                    actual = actual.t()
                offset = width if projection == "up_proj" else 0
                actual = actual[offset:offset + width]
            if actual.shape != expected.shape or not torch.equal(actual, expected):
                failures.append({
                    "expert": expert_id, "slot": slot, "projection": projection,
                    "actual_shape": tuple(actual.shape), "expected_shape": tuple(expected.shape),
                    "max_abs": (float((actual.float() - expected.float()).abs().max())
                                if actual.shape == expected.shape else None),
                    "actual_head": actual.reshape(-1)[:8].float().tolist(),
                    "expected_head": expected.reshape(-1)[:8].float().tolist(),
                    "head_matches": [str(key) for key, value in self.expected.items()
                                     if torch.equal(actual.reshape(-1)[:8], value.reshape(-1)[:8])],
                })
        report = {"stage": stage, "ep_rank": self.experts.ep_rank,
                  "checked": len(self.expected), "failed": len(failures),
                  "details": failures[:3]}
        source_digest = hashlib.sha256()
        per_expert_digests = {}
        for key, value in sorted(self.expected.items()):
            source_digest.update(str(key).encode())
            raw = value.contiguous().view(torch.uint8).numpy().tobytes()
            source_digest.update(raw)
            if os.getenv("ADAFLOOR_EXPERT_AVAILABILITY_STUDY") == "1":
                per_expert_digests[key] = (hashlib.sha256(raw).hexdigest(), tuple(value.shape))
        if per_expert_digests:
            # Keep only small current-source descriptors. The rollout loader
            # deletes the audit object/CPU matrices after this check, before
            # a shrink diagnostic can examine the execution layout.
            self.experts._availability_checkpoint_digests = per_expert_digests
            for layer_id,samples in self._availability_layer_samples.items():
                self._availability_layers[layer_id].mlp.experts._availability_checkpoint_samples=samples
        report["source_weight_sha256"] = source_digest.hexdigest()
        print(f"MOE_WEIGHT_VALUE_AUDIT {report}", flush=True)
        if failures:
            raise RuntimeError(f"MoE weight value audit failed: {report}")
        return report
