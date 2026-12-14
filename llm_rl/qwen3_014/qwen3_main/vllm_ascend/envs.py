#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# This file is mainly Adapted from vllm-project/vllm/vllm/envs.py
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
#

import os


def _optional_expert_runtime_floor(name):
    value=os.getenv(name)
    if value is None or not value.strip():
        return None
    floor=int(value)
    if floor<=0 or floor & (floor-1):
        raise ValueError(f"{name} must be a positive power of two")
    return floor
from collections.abc import Callable
from typing import Any

# The begin-* and end* here are used by the documentation generator
# to extract the used env vars.

# begin-env-vars-definition

env_variables: dict[str, Callable[[], Any]] = {
    # max compile thread number for package building. Usually, it is set to
    # the number of CPU cores. If not set, the default value is None, which
    # means all number of CPU cores will be used.
    "MAX_JOBS": lambda: os.getenv("MAX_JOBS", None),
    # The build type of the package. It can be one of the following values:
    # Release, Debug, RelWithDebugInfo. If not set, the default value is Release.
    "CMAKE_BUILD_TYPE": lambda: os.getenv("CMAKE_BUILD_TYPE"),
    # The CXX compiler used for compiling the package. If not set, the default
    # value is None, which means the system default CXX compiler will be used.
    "CXX_COMPILER": lambda: os.getenv("CXX_COMPILER", None),
    # The C compiler used for compiling the package. If not set, the default
    # value is None, which means the system default C compiler will be used.
    "C_COMPILER": lambda: os.getenv("C_COMPILER", None),
    # The version of the Ascend chip. It's used for package building.
    # If not set, we will query chip info through `npu-smi`.
    # Please make sure that the version is correct.
    "SOC_VERSION": lambda: os.getenv("SOC_VERSION", None),
    # If set, vllm-ascend will print verbose logs during compilation
    "VERBOSE": lambda: bool(int(os.getenv("VERBOSE", "0"))),
    # The home path for CANN toolkit. If not set, the default value is
    # /usr/local/Ascend/ascend-toolkit/latest
    "ASCEND_HOME_PATH": lambda: os.getenv("ASCEND_HOME_PATH", None),
    # The path for HCCL library, it's used by pyhccl communicator backend. If
    # not set, the default value is libhccl.so.
    "HCCL_SO_PATH": lambda: os.environ.get("HCCL_SO_PATH", None),
    # The version of vllm is installed. This value is used for developers who
    # installed vllm from source locally. In this case, the version of vllm is
    # usually changed. For example, if the version of vllm is "0.9.0", but when
    # it's installed from source, the version of vllm is usually set to "0.9.1".
    # In this case, developers need to set this value to "0.9.0" to make sure
    # that the correct package is installed.
    "VLLM_VERSION": lambda: os.getenv("VLLM_VERSION", None),
    # Whether to enable the model execute time observe profile. Disable it when
    # running vllm ascend in production environment.
    "VLLM_ASCEND_MODEL_EXECUTE_TIME_OBSERVE": lambda: bool(
        int(os.getenv("VLLM_ASCEND_MODEL_EXECUTE_TIME_OBSERVE", "0"))
    ),
    # Some models are optimized by vllm ascend. While in some case, e.g. rlhf
    # training, the optimized model may not be suitable. In this case, set this
    # value to False to disable the optimized model.
    "USE_OPTIMIZED_MODEL": lambda: bool(int(os.getenv("USE_OPTIMIZED_MODEL", "1"))),
    # Whether to enable MatmulAllReduce fusion kernel when tensor parallel is enabled.
    # this feature is supported in A2, and eager mode will get better performance.
    "VLLM_ASCEND_ENABLE_MATMUL_ALLREDUCE": lambda: bool(int(os.getenv("VLLM_ASCEND_ENABLE_MATMUL_ALLREDUCE", "0"))),
    # Whether to enable FlashComm optimization when tensor parallel is enabled.
    # This feature will get better performance when concurrency is large.
    "VLLM_ASCEND_ENABLE_FLASHCOMM1": lambda: bool(int(os.getenv("VLLM_ASCEND_ENABLE_FLASHCOMM1", "0"))),
    # Whether to enable FLASHCOMM2. Setting it to 0 disables the feature, while setting it to 1 or above enables it.
    # The specific value set will be used as the O-matrix TP group size for flashcomm2.
    # For a detailed introduction to the parameters and the differences and applicable scenarios
    # between this feature and FLASHCOMM1, please refer to the feature guide in the documentation.
    "VLLM_ASCEND_FLASHCOMM2_PARALLEL_SIZE": lambda: int(os.getenv("VLLM_ASCEND_FLASHCOMM2_PARALLEL_SIZE", 0)),
    # Whether to enable MLP weight prefetch, only used in small concurrency.
    "VLLM_ASCEND_ENABLE_PREFETCH_MLP": lambda: bool(int(os.getenv("VLLM_ASCEND_ENABLE_PREFETCH_MLP", "0"))),
    # buffer size for gate up prefetch
    "VLLM_ASCEND_MLP_GATE_UP_PREFETCH_SIZE": lambda: int(
        os.getenv("VLLM_ASCEND_MLP_GATE_UP_PREFETCH_SIZE", 18 * 1024 * 1024)
    ),
    # buffer size for down proj prefetch
    "VLLM_ASCEND_MLP_DOWN_PREFETCH_SIZE": lambda: int(
        os.getenv("VLLM_ASCEND_MLP_DOWN_PREFETCH_SIZE", 18 * 1024 * 1024)
    ),
    # Whether to enable msMonitor tool to monitor the performance of vllm-ascend.
    "MSMONITOR_USE_DAEMON": lambda: bool(int(os.getenv("MSMONITOR_USE_DAEMON", "0"))),
    # Whether to enable MLAPO optimization for DeepSeek W8A8 series models.
    # This option is enabled by default. MLAPO can improve performance, but
    # it will consume more NPU memory. If reducing NPU memory usage is a higher priority
    # for your DeepSeek W8A8 scene, then disable it.
    "VLLM_ASCEND_ENABLE_MLAPO": lambda: bool(int(os.getenv("VLLM_ASCEND_ENABLE_MLAPO", "1"))),
    # Whether to enable weight cast format to FRACTAL_NZ.
    # 0: close nz;
    # 1: only quant case enable nz;
    # 2: enable nz as long as possible.
    "VLLM_ASCEND_ENABLE_NZ": lambda: int(os.getenv("VLLM_ASCEND_ENABLE_NZ", 1)),
    # Decide whether we should enable CP parallelism.
    "VLLM_ASCEND_ENABLE_CONTEXT_PARALLEL": lambda: bool(int(os.getenv("VLLM_ASCEND_ENABLE_CONTEXT_PARALLEL", "0"))),
    # Whether to anbale dynamic EPLB
    "DYNAMIC_EPLB": lambda: os.getenv("DYNAMIC_EPLB", "false").lower(),
    # Whether to enable fused mc2(`dispatch_gmm_combine_decode`/`dispatch_ffn_combine` operator)
    # 0, or not set: default ALLTOALL and MC2 will be used.
    # 1: ALLTOALL and MC2 might be replaced by `dispatch_ffn_combine` operator.
    # `dispatch_ffn_combine` can be used only for moe layer with W8A8, EP<=32, non-mtp, non-dynamic-eplb.
    # 2: MC2 might be replaced by `dispatch_gmm_combine_decode` operator.
    # `dispatch_gmm_combine_decode` can be used only for **decode node** moe layer
    # with W8A8. And MTP layer must be W8A8.
    "VLLM_ASCEND_ENABLE_FUSED_MC2": lambda: int(os.getenv("VLLM_ASCEND_ENABLE_FUSED_MC2", "0")),
    # Whether to anbale balance scheduling
    "VLLM_ASCEND_BALANCE_SCHEDULING": lambda: bool(int(os.getenv("VLLM_ASCEND_BALANCE_SCHEDULING", "0"))),
    # Elastic execution controls. Default to disabled mode for non-elastic single-node runs.
    "VLLM_ASCEND_ELASTIC_EXECUTION_MODE": lambda: int(
        os.getenv("VLLM_ASCEND_ELASTIC_EXECUTION_MODE", "0")
    ),
    "VLLM_ASCEND_ELASTIC_MOE_MODE": lambda: os.getenv(
        "VLLM_ASCEND_ELASTIC_MOE_MODE", "lossless"
    ),
    "VLLM_ASCEND_INIT_REDUNDANCY_EXPERT": lambda: int(
        os.getenv("VLLM_ASCEND_INIT_REDUNDANCY_EXPERT", "0")
    ),
    "VLLM_ASCEND_ELASTIC_MIN_COMPUTE_GROUP_SIZE": lambda: int(
        os.getenv("VLLM_ASCEND_ELASTIC_MIN_COMPUTE_GROUP_SIZE", "8")
    ),
    "VLLM_ASCEND_MODE4_RUNTIME_MIN_COMPUTE_GROUP_SIZE": lambda:
        _optional_expert_runtime_floor("VLLM_ASCEND_MODE4_RUNTIME_MIN_COMPUTE_GROUP_SIZE"),
    "VLLM_ASCEND_MODE5_RUNTIME_MIN_COMPUTE_GROUP_SIZE": lambda:
        _optional_expert_runtime_floor("VLLM_ASCEND_MODE5_RUNTIME_MIN_COMPUTE_GROUP_SIZE"),
    "VLLM_ASCEND_ENABLE_DBO": lambda: bool(
        int(os.getenv("VLLM_ASCEND_ENABLE_DBO", "0"))
    ),
    "VLLM_ASCEND_ELASTIC_HYBRID_RESIDENT_EXPERT_SLOTS": lambda: int(
        os.getenv("VLLM_ASCEND_ELASTIC_HYBRID_RESIDENT_EXPERT_SLOTS", "8")
    ),
    "VLLM_ASCEND_ENABLE_ELASTIC_PARALLEL_SHRINK": lambda: bool(
        int(os.getenv("VLLM_ASCEND_ENABLE_ELASTIC_PARALLEL_SHRINK", "0"))
    ),
    # Explicitly opt native ACLGraph rollouts into no-dummy elastic execution.
    # The worker must invalidate graphs before communicator changes and
    # recapture them after the reduced topology is ready.
    "VLLM_ASCEND_ELASTIC_ACLGRAPH": lambda: bool(
        int(os.getenv("VLLM_ASCEND_ELASTIC_ACLGRAPH", "0"))
    ),
    # AdaFloor staged scheduling. These controls are separate from the
    # low-level elastic worker switch so existing elastic experiments retain
    # their natural unfinished-rank behavior unless explicitly opted in.
    "VLLM_ASCEND_SHRINK_AWARE_ENABLE": lambda: bool(
        int(os.getenv("VLLM_ASCEND_SHRINK_AWARE_ENABLE", "0"))
    ),
    "VLLM_ASCEND_SHRINK_AWARE_MODE": lambda: os.getenv(
        "VLLM_ASCEND_SHRINK_AWARE_MODE", "off"
    ).lower().strip(),
    "VLLM_ASCEND_SHRINK_AWARE_STAGES": lambda: os.getenv(
        "VLLM_ASCEND_SHRINK_AWARE_STAGES", "8,4"
    ),
    "VLLM_ASCEND_SHRINK_AWARE_SURVIVOR_POLICY": lambda: os.getenv(
        "VLLM_ASCEND_SHRINK_AWARE_SURVIVOR_POLICY", "topology_aware"
    ).lower().strip(),
    "VLLM_ASCEND_SHRINK_AWARE_TARGET_POLICY": lambda: os.getenv(
        "VLLM_ASCEND_SHRINK_AWARE_TARGET_POLICY", "natural"
    ).lower().strip(),
    "VLLM_ASCEND_SHRINK_AWARE_PACKAGE_TOPOLOGY": lambda: os.getenv(
        "VLLM_ASCEND_SHRINK_AWARE_PACKAGE_TOPOLOGY", ""
    ),
    "VLLM_ASCEND_SHRINK_AWARE_INTERMEDIATE_RANKS": lambda: os.getenv(
        "VLLM_ASCEND_SHRINK_AWARE_INTERMEDIATE_RANKS", ""
    ),
    "VLLM_ASCEND_SHRINK_AWARE_FINAL_RANKS": lambda: os.getenv(
        "VLLM_ASCEND_SHRINK_AWARE_FINAL_RANKS", ""
    ),
    "VLLM_ASCEND_SHRINK_AWARE_STAGE_RANKS": lambda: os.getenv(
        "VLLM_ASCEND_SHRINK_AWARE_STAGE_RANKS", ""
    ),
    "VLLM_ASCEND_SHRINK_AWARE_MIN_WINDOW_SECONDS": lambda: float(
        os.getenv("VLLM_ASCEND_SHRINK_AWARE_MIN_WINDOW_SECONDS", "1.0")
    ),
    "VLLM_ASCEND_SHRINK_AWARE_LOGGING": lambda: bool(
        int(os.getenv("VLLM_ASCEND_SHRINK_AWARE_LOGGING", "0"))
    ),
    "VLLM_ASCEND_SHRINK_AWARE_DRY_RUN": lambda: bool(
        int(os.getenv("VLLM_ASCEND_SHRINK_AWARE_DRY_RUN", "0"))
    ),
    # Force the legacy eager MoE runtime without enabling elastic shrink.
    # This is used by RL rollout comparison runs that need the old vLLM-Ascend
    # execution stack while keeping shrink disabled.
    "VLLM_ASCEND_USE_LEGACY_FUSED_MOE": lambda: bool(
        int(os.getenv("VLLM_ASCEND_USE_LEGACY_FUSED_MOE", "0"))
    ),
    # Explicit data-plane selection for reproducible modern-vs-elastic
    # comparisons. ``auto`` preserves upstream behavior, while ``legacy`` can
    # be selected for a no-shrink control that uses the exact AdaFloor MoE
    # implementation.
    "VLLM_ASCEND_FUSED_MOE_BACKEND": lambda: os.getenv(
        "VLLM_ASCEND_FUSED_MOE_BACKEND", "auto"
    ).strip().lower(),
    # Use the old common_fused_moe wrapper while keeping elastic shrink
    # disabled.  This is a narrow rollout perf probe for comparing the
    # v0.11-style eager MoE wrapper against the newer split-MoE wrapper.
    "VLLM_ASCEND_USE_COMMON_FUSED_MOE": lambda: bool(
        int(os.getenv("VLLM_ASCEND_USE_COMMON_FUSED_MOE", "0"))
    ),
    # Use the old eager Ascend attention operator mix:
    # - KV block size 64
    # - DecodeOnly -> _npu_paged_attention
    # - ChunkedPrefill -> _npu_paged_attention_splitfuse
    # This is useful for RL rollout comparisons where the legacy stack was
    # faster than the newer FIA-first eager path.
    "VLLM_ASCEND_USE_LEGACY_ATTENTION": lambda: bool(
        int(os.getenv("VLLM_ASCEND_USE_LEGACY_ATTENTION", "0"))
    ),
    # Splitfuse is the old chunked-prefill op, but it is more sensitive to
    # metadata/mask layout than the decode paged-attention path. Keep it
    # separately gated so legacy decode can be tested without destabilizing
    # the first prefill batch on newer vLLM V1 metadata.
    "VLLM_ASCEND_LEGACY_ATTENTION_SPLITFUSE": lambda: bool(
        int(os.getenv("VLLM_ASCEND_LEGACY_ATTENTION_SPLITFUSE", "0"))
    ),
    "VLLM_ASCEND_FORCE_ALLTOALL_MOE": lambda: bool(
        int(os.getenv("VLLM_ASCEND_FORCE_ALLTOALL_MOE", "0"))
    ),
    "VLLM_ASCEND_LOSSLESS_HYBRID_IMPORT_MODE": lambda: os.getenv(
        "VLLM_ASCEND_LOSSLESS_HYBRID_IMPORT_MODE", "cpu_p2p"
    ),
    "VLLM_ASCEND_LOSSLESS_HYBRID_IMPORT_CHUNK_EXPERTS": lambda: int(
        os.getenv("VLLM_ASCEND_LOSSLESS_HYBRID_IMPORT_CHUNK_EXPERTS", "8")
    ),
    "VLLM_ASCEND_MC2_MIN_EP_SIZE": lambda: int(
        os.getenv("VLLM_ASCEND_MC2_MIN_EP_SIZE", "8")
    ),
    # 0 means let vllm-ascend choose. The old eager rollout reserved 512
    # tokens for MC2; keeping this configurable lets us match that behavior
    # without changing the new default globally.
    "VLLM_ASCEND_MC2_TOKENS_CAPACITY": lambda: int(
        os.getenv("VLLM_ASCEND_MC2_TOKENS_CAPACITY", "0")
    ),
}

# end-env-vars-definition


def __getattr__(name: str):
    # lazy evaluation of environment variables
    if name in env_variables:
        return env_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(env_variables.keys())


def compute_elastic_init_redundancy_expert(
    num_experts: int,
    ep_size: int,
    configured_redundancy: int,
) -> int:
    """Resolve mode-1 expert residency from the requested minimum floor.

    Mode 1 must have enough physical slots on every initial EP rank to hold
    the logical experts owned after shrinking.  Older launchers computed this
    in the rollout wrapper, while the v0.14 port silently forwarded zero.  Keep
    explicit positive values as an override, but derive the lossless default so
    callers cannot accidentally select a low floor without provisioning it.
    """
    if not env_variables["VLLM_ASCEND_ENABLE_ELASTIC_PARALLEL_SHRINK"]():
        return 0
    execution_mode = env_variables["VLLM_ASCEND_ELASTIC_EXECUTION_MODE"]()
    if execution_mode == 0:
        return 0
    if configured_redundancy > 0:
        return int(configured_redundancy)
    if execution_mode != 1:
        return 0
    if num_experts <= 0 or ep_size <= 0 or num_experts % ep_size != 0:
        raise ValueError(
            "mode-1 redundancy requires num_experts to be divisible by the "
            f"initial EP size, got num_experts={num_experts} ep_size={ep_size}"
        )
    floor = env_variables[
        "VLLM_ASCEND_ELASTIC_MIN_COMPUTE_GROUP_SIZE"
    ]()
    if floor <= 0 or ep_size % floor != 0 or num_experts % floor != 0:
        raise ValueError(
            "VLLM_ASCEND_ELASTIC_MIN_COMPUTE_GROUP_SIZE must divide both the "
            f"initial EP size and logical expert count, got floor={floor} "
            f"ep_size={ep_size} num_experts={num_experts}"
        )
    current_local_experts = num_experts // ep_size
    target_local_experts = num_experts // floor
    return ep_size * (target_local_experts - current_local_experts)


def resolve_fused_moe_backend() -> str:
    """Return the selected fused-MoE implementation, failing on unsafe mixes."""
    requested = env_variables["VLLM_ASCEND_FUSED_MOE_BACKEND"]()
    if requested not in {"auto", "modern", "legacy"}:
        raise ValueError(
            "VLLM_ASCEND_FUSED_MOE_BACKEND must be auto, modern, or legacy; "
            f"got {requested!r}"
        )
    elastic = env_variables[
        "VLLM_ASCEND_ENABLE_ELASTIC_PARALLEL_SHRINK"
    ]()
    legacy_flag = env_variables["VLLM_ASCEND_USE_LEGACY_FUSED_MOE"]()
    if requested == "auto":
        return "legacy" if elastic or legacy_flag else "modern"
    if requested == "modern" and elastic:
        raise RuntimeError(
            "the v0.14 modern AscendFusedMoE does not expose AdaFloor's "
            "lossless expert-layout transition API; use backend=legacy for "
            "both the no-shrink control and AdaFloor arms"
        )
    if legacy_flag and requested != "legacy":
        raise RuntimeError(
            "VLLM_ASCEND_USE_LEGACY_FUSED_MOE conflicts with explicit "
            f"backend={requested}"
        )
    return requested
