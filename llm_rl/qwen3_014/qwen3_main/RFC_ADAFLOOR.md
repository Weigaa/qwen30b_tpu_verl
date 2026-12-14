# [RFC] AdaFloor：面向 MoE 强化学习 Rollout 的资源高效调度与弹性专家并行

## 1. 背景与动机

本 RFC 拟在 [cann-recipes-train 的 llm_rl/qwen3/verl-mindspeed 样例](https://gitcode.com/cann/cann-recipes-train/tree/master/llm_rl/qwen3/verl-mindspeed)中增加可选的 AdaFloor 能力，支持 MoE 强化学习后训练中的历史长度规划、动态 EP 缩容、图兼容执行和空闲设备复用。

此前的 [RFC #47：基于历史生成长度的 Epoch 级重分组 Resampler](https://gitcode.com/cann/cann-recipes-train/issues/47) 提出了利用历史 response 长度重排下一轮训练样本的方法。目标目录目前已经提供 Length-Aware Resampler，本次工作是在这一方向上的进一步扩展，而不是重新提交已有的重排功能。

在 GRPO + vLLM 的同步 rollout 中，长短响应混排会拉长 batch 的生成时间。对于使用专家并行的 MoE 模型，还存在一个仅靠长度排序无法消除的问题：

**某个 rank 完成本地响应后，仍需为其他 rank 的未完成响应提供专家计算，因此不能立即退出 EP 通信组，也不能直接释放设备。**

例如，16 个 ranks 共同承载完整专家集合，其中 8 个 ranks 已完成本地生成。如果专家仍按原来的 EP16 分布，这 8 个 ranks 仍必须参与专家分发、计算和合并。这里的 dummy run 指本地生成结束后仍被主任务占用的阶段，并不表示所有算子都是空操作。

因此，本次优化不仅关注 rollout 耗时，也关注完成相同生成工作所消耗的累积 rank-time。AdaFloor 的目标是：

- 利用历史信息改善 batch 构成和 prompt 到 rank 的分配。
- 在实际请求完成后，逐级缩小活跃 EP 组，同时保留全部逻辑专家的可用性。
- 支持缩容、恢复和 native sleep 下的 FULL decode graph 执行。
- 将安全释放的设备借给独立推理任务，并在训练恢复前完成资源归还。

本 RFC 以 Qwen3-30B-A3B、vLLM 0.14.1 和 Ascend 后端上的已完成实验为依据。首批合入范围建议限定为已验证的单机同步 rollout 路径，不直接承诺其他模型、跨节点弹性或异步 rollout 的兼容性。

## 2. 核心设计

### 2.1 历史长度驱动的 Epoch 与 Step 规划

AdaFloor 使用已经完成的 rollout 历史估计下一轮 response 长度，不读取当前 step 尚未生成的答案或真实长度。

规划分为两层：

1. Epoch 层将预测长度接近的 prompts 分配到相邻 batches，并通过 TailGuard 为每个 step 设置受全局输出上限约束的动态长度保护。
2. Step 层联合选择 prompt 配对、物理 rank 放置和可行的缩容 floor，优先形成能够触发合法缩容的完成 quorum。

这里的 quorum 是触发某级缩容所需的已完成 ranks 数量。例如，从 16 缩到 8，需要至少 8 个 ranks 完成本地请求。只让第一个 rank 尽早完成，并不一定能让这个 quorum 更早出现。

当前实验中的配对求解器针对每步 32 个 prompts、16 个 ranks、每个 prompt 采样 16 个 responses 的配置。每个 rank 接收两个 prompts，即初始 32 个 responses。任意 batch/rank 比例需要扩展分组求解器，不能直接认为当前配对实现已经覆盖。

历史预测只参与规划。运行时必须以实际未完成请求和通信组状态为依据决定是否缩容。计划允许到 floor2，不代表每一步都必须实际到达 floor2。

### 2.2 按 Floor 标定 KV 容量

缩容后，每个存活 rank 需要承载更多专家，权重驻留、通信缓冲、图资源与 KV cache 的空间竞争也会变化。因此，不能将 Full16 的 KV 容量直接复用于所有 floor。

AdaFloor 为不同 residency 策略和 floor 使用分别标定的容量，并在规划时检查候选 prompt 组合的活跃 token 峰值。当前论文实验的每 rank KV token 预算如下：

| 配置族 | Floor2 | Floor4 | Floor8 | Full16 |
|---|---:|---:|---:|---:|
| Natural-F2 | 131,072 | 280,576 | 349,952 | 380,800 |
| Natural-F4 | 不启用 | 280,576 | 349,952 | 380,800 |
| Planned-F4 | 不启用 | 133,120 | 235,264 | 380,800 |

这些数值是当前模型和软硬件环境的实验配置，不是其他设备或模型上的通用默认值。上游交付应同时包含容量标定方法和配置校验，不依赖个人机器的绝对路径。

### 2.3 两种专家驻留策略

- **Natural**：按实际缩容需要准备 survivor 资源，主要面向资源回收。
- **Planned**：预先准备缩容所需的驻留资源，以额外显存预留换取更低的转换成本。

两种策略都必须保证 survivor 组能够提供完整的逻辑专家集合。这里的“无损”指不通过删除专家或改变专家选择来实现缩容，不等于不同调度和后端下的浮点输出必然逐 token 相同。

Planned 的预留策略也不意味着运行时必须使用预测的固定 survivor 身份。当前主实验仍根据实际未完成请求选择存活成员。

### 2.4 渐进缩容与完整恢复

Natural 的实验候选 ladder 为 `16 → 8 → 4 → 2`，Planned 为 `16 → 8 → 4`，具体 step 可以停留在更大的 floor。

每次转换需要共同满足：

1. 退出 ranks 已完成其本地请求。
2. 存活 ranks 的专家分布和 KV 容量满足继续执行的要求。
3. 所有相关 ranks 对通信组创建、切换和退出顺序达成一致。
4. 需要借出显存时，等待实际释放完成，而不是仅记录逻辑退出。

退出的 worker 进程保持存活并等待恢复。生成完成后，系统恢复 Full16，再进入需要完整拓扑的后续训练流程。下一轮 rollout 使用更新后的策略权重及同步后的专家副本。

### 2.5 FULL Decode Graph 与 Native Sleep 生命周期

AdaFloor 支持两条已验证配置路径：`eager + TQ2` 和 `FULL_DECODE_ONLY + TQ1`。正式 RL 实验采用 native sleep level2，不以手动卸载替代 v0.14 的 sleep 能力。

FULL graph 捕获 decode 中的 Attention 和 MoE。Prefill、重计算、floor 决策、通信组创建和动态分配保留在图外。

关键约束包括：

- 图的有效性不仅取决于 batch size，还取决于 survivor 身份、通信组、专家映射、权重和 KV 地址。
- 在需要捕获时，先安装当前角色计划和语义状态，完成 KV-first wake 与当前权重恢复，再捕获对应拓扑的图。
- 发生拓扑或相关分配变化后，旧图失效，需要按新的执行状态准备和捕获。稳定拓扑内才重放已有图。
- 清理必须处理 graph 对象、task handles 和物理 pool 引用，不能只清空 Python entry。
- graph 清理不能误删下一轮仍需保留的专家映射、活跃专家 mask 等模型语义状态。
- 捕获成功后才确认 recapture 完成，运行审计不允许静默退回 eager 冒充 FULL graph。

图 bucket 由历史活跃 batch 轨迹选择，主实验每步最多使用 8 个 bucket。这里的 FULL 不代表整个 RL step 只使用一张图，不同拓扑和 batch bucket 仍需各 rank 的本地图。

这套原生 FULL decode 正确性路径不以 GraphEX 为前置依赖。目标目录现有的 `npugraph_ex`、投机推理等路径需要单独进行组合兼容性验证，本 RFC 不将其视为已经验证的默认组合。

### 2.6 可选 Sidecar 资源租约

在满足释放条件后，AdaFloor 可以将 8 个非活跃设备借给辅助推理任务，不增加 NPU 总量。

当前实验采用仅依赖历史信息的窗口预测，预测可用时间严格大于 60 秒时才允许尝试启动。这个预测不是实际窗口长度的保证。短窗口可能在模型全部就绪前结束。

资源归还遵循以下顺序：

1. 主任务发出结束租约请求。
2. sidecar 停止接收新工作，并完成必要的收尾或终止。
3. 确认辅助进程组物理退出，收到匹配的资源归还 ACK。
4. 主任务才可恢复相关设备和完整 EP world。

缺少 ACK 时不能提前 restore。多模型 sidecar 作为可选扩展交付，不应成为使用核心 AdaFloor 的必要依赖。

## 3. 实现效果

以下结果均来自当前 MLSys 稿的 v0.14 实验，不沿用旧 v0.11 数值，也不混入后续代码整理回归测试的单轮结果。

### 3.1 指标定义

设 `W` 为实际保留的 response tokens，不含 prompt tokens、padding 和重复计算的工作。`T` 为测得的 rollout 阶段总时间。`H` 为逐 rank 累积的主任务实际占用时间。

```text
Rollout 吞吐 Q = W / T                       单位：response tokens/s
Rank-time 资源效率 E = W / H                 单位：response tokens/rank-s
相对提升 = AdaFloor 指标 / verl baseline 指标 - 1
```

`H` 包含本地生成完成后等待 quorum 的 dummy 阶段，也包含准备、转换、释放前清理，以及 restore 后重新占用的时间。只有确认释放到开始重新获取之间的区间才从主任务占用中扣除。

资源效率不是 AICore 忙碌率，也不是将不同模型的 tokens 直接相加后的系统吞吐。sidecar 的额外服务单独报告，不混入主任务 `W`。

`T` 包含 rollout 准备和清理，但不包含 actor 更新、检查点序列化及离线规划。因此，下面的吞吐收益不应写成完整 RL 训练作业的加速比例。

### 3.2 实验配置与统计方式

| 项目 | 配置 |
|---|---|
| 硬件 | 16 个软件可见 Ascend 设备，每设备 64 GiB HBM |
| 主模型 | Qwen3-30B-A3B，BF16，每 MoE 层 128 个专家 |
| Rollout 并行 | TP1、PP1、DP16、EP16 |
| 推理引擎 | vLLM 0.14.1，加本地 Ascend/VERL 适配 |
| 主实验执行路径 | FULL_DECODE_ONLY、TQ1、native sleep2、lifecycle 管理、KV-first |
| 数据集 | DeepScaleR 数学任务，每 epoch 160 个 prompts |
| Batch / 采样数 | 32 prompts/step，16 responses/prompt，每 epoch 5 steps |
| 最大输入 / 输出 | 1,024 / 16,384 tokens |
| 采样 | temperature=0.9、top-p=0.9、top-k=50，正常 EOS 停止 |
| Rollout seeds | 0、2、3，actor/reference/data seed 均为 42 |
| 训练 | 从公共 epoch0 检查点和历史出发，各方法继续 epoch1、epoch2，学习率 1e-6 |

主实验关闭 sidecar 和 async scheduling，开启 chunked prefill 与 prefix caching。所有方法共享图后端、算子及 allocator 设置，各 floor 使用对应容量。

每个种子先合并两个 epochs 的工作量与时间计算 `Q`、`E`，再报告三个种子指标的均值。吞吐、耗时和 reward 后的 `±` 为种子间样本标准差。效率区间来自日志时间分辨率，不是置信区间。

### 3.3 主任务吞吐与资源效率

| 方法 | Q：response tokens/s | E：response tokens/rank-s | Rollout 时间：s/epoch | Reward |
|---|---:|---:|---:|---:|
| verl baseline | 3711.3 ± 33.0 | [231.9, 232.0] | 4152.2 ± 25.7 | 0.8333 ± 0.0026 |
| LengthSort | 4952.2 ± 246.4 | [309.5, 309.6] | 3112.0 ± 165.2 | 0.8366 ± 0.0030 |
| LengthSort + TailGuard | 5221.3 ± 43.2 | [326.3, 326.4] | 2942.3 ± 26.5 | 0.8332 ± 0.0014 |
| Fixed-F4 | 5372.9 ± 29.5 | [371.2, 372.2] | 2860.7 ± 11.2 | 0.8342 ± 0.0017 |
| MinSkew | 5393.7 ± 35.2 | [374.1, 375.2] | 2849.1 ± 17.6 | 0.8336 ± 0.0024 |
| Ada-N4 | 5575.1 ± 44.2 | [384.8, 385.9] | 2762.5 ± 25.6 | 0.8343 ± 0.0007 |
| Ada-N2 | 5471.2 ± 52.2 | [380.6, 381.6] | 2807.1 ± 27.5 | 0.8345 ± 0.0007 |
| Ada-P4 | 5668.7 ± 42.8 | [383.2, 384.1] | 2710.1 ± 20.4 | 0.8346 ± 0.0028 |

其中 N 表示 Natural，P 表示 Planned，数字表示允许的最低 floor。

主要观察如下：

- 相对同样使用 FULL graph 的 verl baseline，Ada-P4 吞吐提升 **52.74%**，rank-time 资源效率约提升 **65.40%**。
- 相对 LengthSort + TailGuard，Ada-P4 吞吐再提升 **8.57%**，rank-time 资源效率约提升 **17.56%**。这说明收益不只是已有的长度重排。
- Ada-N2 吞吐相对 baseline 提升 **47.42%**，资源效率提升范围为 **64.08% 至 64.51%**。
- Ada-N4 的平均资源效率略高，Ada-P4 的平均吞吐最高。不同模式适用于不同资源与时延偏好，不能将两种模式各自的最大收益组合成一个配置的结果。
- 训练 rollout reward 的观察差异较小。这些短训练结果不构成长期收敛等价或统计非劣性证明。

主比较共 8 个计时方法、3 个种子、每组 2 个 epochs，即 48 个 epochs、240 个 steps。Planned-F2 被当前驻留预算排除，不是第 9 个计时方法，也不是一次计时 OOM 结果。

### 3.4 图路径与机制对照

在 seed0、epoch1、相同公共起点与有序输入下，各执行 5 次真实 actor 更新：

| 方法 | Eager / TQ2：tokens/s | FULL / TQ1：tokens/s | 配置路径吞吐提升 |
|---|---:|---:|---:|
| verl baseline | 1964.13 | 3746.71 | 90.76% |
| Ada-P4 | 2515.24 | 5656.35 | 124.88% |

这里比较的是两条配置路径，不是固定其他条件后单独开关 graph 的因果收益。主结果的 52.74% 则是在共同 graph 后端下比较 AdaFloor 和 baseline，不能与本表重复叠加。

补充机制实验中，保持相同 frozen actor、KV 可行图和生成工作量，仅改变配对与放置，Quota 相对 MinSkew 的吞吐提升 1.71%，资源效率提升 7.47%，完成到退出的累计等待减少 61.26%。这是单组受控机制验证，不是新的主实验均值。

### 3.5 额外推理服务

在相同 seed0 Ada-N4 后训练协议下，分别运行以下辅助模型。每组为两个更新 epochs、共 10 steps，主任务和 sidecar 均使用 FULL decode/TQ1，使用相同的严格 `>60s` 启动门控。

辅助任务为 GSM8K，greedy、n=1、最大输出 4,096 tokens。

| Sidecar 模型 | 已验证布局 | 完成请求数 | 答案准确率 |
|---|---|---:|---:|
| Qwen2.5-1.5B | 8 个独立 TP1 副本 | 28,730 | 75.30% |
| Qwen3-8B | 单引擎内部 DP2 × TP4 | 218 | 96.79% |
| PanGu-MoE | DP8 × TP1，EP8 | 168 | 90.48% |

完成数包含停止指令后的 drain 完成，不计未完成请求。答案准确率统一按最终输出的 GSM8K 数值答案提取规则计算。

三次运行的实际空闲窗口和已完成题目集合不同，因此本表用于说明同一后训练场景可以承载不同规模的额外推理服务，不用于比较模型吞吐或排名模型能力。

各主任务均完成 5,120 条非空 responses，通过 160 个 rank-step FULL 检查，KV 抢占为零。已计入的辅助输出具有完成记录和真实 FULL replay 证据，物理退出及资源归还 ACK 先于主任务恢复。

Qwen3-8B 的聚合文件收集曾失败，论文结果通过两个 DP leader 输出分片与持久化完成记录逐项核验后恢复。该结果验证已完成服务，不将原始 collector 状态改写为全流程通过。上游交付仍需完善相应聚合与退出路径。

### 3.6 代码生成与短训练质量观察

在 Eurus-2-RL 的 160 个代码问题上，使用同一 frozen policy、seed401 和 FULL/TQ1/native sleep2 后端，Ada-N2 的吞吐从 4389.08 提升至 5355.59 response tokens/s，提升 **22.02%**，rank-time 资源效率约提升 **30.35%**。

每题预先指定 sample0 的完整测试集通过数为 baseline 71/160、Ada-N2 70/160。该实验是采样 pass@1，不是 best-of-16，也不用于证明 RL 收敛。

另外，同一组 256 道 held-out 数学题上的短训练终点观察为 baseline eager 211 题、Ada-P4 eager 208 题、Ada-N2 graph + sidecar 212 题正确。统一评测服务配置下无空输出，但仍不能据此声称长期质量等价。

## 4. 代码说明与建议交付形式

当前参考实现位于 [014_MLSYS_adafloor 分支](https://github.com/Weigaa/qwen30b_tpu_verl/tree/014_MLSYS_adafloor)，对应提交 `6749701c1813846004d6aead2e47577e4735acb2`。

其中 `llm_rl/qwen3_014/qwen3_main` 为图、eager 和基础 sidecar 主实现，`qwen3_sidecar` 保留额外的多模型 sidecar 适配。历史 v0.11 目录不在本次建议合入范围。

参考实现的主要入口如下。它们用于说明现有职责划分，不代表上游已包含相应文件：

| 模块 | 当前参考实现中的位置，相对 qwen3_main |
|---|---|
| 历史规划与 rank 配对 | `tools/build_mode1_length_sorted_e2e_plan.py`、`tools/build_mode1_optimized_rank_plan.py` |
| 逐 floor KV 标定 | `tools/kv_peak_calibration.py`、`tools/promote_kv_admission_caps.py` |
| 调度配置 | `verl/workers/config/rollout.py`、`verl/trainer/config/rollout/rollout.yaml` |
| Rollout 准备、sleep 与 recapture | `verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py` |
| 角色、放置与缩容判定 | `vllm_ascend/shrink_aware/` |
| Graph 与存储生命周期 | `vllm_ascend/worker/model_runner_v1.py`、`vllm_ascend/worker/mode1_step_storage.py`、`vllm_ascend/worker/worker.py` |
| 基础 sidecar 租约 | `tools/sidecar_window_gate.py`、`internal/watch_elastic_shrink_and_run_sidecar.sh` |
| 完整主实验编排 | `tools/run_mlsys_fig6.py` |

建议沿用目标目录现有的 `patches/verl`、`patches/vllm`、`patches/vllm_ascend` 与独立运行脚本方式交付，不将开发分支中的完整第三方源码副本、旧版本目录、私人路径和实验日志直接复制到上游。

可以分为以下增量 PR，实际补丁名与拆分方式由维护者确认：

1. **规划与配置**：历史数据接口、KV-aware 配对、floor 计划、可选 TailGuard，以及与现有 Resampler 的边界。
2. **弹性 EP 与 native sleep**：专家驻留、通信组切换、逐步恢复和物理资源生命周期。
3. **FULL decode graph**：拓扑有效性、动态 Attention/MoE 状态、recapture 和图资源回收。
4. **可选 sidecar**：基础租约、退出 ACK、演示脚本，再补充多模型布局及可靠聚合。

各 PR 应配套中英文说明、最小启动示例和对应验证。第一版可复现样例建议优先覆盖 Qwen3-30B-A3B 的 baseline、Natural-F2 和 Planned-F4。

## 5. 兼容性与默认行为

截至 2026 年 11 月 2 日，目标 master 提交为 `f5e4c0ffd1e567ab0c8c5f36507a292ca0a2f39c`。[目标目录的源码准备脚本](https://gitcode.com/cann/cann-recipes-train/blob/master/llm_rl/qwen3/verl-mindspeed/download_frameworks_source_code.sh)使用 vLLM v0.14.1、vLLM-Ascend v0.14.0rc1 和 VERL v0.6.0，并叠加项目补丁。版本号接近不代表能直接应用整个开发分支，后续仍需基于目标提交逐模块移植和验证。

建议约定如下：

- AdaFloor、TailGuard 和 sidecar 分别提供显式开关，新增功能默认关闭，不改变现有样例的默认行为。
- 与已有 Length-Aware Resampler 复用长度统计和稳定样本标识，不同时执行两套不一致的排序或 rank 放置。
- 初始支持范围为同步 MoE rollout。Dense 模型和未适配的并行组合保持原有路径。
- 不擅自改变现有 Qwen3-32B、235B、DAPO、投机推理或 GraphEX 样例的配置。
- 对不支持的拓扑或预算给出明确校验信息。执行期缩容不足时保留更大 world，不丢弃未完成请求。
- TailGuard 会改变部分响应的输出上限，必须作为独立可配置功能说明，不能声称开启后采样分布完全不变。
- 记录完整依赖版本、容量 profile、随机种子、checkpoint 和数据选择，避免只有吞吐数字而无法复现。

## 6. 验证计划

开发分支已有连续多步、正常 actor 更新、eager、FULL decode 与 sidecar 的实机验证。合入目标目录后仍应重新执行以下验收，不能以开发分支通过代替上游组合验证：

1. 关闭 AdaFloor，确认 baseline 行为不变。
2. 使用同一公共 checkpoint、数据、seed 和每 rank 放置，验证 Natural-F2、Planned-F4 的 eager/TQ2 路径。
3. 验证 FULL/TQ1 下 prefill、decode、shrink、sleep/wake 和 restore 的状态边界。
4. 对相同输入、权重和明确的数值容差，在关键边界进行 token/logit 比较。对自由运行结果单独报告差异，不用 reward 接近代替内部状态校验。
5. 检查逐 rank 峰值显存和物理 graph pool 生命周期，连续执行至少一个完整 epoch，无 OOM，不残留旧权重或失效地址。
6. 分别统计计划 floor、实际 floor、KV 抢占和真实 FULL dispatch。未到最小 floor 本身不作为失败条件，原生抢占也应如实记录并确认恢复正确。
7. sidecar 场景核验完成记录、真实 replay、进程物理退出与 ACK/restore 顺序，并覆盖短窗口和收集失败的清理路径。
8. 同时报告 `Q`、`E`、response 长度与 reward。复现主结果时沿用 seeds 0/2/3 和两 epochs 协议，不以单步最佳值替代。

## 7. 希望与维护者讨论的问题

- 是否认可将 AdaFloor 作为现有 MoE RL 样例的可选资源效率特性。
- 规划器与现有 Length-Aware Resampler 应如何复用接口，避免重复配置。
- 动态 EP、sleep 和 graph 生命周期相关变更，哪些适合留在 recipes patch，哪些应另向 vLLM-Ascend/VERL 提交。
- 是否按“规划、弹性执行、图兼容、sidecar”分批评审和合入。
- 首版是否将多模型 sidecar 作为独立扩展，以保持核心示例和依赖最小化。

本 RFC 是设计与交付提议。参考分支提供已验证实现，但尚不表示已经生成可直接应用于当前 master 的最小补丁，也不表示已经向上游提交 PR。

项目算力支持鸣谢：基于华为 AI 百校计划昇腾算力支持。

This research was supported by HUAWEI’s AI Hundred Schools Program and was carried out using the Ascend AI technology stack.
