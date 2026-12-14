# Unoptimized verl baseline under two EP8 workers

This five-step diagnostic measures the long tail before AdaFloor scheduling or
elastic execution. It is not another measurement of the already optimized
composition experiment. No manuscript result is replaced until the output audit
passes.

## Configuration

- Repository `qwen3_014/qwen3_main`, vLLM 0.14.1, 16 NPUs in two independent
  eight-rank EP workers. Actual runtime DP and EP membership is audited.
- FULL_DECODE_ONLY, TQ1, native sleep level 2 and lifecycle 1, KV-first.
- Common protected epoch0 checkpoint at
  `/data/adafloor_shared_state/common_epoch0_probe_gpu09_kv380800_permanent/epoch_000_mode0_probe/checkpoints/qwen3moe_for_eagle3/global_step_5`.
- Frozen policy, five rollout-only steps, no actor updates or new checkpoints.
- The same 160-prompt DeepScaleR cohort as common epoch0, in original source
  order rather than length-sorted order. Batch 32, n16, 512 responses per step.
- Prompt cap 1024, response cap 16384, rollout seed 0, data and model seed 42.
  Temperature 0.9, top-p 0.9, top-k 50, EOS enabled.
- Fixed per-rank KV capacity 349952 tokens, or 2734 blocks of 128 tokens. This
  is the previously validated EP8 capacity, not the different EP16 capacity.
- No length sorting, planner, TailGuard, elastic shrink, early stop, prompt
  regrouping or sidecar. No inherited `ADAFLOOR_` environment configuration.
- Capture sizes `[1,2,4,8,12,16,24,32]`, matching the prior composition path.

## Measurement

An opt-in host-only probe records each rank's local request completion through
the existing output processor and its EP worker's decode completion through the
existing distributed termination check. It adds no NPU operation or collective.
Existing native resource-release markers provide a separate physical-release
check. The probe is disabled unless `VLLM_BASELINE_DUMMY_TAIL_AUDIT=1`.

For each step, let `C[r]` denote local rollout completion, `T[w]` the latest
reported decode completion in worker `w`, and `G = max(T[0], T[1])`.

```
Within-worker completed-local occupancy = sum_r (T[worker(r)] - C[r])
Between-worker decode-completion gap    = 8 * sum_w (G - T[w])
Total completed-local tail              = sum_r (G - C[r])
```

The first two intervals are disjoint and their sum is checked against the
third. Quantities are rank-seconds. Percentages use `16 * rollout_seconds` per
step, including normal rollout preparation and cleanup. Five-step percentages
are ratios of summed rank-seconds, not unweighted averages of percentages.

Within-worker occupancy is not immediately available physical capacity. Those
ranks remain bound to expert execution until a safe group change is possible.
Neither interval measures AICore inactivity. The separate confirmed
between-worker free interval uses the last native-release timestamp in each
worker, rather than assuming decode completion immediately frees its devices.

## Launch and audit

Runner `tools/run_baseline_dp2ep8_dummy.py` provides `dry-run`, `run`, and
`analyze`. Output root
`/data/adafloor_graph_results/verl_baseline_dp2_ep8_dummy_20261117`.

The persistent tmux queue is `baseline_dp2ep8_dummy_1117_q`. It waits for the
pre-existing profiling controller PID 101056 to exit and for all devices to be
idle on two consecutive checks. It does not stop or alter that profiling job.
`STATUS.json` reports queued, running, runtime error, output audit error or
audited completion. `QUEUED_PROTOCOL.json` records the requested protocol before
device acquisition. `launch.json` is written only when launch can proceed.

On successful execution, the automatic audit checks all 80 rank-step event
sequences, actual group membership, fixed KV capacity, FULL execution, native
release, five rollout durations and all 2560 saved responses. The actual prompt
cohort must match common epoch0. Empty or missing generations, unexpected shrink
or incomplete measurements reject the result. Reward, generated token count,
throughput and preemption count are reported per step alongside the tail
breakdown. `RESULT.json` is created only after this audit succeeds.

Inspect progress without launching a second copy

```bash
cat /data/adafloor_graph_results/verl_baseline_dp2_ep8_dummy_20261117/STATUS.json
tmux attach -t baseline_dp2ep8_dummy_1117_q
```

Recompute the completed output audit

```bash
cd /workspace/cann-recipes-train/llm_rl/qwen3_014/qwen3_main
python3 tools/run_baseline_dp2ep8_dummy.py analyze
```

The queue's first nonwaiting preflight found an unrelated job occupying the
devices and did not start an experiment. Its diagnostic is retained as
`preflight_busy.log`. This is not a baseline runtime failure.
