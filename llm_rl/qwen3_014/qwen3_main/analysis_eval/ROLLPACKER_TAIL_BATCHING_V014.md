# RollPacker tail batching on Ascend

This is a reimplementation of RollPacker §3 (NSDI 2026), not a port of the
complete RollPacker system. It omits the parallelism planner, asynchronous
reward computation, and stream trainer. The rollout executes on one fixed EP16
group with no elastic MoE placement, device release, or auxiliary inference.

The experiment reuses the main DeepScaleR dataset subset, permanent common
epoch-0 checkpoint, Qwen3-30B-A3B, seeds 0/2/3, and two five-update epochs per
seed. The engine uses vLLM 0.14.1 Ascend `FULL_DECODE_ONLY`, TQ1, native sleep
level 2, EP16/TP1, and 380,800 configured KV tokens per rank. At most 32
sequences per rank run simultaneously in the original cap32 control. The cap50
rerun preallocates 50 runner slots and selects admission limits of 50 in the
four short rounds and 32 in the long round, without increasing the KV budget.
The per-round graphs use the matching upper capture size, and rank audits
measure actual scheduled and FULL-decode concurrency. The shared K=8 padding objective uses
only historical lengths and the actual request order; it does not select or
reorder prompts. Short-round bucket estimates reuse the first four per-prompt
historical length estimates for the four additional candidates and account for
queued requests and early cancellation.

Each short round offers 40 new prompts with 20 candidates each. The first 32
prompts to attain 16 completions advance to GRPO with exactly those 16 samples.
Same-tick ties are broken by input order. The engine immediately cancels excess
live requests for a complete prompt and cancels unresolved candidate requests
when the batch quota is met. The four short rounds defer eight prompts each.
The long round regenerates all 32 deferred prompts from scratch, with 16
samples each and no speculation. Each accepted step updates the current actor;
only the prompt, not previously generated tokens, carries over to the long
round. The five rounds account for all 160 original prompts and 2,560 retained
responses, on the main experiment's global 16,384-token response cap.

For the separate seed-0 cold-start arm, use `--cold-start` and a new
`rollpacker_tail_batching_cold_*` output directory. The first five updates use
the pretrained Megatron weights without resuming a prior RL run, and static K8
sizes for each round type. Subsequent epochs resume their own preceding
checkpoint and use only this arm's collected history. The cold receipt reports
the elapsed launcher time (including epoch boundaries) and the sum of measured
step durations separately at 5, 10, and 15 updates.

The archived v0.14 verl and Ada-P4 seed-0 arms both resume the protected
common epoch-0 checkpoint. That checkpoint's source run was v0.11 eager, so
its measured first-epoch time cannot be spliced into a v0.14 cold-start result.
The archived arms remain valid references for the shared-checkpoint comparison.

`tools/run_rollpacker_cold_comparison.py` queues the complete seed-0 comparison
after the matched Figure 6 seeds pass. It remeasures RollPacker and both
controls on v0.14 FULL decode with TQ1 and native sleep level 2. The controls
share one newly measured vanilla epoch 0 and then continue independently,
enabling the Ada-P4 planner and executor only after the first five updates.
The same pretrained model, dataset, update count and sampling configuration
are used throughout. The initial control checkpoint is staged only after its
on-disk save finishes. Trainer-step, trainer-launch and driver wall times are
recorded separately to keep checkpoint staging and orchestration from being
mistaken for rollout or policy-update latency.

The fourth arm, RollPacker → Ada-P4, shares the measured RollPacker epoch 0
and starts Ada-P4 from that exact checkpoint and its 160-prompt length
history. Subsequent epochs collect their own history; they do not continue
tail batching or borrow the vanilla history. The hybrid's first-epoch
history includes the 16 retained responses per prompt, not canceled
candidates, so changes in the observed length distribution are part of
this combined method. All four arms charge their respective first epoch.

Report kept response tokens per elapsed rollout second and per occupied
rank-second. The denominators include all short- and long-round rollout time,
including discarded work. Separately record completed-but-unused and canceled
partial tokens. Do not count them as output. The RollPacker rank-time is 16
times rollout time, even if some ranks finish locally earlier. Compare with the
identical-seed main-table results and use the primary-occupancy ledger for
Ada-P4, rather than subtracting estimated release opportunities. The comparison
is an updated-policy result and does not imply token-by-token output parity or
attribute all Ada-P4 gains to the planner alone.

Run a single seed or inspect its configuration from `qwen3_main`:

```sh
root=/data/adafloor_graph_results/rollpacker_tail_batching_v014_cap50_20261126
python3 tools/run_rollpacker_tail_batching.py dry-run --root "$root" --seed 0
python3 -u tools/run_rollpacker_tail_batching.py run --root "$root" --seed 0
python3 tools/report_rollpacker_tail_batching.py "$root"
```

The continuation waits for a verified two-epoch receipt before advancing one
seed at a time. The report combines only verified seeds into `comparison.json`.
