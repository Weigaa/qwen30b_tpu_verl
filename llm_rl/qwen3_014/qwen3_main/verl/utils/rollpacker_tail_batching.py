"""RollPacker §3 tail batching only, on a fixed external-DP/EP16 engine."""

import gc
from collections import Counter
from contextlib import contextmanager
from heapq import heappop, heappush
import json
from pathlib import Path
import shutil
from types import SimpleNamespace


PROMPTS, RESPONSES, RANKS = 32, 16, 16
CANDIDATE_PROMPTS, CANDIDATE_RESPONSES = 40, 20
SHORT_ROUNDS = PROMPTS // (CANDIDATE_PROMPTS - PROMPTS)
LOCAL_CANDIDATES = CANDIDATE_PROMPTS * CANDIDATE_RESPONSES // RANKS
MAX_RUNNING = 32
STATIC_K8 = {32: [4, 8, 12, 16, 20, 24, 28, 32],
             50: [6, 12, 18, 25, 31, 37, 43, 50]}


class ShortRound:
    """All ranks observe the same completion ticks. Ties use input order."""

    def __init__(self):
        self.pending = set(range(CANDIDATE_PROMPTS * CANDIDATE_RESPONSES))
        self.kept = set()
        self.winners = []
        self.finished_by_prompt = [[] for _ in range(CANDIDATE_PROMPTS)]

    def advance(self, completed):
        completed = sorted(completed)
        if len(set(completed)) != len(completed) or not set(completed) <= self.pending:
            raise ValueError("unexpected duplicate or canceled completion")
        self.pending.difference_update(completed)
        for candidate in completed:
            if len(self.winners) == PROMPTS:
                break
            prompt = candidate // CANDIDATE_RESPONSES
            finished = self.finished_by_prompt[prompt]
            if len(finished) == RESPONSES:
                continue
            finished.append(candidate)
            if len(finished) == RESPONSES:
                self.winners.append(prompt)
                self.kept.update(finished)
                lo = prompt * CANDIDATE_RESPONSES
                self.pending.difference_update(range(lo, lo + CANDIDATE_RESPONSES))
        if len(self.winners) == PROMPTS:
            self.pending.clear()


class EpochCycle:
    """Four batches of 40 unseen prompts, then 32 deferred prompts from scratch."""

    def __init__(self):
        self.deferred = []
        self.completed_shorts = 0
        self._source = None

    def rounds(self, batches, total_rounds):
        from verl import DataProto

        if not 1 <= total_rounds <= SHORT_ROUNDS + 1:
            raise ValueError("RollPacker study requires a five-round cycle (or a short smoke prefix)")
        source = []
        for batch in batches:
            source.append(DataProto.from_single_dict(batch))
            if sum(len(b) for b in source) >= CANDIDATE_PROMPTS * min(SHORT_ROUNDS, total_rounds):
                break
        pool = DataProto.concat(source)
        self._source = pool
        for i in range(min(SHORT_ROUNDS, total_rounds)):
            lo = i * CANDIDATE_PROMPTS
            hi = lo + CANDIDATE_PROMPTS
            if hi > len(pool):
                raise ValueError("insufficient prompts for RollPacker cycle")
            yield "short", pool.select_idxs(list(range(lo, hi)))
            if self.completed_shorts != i + 1:
                raise RuntimeError("short round was not committed by the trainer")
        if total_rounds == SHORT_ROUNDS + 1:
            if len(pool) != PROMPTS * total_rounds or len(self.deferred) != PROMPTS:
                raise RuntimeError("incomplete RollPacker long queue or mismatched epoch size")
            yield "long", DataProto.concat(self.deferred)

    def commit(self, batch, keep):
        """Commit from the trainer before constructing its 512 selected GRPO rows."""
        import numpy as np

        groups = np.asarray(keep, dtype=bool).reshape(CANDIDATE_PROMPTS, CANDIDATE_RESPONSES)
        counts = groups.sum(axis=1)
        if (counts == RESPONSES).sum() != PROMPTS or not np.isin(counts, (0, RESPONSES)).all():
            raise RuntimeError(f"invalid RollPacker selection counts: {counts}")
        # _get_gen_batch has removed prompt tensors from the offered trainer
        # batch. Recover complete, unmodified rows from the source pool.
        if len(batch) != CANDIDATE_PROMPTS or self._source is None:
            raise RuntimeError("short round has no original prompt records")
        lo = self.completed_shorts * CANDIDATE_PROMPTS
        self.deferred.extend(self._source.select_idxs([lo + int(i)]) for i in np.flatnonzero(counts == 0))
        self.completed_shorts += 1
        return np.flatnonzero(groups.reshape(-1))


def short_occupancy(lengths, max_running=MAX_RUNNING):
    """Estimate padding from historical lengths, including queued candidates."""
    if len(lengths) != LOCAL_CANDIDATES * RANKS or min(lengths) <= 0:
        raise ValueError("short graph plan requires 800 positive predicted lengths")
    if not MAX_RUNNING <= max_running <= LOCAL_CANDIDATES:
        raise ValueError("unsupported RollPacker concurrency")
    race = ShortRound()
    active = set()
    waiting = [iter(range(r*LOCAL_CANDIDATES, (r+1)*LOCAL_CANDIDATES)) for r in range(RANKS)]
    events = []
    counts = Counter()
    at = 0
    while race.pending:
        per_rank = Counter(i // LOCAL_CANDIDATES for i in active)
        for rank, queue in enumerate(waiting):
            while per_rank[rank] < max_running:
                i = next(queue, None)
                if i is None:
                    break
                if i in race.pending:
                    active.add(i)
                    heappush(events, (at + lengths[i], i))
                    per_rank[rank] += 1
        while events and events[0][1] not in active:
            heappop(events)
        if not events:
            raise RuntimeError("predicted short round did not reach the sample quota")
        next_tick = events[0][0]
        counts[max(per_rank.values())] += next_tick - at
        at = next_tick
        completed = []
        while events and events[0][0] == at:
            _, i = heappop(events)
            if i in active:
                completed.append(i)
        race.advance(completed)
        active.intersection_update(race.pending)
    return counts


def graph_buckets(gen_batch, config, round_kind):
    """Same K=8 minimum-padding objective as the paper, on the actual ordering."""
    from tools.aclgraph_bucket_plan import optimal_capture_sizes, predicted_global_occupancy

    engine_limit = int(config.max_num_seqs)
    if engine_limit not in (MAX_RUNNING, LOCAL_CANDIDATES) or int(config.aclgraph_bucket_count) != 8:
        raise RuntimeError("RollPacker requires a 32- or 50-slot engine and K=8")
    max_running = engine_limit if round_kind == 'short' else MAX_RUNNING
    gen_batch.meta_info['rollpacker_max_num_seqs'] = max_running
    plan_path = config.get('aclgraph_bucket_plan_path', None) if hasattr(config, 'get') else getattr(config, 'aclgraph_bucket_plan_path', None)
    if not plan_path:
        if not getattr(config, 'rollpacker_static_buckets', False):
            raise RuntimeError("RollPacker requires a history plan unless static buckets are explicit")
        sizes = list(STATIC_K8[max_running])
        gen_batch.meta_info['aclgraph_capture_sizes'] = sizes
        return sizes
    path = Path(plan_path)
    priors = {int(i): lengths for entry in json.loads(path.read_text())
              for i, lengths in entry['rollpacker_length_prior'].items()}
    n = CANDIDATE_RESPONSES if round_kind == "short" else RESPONSES
    indices = gen_batch.non_tensor_batch['dataset_item_idx']
    cap = int(config.response_length)
    raw = [int(priors[int(i)][(j % n) % RESPONSES]) for j, i in enumerate(indices)]
    lengths = [max(1, min(v, cap)) for v in raw]
    if round_kind == 'short':
        histogram = short_occupancy(lengths, max_running)
    else:
        histogram = predicted_global_occupancy(
            {r: lengths[r*MAX_RUNNING:(r+1)*MAX_RUNNING] for r in range(RANKS)}, response_cap=cap)
    sizes, _ = optimal_capture_sizes(histogram, 8, max_local_batch_size=max_running)
    gen_batch.meta_info['aclgraph_capture_sizes'] = sizes
    return sizes


@contextmanager
def scheduler_limit(llm, limit):
    """Change the admission limit at an empty rollout boundary, not buffer sizes."""
    scheduler = llm.llm_engine.engine_core.engine_core.scheduler
    original = scheduler.max_num_running_reqs
    if not 1 <= limit <= scheduler.scheduler_config.max_num_seqs or scheduler.has_unfinished_requests():
        raise RuntimeError("RollPacker cannot set this cap on a busy or smaller engine")
    scheduler.max_num_running_reqs = limit
    try:
        yield
    finally:
        scheduler.max_num_running_reqs = original


def retire_consumed_cold_checkpoint(source, destination):
    """Allow the dedicated three-epoch study to use one checkpoint's disk space."""
    source, destination = Path(source), Path(destination)
    if shutil.disk_usage(destination).free >= 70 * 1024**3:
        return
    if source.resolve() != source or destination.resolve() != destination:
        raise RuntimeError("refusing checkpoint cleanup through a symlink")
    first = source.parents[2]
    study = first.parent.parent.parent
    if (study.parent != Path('/data/adafloor_graph_results')
            or not study.name.startswith('rollpacker_tail_batching_cold_')
            or first.name != 'epoch_000_mode0_vanilla'
            or source != first/'checkpoints'/'qwen3moe_for_eagle3'/'global_step_5'
            or destination != first.with_name('epoch_001_mode0_vanilla')/'checkpoints'/'qwen3moe_for_eagle3'
            or not (source/'actor').is_dir() or not (source/'data.pt').is_file()
            or (source/'.PRESERVE_COMMON_EPOCH0').exists()):
        raise RuntimeError(f"refusing to remove unexpected checkpoint: {source}")
    shutil.rmtree(source)
    print(f"ROLLPACKER_RETIRED_CONSUMED_CHECKPOINT {source}", flush=True)


def generate_short(llm, inputs, params, candidate_indices):
    """Run actual candidate requests, cancel live losers, and keep accounting by request.

    The existing CPU DP liveness all-gather carries one 50-bit completion mask
    per rank instead of a scalar liveness marker. No extra per-token collective
    or changes to NPU/EP groups. One prompt may span adjacent ranks on this backend.
    """
    import torch
    from vllm.distributed.parallel_state import get_ep_group
    from vllm.sampling_params import RequestOutputKind

    engine = llm.llm_engine
    if (engine.dp_group is None or engine.elastic_ep_no_dummy or engine.backend_dp_dummy_flow
            or torch.distributed.get_world_size(engine.dp_group) != RANKS
            or len(get_ep_group().ranks) != RANKS or not engine.external_launcher_dp
            or torch.distributed.get_world_size() != RANKS):
        raise RuntimeError("RollPacker requires synchronous external DP16 + fixed EP16")
    if engine.get_num_unfinished_requests():
        raise RuntimeError("RollPacker started with live requests")
    rank = torch.distributed.get_rank(engine.dp_group)
    first = rank * LOCAL_CANDIDATES
    if list(candidate_indices) != list(range(first, first + LOCAL_CANDIDATES)):
        raise RuntimeError("RollPacker candidate indices do not match the DP sharding contract")
    local = {}
    for i, input_prompt in enumerate(inputs):
        sp = (params[i] if isinstance(params, list) else params).clone()
        sp.output_kind = RequestOutputKind.FINAL_ONLY
        if sp.n != 1:
            raise ValueError("RollPacker expects one engine request per sample")
        internal = llm._add_request(input_prompt, sp)
        state = engine.output_processor.request_states[internal]
        local[state.external_req_id] = (i, internal)
    race = ShortRound()
    finished = {}
    live_bits = 0
    canceled = 0
    canceled_tokens = 0
    local_tensor = torch.empty(1, dtype=torch.int64)
    gathered = [torch.empty_like(local_tensor) for _ in range(RANKS)]

    def exchange():
        nonlocal live_bits, canceled, canceled_tokens
        local_tensor[0] = live_bits
        torch.distributed.all_gather(gathered, local_tensor, group=engine.dp_group)
        masks = [int(mask.item()) for mask in gathered]
        if any(masks):
            old_pending = race.pending.copy()
            completed = []
            for r, mask in enumerate(masks):
                while mask:
                    bit = mask & -mask
                    completed.append(r * LOCAL_CANDIDATES + bit.bit_length() - 1)
                    mask ^= bit
            race.advance(completed)
            removed = old_pending - race.pending - set(completed)
            if removed:
                abort = []
                for index, internal in local.values():
                    if first + index in removed:
                        state = engine.output_processor.request_states[internal]
                        canceled_tokens += len(state.detokenizer.output_token_ids)
                        abort.append(internal)
                if abort:
                    canceled += len(abort)
                    engine.abort_request(abort, internal=True)
        live_bits = 0
        return sorted({i // LOCAL_CANDIDATES for i in race.pending})

    engine._rollpacker_progress = exchange
    try:
        while engine.has_unfinished_requests():
            threshold = gc.get_threshold()
            gc.set_threshold(0)
            try:
                step_outputs = engine.step()
            finally:
                gc.set_threshold(*threshold)
            for output in step_outputs:
                if not output.finished:
                    raise RuntimeError("expected final-only RollPacker outputs")
                index, _ = local[output.request_id]
                finished[index] = output
                live_bits |= 1 << index
    finally:
        del engine._rollpacker_progress

    if len(race.winners) != PROMPTS or len(finished) + canceled != LOCAL_CANDIDATES:
        raise RuntimeError("incomplete RollPacker request accounting")
    keep = [first + i in race.kept for i in range(LOCAL_CANDIDATES)]
    outputs = [finished[i] if kept else SimpleNamespace(request_id="", outputs=[SimpleNamespace(token_ids=[])])
               for i, kept in enumerate(keep)]
    lengths = {i: len(out.outputs[0].token_ids) for i, out in finished.items()}
    return outputs, keep, dict(
        submitted=LOCAL_CANDIDATES, finished=len(finished), aborted=canceled, retained=sum(keep),
        retained_tokens=sum(n for i, n in lengths.items() if keep[i]),
        discarded_finished_tokens=sum(n for i, n in lengths.items() if not keep[i]),
        discarded_partial_tokens=canceled_tokens,
    )
