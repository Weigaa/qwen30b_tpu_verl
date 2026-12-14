import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location(
    'rollpacker_tail_batching', Path(__file__).parents[1]/'verl/utils/rollpacker_tail_batching.py')
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)


class ShortRoundTest(unittest.TestCase):
    def test_faster_candidates_win_and_slow_prompts_are_deferred(self):
        race = rp.ShortRound()
        fast = range(8, 40)
        race.advance(p*20+s for p in range(40) for s in range(5, 19))
        race.advance(p*20+19 for p in fast)
        self.assertFalse(race.winners)
        race.advance(p*20+3 for p in fast)
        self.assertEqual(race.winners, list(fast))
        self.assertEqual(race.kept, {p*20+s for p in fast for s in [3, *range(5, 20)]})
        self.assertFalse(race.pending)

    def test_simultaneous_completions_break_ties_deterministically(self):
        race = rp.ShortRound()
        race.advance(reversed(range(800)))
        self.assertEqual(race.winners, list(range(32)))
        self.assertEqual(race.kept, {p*20+s for p in range(32) for s in range(16)})
        self.assertFalse(race.pending)

    def test_short_graph_profile_models_running_limit_not_queued_count(self):
        histogram = rp.short_occupancy([1] * 800)
        self.assertEqual(max(histogram), 32)
        self.assertEqual(sum(histogram.values()), 2)
        self.assertEqual(rp.short_occupancy([1] * 800, 50), {50: 1})

    def test_round_cap_does_not_mutate_engine_buffer_capacity(self):
        scheduler = SimpleNamespace(max_num_running_reqs=50,
                                    scheduler_config=SimpleNamespace(max_num_seqs=50),
                                    has_unfinished_requests=lambda: False)
        client = SimpleNamespace(engine_core=SimpleNamespace(scheduler=scheduler))
        llm = SimpleNamespace(llm_engine=SimpleNamespace(engine_core=client))
        with rp.scheduler_limit(llm, 50):
            self.assertEqual(scheduler.max_num_running_reqs, 50)
        with self.assertRaisesRegex(LookupError, 'rollout failure'):
            with rp.scheduler_limit(llm, 32):
                self.assertEqual(scheduler.max_num_running_reqs, 32)
                self.assertEqual(scheduler.scheduler_config.max_num_seqs, 50)
                raise LookupError('rollout failure')
        self.assertEqual(scheduler.max_num_running_reqs, 50)
        scheduler.has_unfinished_requests = lambda: True
        with self.assertRaisesRegex(RuntimeError, 'busy'):
            with rp.scheduler_limit(llm, 32):
                self.fail('changed cap on a busy scheduler')

    def test_cold_buckets_require_no_history_and_keep_round_caps(self):
        cfg = SimpleNamespace(max_num_seqs=50, aclgraph_bucket_count=8,
                              rollpacker_static_buckets=True)
        for mode, cap in [('short', 50), ('long', 32)]:
            batch = SimpleNamespace(meta_info={})
            sizes = rp.graph_buckets(batch, cfg, mode)
            self.assertEqual(len(sizes), 8)
            self.assertEqual(sizes[-1], cap)
            self.assertEqual(batch.meta_info['rollpacker_max_num_seqs'], cap)
        cfg.rollpacker_static_buckets = False
        with self.assertRaisesRegex(RuntimeError, 'requires a history plan'):
            rp.graph_buckets(batch, cfg, 'short')

    def test_qualified_prompt_cancels_only_its_own_extras_before_round_ends(self):
        race = rp.ShortRound()
        race.advance(range(16))
        self.assertEqual(race.winners, [0])
        self.assertEqual(race.pending, set(range(20, 800)))
        with self.assertRaises(ValueError):
            race.advance([16])

    def test_epoch_covers_all_160_prompts_once_with_a_fresh_long_round(self):
        class Batch(list):
            @classmethod
            def from_single_dict(cls, rows):
                return cls(rows)

            @classmethod
            def concat(cls, parts):
                return cls(x for part in parts for x in part)

            def select_idxs(self, indices):
                return Batch(self[i] for i in indices)

        kept_prompts = []
        cycle = rp.EpochCycle()
        source = [range(i, i + 32) for i in range(0, 160, 32)]
        with patch.dict(sys.modules, {'verl': SimpleNamespace(DataProto=Batch)}):
            for kind, batch in cycle.rounds(source, 5):
                if kind == 'short':
                    # Reject the first eight prompts; the samples may arrive in any order.
                    keep = [p >= 8 and sample >= 4 for p in range(40) for sample in range(20)]
                    self.assertEqual(len(cycle.commit(batch, keep)), 512)
                    kept_prompts.extend(batch[8:])
                else:
                    self.assertEqual(batch, [i + j for i in range(0, 160, 40) for j in range(8)])
                    kept_prompts.extend(batch)
        self.assertEqual(sorted(kept_prompts), list(range(160)))

    def test_engine_returns_only_winning_tokens_and_counts_partial_abort(self):
        # Simulate a single synchronized completion tick across all 16 ranks.
        # Rank 0 contains the first 2.5 prompts, including 8 aborted requests.
        import numpy as np

        winners = {p * 20 + sample for p in range(32) for sample in range(16)}

        class Engine:
            dp_group = object()
            elastic_ep_no_dummy = backend_dp_dummy_flow = False
            external_launcher_dp = True

            def __init__(self):
                self.output_processor = SimpleNamespace(request_states={})
                self.requests = self.output_processor.request_states

            def get_num_unfinished_requests(self):
                return len(self.requests)

            def has_unfinished_requests(self):
                return bool(self._rollpacker_progress())

            def abort_request(self, requests, internal):
                assert internal
                for request in requests:
                    self.requests.pop(request)

            def step(self):
                outputs = []
                for request, state in list(self.requests.items()):
                    if int(state.external_req_id) in winners:
                        self.requests.pop(request)
                        outputs.append(SimpleNamespace(request_id=state.external_req_id, finished=True,
                                                       outputs=[SimpleNamespace(token_ids=[1, 2, 3])]))
                return outputs

        engine = Engine()

        def add_request(i, params):
            key = f'internal-{i}'
            engine.requests[key] = SimpleNamespace(external_req_id=str(i),
                                                  detokenizer=SimpleNamespace(output_token_ids=[1, 2]))
            return key

        def all_gather(outputs, local_mask, group):
            outputs[0][0] = local_mask[0]
            for rank in range(1, 16):
                outputs[rank][0] = (sum(1 << i for i in range(50) if rank*50 + i in winners)
                                    if local_mask[0] else 0)

        modules = {
            'torch': SimpleNamespace(int64=np.int64, empty=np.empty, empty_like=np.empty_like,
                                     distributed=SimpleNamespace(get_world_size=lambda *a: 16,
                                                                 get_rank=lambda *a: 0, all_gather=all_gather)),
            'vllm.distributed.parallel_state': SimpleNamespace(get_ep_group=lambda: SimpleNamespace(ranks=range(16))),
            'vllm.sampling_params': SimpleNamespace(RequestOutputKind=SimpleNamespace(FINAL_ONLY=1)),
        }
        llm = SimpleNamespace(llm_engine=engine, _add_request=add_request)
        with patch.dict(sys.modules, modules):
            outputs, keep, audit = rp.generate_short(llm, list(range(50)),
                SimpleNamespace(clone=lambda: SimpleNamespace(n=1)), list(range(50)))
        self.assertEqual(len(outputs), 50)
        self.assertEqual([i for i,v in enumerate(keep) if v], sorted(winners & set(range(50))))
        self.assertEqual(audit, dict(submitted=50, finished=42, aborted=8, retained=42,
                                      retained_tokens=126, discarded_finished_tokens=0, discarded_partial_tokens=16))
        self.assertEqual(engine.requests, {})


if __name__ == '__main__':
    unittest.main()
