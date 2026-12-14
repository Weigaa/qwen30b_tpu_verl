"""Synthetic parser fixtures, never counted as hardware experiment evidence."""
from datetime import datetime,timezone,timedelta
import json
from pathlib import Path
import tempfile
import unittest

from analyze_profiles import analyze


class ProfileParserTests(unittest.TestCase):
    def test_conservative_device_mapping_and_real_block_counter(self):
        with tempfile.TemporaryDirectory(prefix='synthetic_resource_parser_') as directory:
            root=Path(directory)
            for name in ('epoch_001/logs','epoch_001/rollout_data','device_samples'):(root/name).mkdir(parents=True)
            def save(name,value): (root/name).write_text(json.dumps(value))
            save('launch.json',dict(method='vanilla'));save('exit.json',dict(exit_code=0))
            t=datetime(2026,11,17,8,tzinfo=timezone(timedelta(hours=8))).timestamp()
            lines=['Initializing a V1 LLM engine (v0.14.1)']
            output=[]
            def line(marker,row):lines.append(marker+' '+json.dumps(row))
            for rank in range(16):
                count=rank+10
                lines.append(f'2026-11-17 08:00:26,000 MODE1_STEP_RUNTIME_AUDIT '+json.dumps(dict(
                    step=1,rank=rank,complete=True,full_iterations=count-1,eager_iterations=1,preemptions=0)))
                line('RESOURCE_HIGHWATER',dict(step=1,rank=rank,complete=True,num_blocks=1024,
                    peak_used_blocks_including_null=650,minimum_free_blocks=374,
                    attention_graph_workspace_bytes=1024,workspace_scope='Synthetic only'))
                line('RESOURCE_DEVICE_IDENTITY',dict(rank=rank,ray_accelerator_ids={'NPU':[str(15-rank)]}))
                for stage,end,duration in [('actor_to_rollout',t,5),('generation',t+27,27),('local_release',t+29,2)]:
                    line('RESOURCE_PHASE_EVENT',dict(stage=stage,rank=rank,step=1,event='end',time=end,duration_s=duration))
                for index in [1,8,*([16] if count>=16 else []),count]:
                    lines.append(f'11-17 08:00:{index:02d} rollout_forward_begin dp_rank={rank} iteration={index}')
                for _ in range(32):output.append(dict(rollout_rank=rank,vllm_raw_response_len=count))
            (root/'epoch_001/logs/synthetic.txt').write_text('\n'.join(lines))
            (root/'epoch_001/rollout_data/1.jsonl').write_text('\n'.join(map(json.dumps,output)))
            util=[dict(complete=True,begin=t+17+i,end=t+17.2+i,
                devices=[dict(phy=phy,aicore=phy) for phy in range(16)]) for i in range(6)]
            endpoints=[dict(card=card,chip=chip,tx_gbps=1.,rx_gbps=1.) for card in range(8) for chip in range(2)]
            hccs=[dict(complete=True,begin=t+17+i,end=t+17.2+i,endpoints=endpoints,fabric_GB_s=16.) for i in range(6)]
            for name,rows in [('util_samples.jsonl',util),('hccs_samples.jsonl',hccs)]:
                (root/'device_samples'/name).write_text('\n'.join(map(json.dumps,rows)))
            result=analyze(root)
            self.assertEqual(result['status'],'COMPLETE_AUDITED')
            self.assertEqual(result['rank_to_physical_device'][0],15)
            self.assertTrue(result['dummy_samples_observed'])
            self.assertEqual(result['hccs_phase_GB_s']['steady_generation']['mean'],16.)


if __name__=='__main__':unittest.main()
