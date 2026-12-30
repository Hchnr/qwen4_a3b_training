"""Synthetic full control flow only; no authorized data or real loader."""
from types import SimpleNamespace
import json
import os
import unittest
from unittest.mock import patch
import torch
from qwen_sft.sft.collate import TokenBatch
from qwen_sft.sft.conversation import SequenceLengths
from test_stage4_three_k_binding import fixture
from tools.flash_next_stage4_three_k_refetch_probe import run_audit, CHECKS
from tools.flash_next_stage4_real_data_audit import check_pack as real_check_pack


def batch():
    return TokenBatch(torch.arange(400).reshape(1,400),torch.arange(400).reshape(1,400),
                      torch.ones((1,400)),torch.ones((1,3)),torch.tensor([[1,2,2]]),
                      SequenceLengths(1,399,1,400))

class RefetchProbeTest(unittest.TestCase):
    def test_synthetic_entry_and_denominator_failure(self):
        captures,certificate,proof=fixture()
        base=SimpleNamespace(schedule=SimpleNamespace(seed=1),_sharders={0:SimpleNamespace(blocks=[])},_workers=[1])
        for fail in (False,True):
            read_fd,write_fd=os.pipe(); events=[]
            def progress(event,rank,elapsed,peak): events.append(event)
            progress.fd=write_fd
            def fake_capture(*args,**kwargs):
                for rank in range(8):
                    progress('source_started',rank,None,None);progress('source_done',rank,1,1)
                return captures,None
            patches=[patch('tools.flash_next_stage4_certificate_match.capture_node_for_match',side_effect=fake_capture),
                patch('qwen_sft.data.schedule.EpisodeSharder',return_value=object()),
                patch('tools.flash_next_stage4_real_data_audit.check_occurrence',return_value=SimpleNamespace(batch=batch())),
                patch('tools.flash_next_stage4_real_data_audit.check_source_pack'),
                patch('tools.flash_next_stage4_real_data_audit.check_pack',side_effect=lambda batches,physical,precompute_mrope: real_check_pack(batches,physical,precompute_mrope=False))]
            if fail: patches.append(patch('tools.flash_next_stage4_three_k_count_contract.audit_count_vectors',side_effect=ValueError('private sentinel')))
            from contextlib import ExitStack
            try:
                with ExitStack() as stack:
                    for item in patches:stack.enter_context(item)
                    if fail:
                        with self.assertRaises(ValueError):run_audit(base,None,None,certificate,proof,progress)
                    else:run_audit(base,None,None,certificate,proof,progress)
                os.close(write_fd)
                output=os.read(read_fd,65536)
                if fail:self.assertEqual(output,b'')
                else:
                    value=json.loads(output)
                    self.assertEqual(value['checks'],{key:True for key in CHECKS})
                self.assertNotIn(b'private sentinel',output)
            finally:os.close(read_fd)

if __name__=='__main__':unittest.main()
