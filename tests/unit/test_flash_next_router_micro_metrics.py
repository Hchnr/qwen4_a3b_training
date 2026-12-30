import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from qwen_sft.megatron.flash_next.router_micro_metrics import (
    append_private, build_record, capture, enabled_from_environment,
)


class RouterMicroMetricsTest(unittest.TestCase):
    def setUp(self):
        self.routes = torch.tensor([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1],
                                    [1, 0, 0, 1], [1, 0, 1, 0]], dtype=torch.bool)
        self.eligible = torch.tensor([1, 0, 1, 0, 0], dtype=torch.bool)
        self.physical = self.routes.sum(dim=0, dtype=torch.int64)

    def observe(self, *, routes=None, layer='mtp.0', slot=0, eligible=None, physical=None):
        routes = self.routes if routes is None else routes
        return capture(layer=layer, slot=slot, routing_map=routes, experts=4, topk=2,
                       nonpadding_tokens=3, mtp_eligible_mask=self.eligible if eligible is None else eligible,
                       physical_counts=self.physical if physical is None else physical)

    def test_bool_nonpadding_and_mtp_eligible_separate(self):
        original = self.routes.clone()
        version = self.routes._version
        obs = self.observe()
        self.assertEqual(obs.physical_counts.tolist(), [3, 2, 3, 2])
        self.assertEqual(obs.nonpadding_counts.tolist(), [1, 2, 2, 1])
        self.assertEqual(obs.mtp_eligible_counts.tolist(), [1, 1, 1, 1])
        self.assertEqual(obs.mtp_eligible_tokens.item(), 2)
        self.assertEqual(obs.invalid_token_rows.item(), 0)
        self.assertTrue(torch.equal(original, self.routes))
        self.assertEqual(version, self.routes._version)

    def test_compact_ids_equivalent_and_invalid_rows_reported(self):
        ids = torch.tensor([[0, 1], [1, 2], [2, 3], [0, 3], [0, 2]], dtype=torch.int64)
        obs = self.observe(routes=ids)
        self.assertEqual(obs.nonpadding_counts.tolist(), [1, 2, 2, 1])
        self.assertEqual(obs.mtp_eligible_counts.tolist(), [1, 1, 1, 1])
        self.assertEqual(obs.invalid_token_rows.item(), 0)
        bad = ids.clone()
        bad[0] = torch.tensor([1, 1])
        bad[1] = torch.tensor([-1, 5])
        bad_obs = self.observe(routes=bad)
        self.assertEqual(bad_obs.invalid_token_rows.item(), 2)
        self.assertEqual(bad_obs.nonpadding_counts.tolist(), [0, 2, 1, 1])

    def test_zero_real_no_tokens_and_non_mtp_use_prefix(self):
        no_tokens = capture(layer='trunk.0', slot=0, routing_map=self.routes, experts=4, topk=2,
                            nonpadding_tokens=0, mtp_eligible_mask=torch.zeros(5, dtype=torch.bool),
                            physical_counts=self.physical)
        self.assertEqual(no_tokens.nonpadding_counts.tolist(), [0, 0, 0, 0])
        self.assertEqual(no_tokens.mtp_eligible_counts.tolist(), [0, 0, 0, 0])
        trunk = self.observe(layer='trunk.0', eligible=torch.tensor([1, 1, 1, 0, 0], dtype=torch.bool))
        self.assertEqual(trunk.nonpadding_counts.tolist(), trunk.mtp_eligible_counts.tolist())

    def test_coverage_and_private_output(self):
        observations = [self.observe(layer='trunk.0', slot=0,
                                     eligible=torch.tensor([1, 1, 1, 0, 0], dtype=torch.bool)),
                        self.observe(layer='mtp.0', slot=0)]
        record = build_record(iteration=4, rank=3, world_rank=11, observations=observations,
                              expected_layers=['trunk.0', 'mtp.0'], microbatches=1)
        self.assertEqual(record['dp_rank'], 3)
        self.assertEqual(record['world_rank'], 11)
        self.assertEqual([r['layer'] for r in record['observations']], ['trunk.0', 'mtp.0'])
        self.assertEqual(record['observations'][0]['num_experts'], 4)
        self.assertEqual(record['observations'][0]['topk'], 2)
        with self.assertRaisesRegex(ValueError, 'coverage'):
            build_record(iteration=4, rank=3, observations=observations[:1],
                         expected_layers=['trunk.0', 'mtp.0'], microbatches=1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'counts.jsonl'
            append_private(path, record)
            self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
            self.assertEqual(json.loads(path.read_text()), record)
            os.chmod(path, 0o644)
            with self.assertRaises(PermissionError):
                append_private(path, record)
            os.chmod(path, 0o600)
            link = Path(directory) / 'link'
            link.symlink_to(path)
            with self.assertRaises(OSError):
                append_private(link, record)

    def test_scope_and_malformed_inputs(self):
        self.assertFalse(enabled_from_environment({}))
        self.assertFalse(enabled_from_environment({'QWEN_FLASH_ROUTER_MICRO_METRICS': '0'}))
        self.assertTrue(enabled_from_environment({'QWEN_FLASH_ROUTER_MICRO_METRICS': '1'}))
        with self.assertRaises(ValueError):
            enabled_from_environment({'QWEN_FLASH_ROUTER_MICRO_METRICS': 'true'})
        with self.assertRaises(ValueError):
            self.observe(eligible=torch.ones(3, dtype=torch.bool))
        with self.assertRaises(ValueError):
            self.observe(routes=torch.zeros(5, 3, dtype=torch.float32))


if __name__ == '__main__':
    unittest.main()
