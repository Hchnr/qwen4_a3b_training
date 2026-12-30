import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


path = Path(__file__).parents[2] / "tools" / "flash_next_expert_placement_offline.py"
spec = importlib.util.spec_from_file_location("expert_placement_offline", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TestExpertPlacement(unittest.TestCase):
    def test_greedy_preserves_experts_and_reduces_known_hotspot(self):
        # Two hot experts share a contiguous group, but can be placed separately.
        counts = np.array([[[[10, 10, 1, 1]]]], dtype=np.int64)
        contiguous = np.array([[[0, 1], [2, 3]]])
        candidate = module.greedy_placement(counts, 2)
        self.assertEqual(sorted(candidate.reshape(-1).tolist()), [0, 1, 2, 3])
        self.assertEqual(module.score(counts, candidate)["max"], 1.0)
        self.assertGreater(module.score(counts, contiguous)["max"], 1.0)


    def test_invalid_placement_and_zero_assignment_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "every expert exactly once"):
            module.score(np.ones((1, 1, 1, 4), dtype=np.int64), np.array([[[0, 1], [1, 2]]]))
        with self.assertRaisesRegex(ValueError, "zero-assignment"):
            module.score(np.zeros((1, 1, 1, 4), dtype=np.int64), np.array([[[0, 1], [2, 3]]]))


    def test_load_rejects_missing_step_and_corrupt_counts(self):
        with TemporaryDirectory() as tmp:
            node = Path(tmp) / "node"
            node.mkdir()
            record = {"rank": 0, "iteration": 1, "microbatches": 1, "layers": [{
                "layer": "trunk.0", "expert_counts": [2, 1, 1, 0], "actual_assignments": 4,
                "expected_assignments": 4, "omitted_assignments": 0,
            }]}
            file = node / "dp_rank_00000.jsonl"
            file.write_text(json.dumps(record) + "\n")
            counts, names = module.load_counts([node], steps=1, experts=4, layers=1,
                                               ranks_per_node=1, microbatches=1)
            self.assertEqual(names, ["trunk.0"])
            self.assertEqual(counts.tolist(), [[[[2, 1, 1, 0]]]])
            with self.assertRaisesRegex(ValueError, "missing steps"):
                module.load_counts([node], steps=2, experts=4, layers=1, ranks_per_node=1, microbatches=1)
            record["layers"][0]["expected_assignments"] = 5
            file.write_text(json.dumps(record) + "\n")
            with self.assertRaisesRegex(ValueError, "invalid router counts"):
                module.load_counts([node], steps=1, experts=4, layers=1, ranks_per_node=1, microbatches=1)
            record["layers"][0].update(expected_assignments=4, tokens=2, topk=1)
            file.write_text(json.dumps(record) + "\n")
            with self.assertRaisesRegex(ValueError, "invalid router counts"):
                module.load_counts([node], steps=1, experts=4, layers=1, ranks_per_node=1,
                                   microbatches=1, expected_tokens=2, expected_topk=2)
