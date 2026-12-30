"""CPU contracts for local expert token tagging and logical-key alignment."""
import importlib.util
from pathlib import Path
import sys
import unittest

import torch


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    'flash_next_local_moe_alignment', ROOT / 'tools/experimental/flash_next_local_moe_alignment.py')
alignment = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = alignment
spec.loader.exec_module(alignment)

IDENTITY = tuple(range(16))
INTERLEAVED = tuple(value for i in range(8) for value in (i, i + 8))


def fixtures(source_ranks=(0, 1), dtype=torch.bfloat16):
    originals, routes = {}, {}
    for rank in source_ranks:
        x = (torch.arange(12, dtype=torch.float32).reshape(3, 4) / 8 + rank).to(dtype)
        originals[rank] = alignment.tag_tokens(x, rank)
        routes[rank] = torch.tensor([[(rank + row + j) % 16 for j in range(10)]
                                     for row in range(3)], dtype=torch.int64)
    return originals, routes


def batch(mapping, ep_rank, originals, routes, *, reverse=False):
    rows, values, counts = [], [], []
    for physical in range(ep_rank * 8, (ep_rank + 1) * 8):
        logical = mapping[physical]
        keys = [(logical, source, token) for source in sorted(routes)
                for token, ids in enumerate(routes[source].tolist()) if logical in ids]
        if reverse:
            keys.reverse()
        counts.append(len(keys))
        for expert, source, token in keys:
            rows.append(originals[source][token].clone())
            values.append(torch.tensor([expert, source, token, 1], dtype=originals[source].dtype))
    return torch.stack(rows), torch.tensor(counts), torch.stack(values)


class LocalMoEAlignmentContract(unittest.TestCase):
    def test_tag_tokens_clones_and_exactly_encodes_rank_and_token(self):
        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                x = torch.zeros((128, 4), dtype=dtype)
                tagged = alignment.tag_tokens(x, 3)
                self.assertFalse(tagged.data_ptr() == x.data_ptr())
                self.assertEqual(float(tagged[-1, 0]), 3.0)
                self.assertEqual(float(tagged[-1, 1]), 127.0)
                self.assertTrue(torch.equal(x, torch.zeros_like(x)))
        for x, rank in ((torch.zeros(0, 3), 0), (torch.zeros(129, 3), 0),
                        (torch.zeros(3, 2), 0), (torch.zeros(3, 3, dtype=torch.int64), 0),
                        (torch.full((3, 3), float('nan')), 0), (torch.zeros(3, 3), 4)):
            with self.subTest(shape=x.shape, rank=rank), self.assertRaises(ValueError):
                alignment.tag_tokens(x, rank)

    def test_mapping_and_order_preserve_logical_assignments_across_owners(self):
        for sources in ((0, 1), (2, 3)):
            with self.subTest(sources=sources):
                originals, routes = fixtures(sources)
                all_maps = []
                for mapping in (IDENTITY, INTERLEAVED):
                    for reverse in (False, True):
                        merged = {}
                        for owner in (0, 1):
                            expected = alignment.expected_assignments(routes, mapping, owner)
                            x, counts, values = batch(mapping, owner, originals, routes, reverse=reverse)
                            aligned = alignment.align_expert_batches(x, counts, values, mapping, owner,
                                                                     sources, originals)
                            alignment.require_complete_assignments(aligned, expected)
                            self.assertFalse(set(merged) & set(aligned))
                            merged.update(aligned)
                        self.assertEqual(len(merged), 60)
                        all_maps.append(merged)
                for other in all_maps[1:]:
                    self.assertEqual(set(all_maps[0]), set(other))
                    for key in all_maps[0]:
                        for left, right in zip(all_maps[0][key], other[key], strict=True):
                            self.assertTrue(torch.equal(left, right))

    def test_missing_or_unexpected_assignments_are_rejected(self):
        originals, routes = fixtures()
        x, counts, values = batch(IDENTITY, 0, originals, routes)
        aligned = alignment.align_expert_batches(x, counts, values, IDENTITY, 0, (0, 1), originals)
        expected = alignment.expected_assignments(routes, IDENTITY, 0)
        missing = dict(aligned); missing.pop(next(iter(missing)))
        with self.assertRaises(ValueError):
            alignment.require_complete_assignments(missing, expected)
        extra = dict(aligned); extra[(15, 0, 0)] = (x[0], values[0])
        with self.assertRaises(ValueError):
            alignment.require_complete_assignments(extra, expected)

    def test_bad_counts_duplicates_forged_tags_and_payload_rejected(self):
        originals, routes = fixtures()
        x, counts, values = batch(IDENTITY, 0, originals, routes)
        invalid_counts = (counts[:-1], counts + 1, [float(v) for v in counts.tolist()], [-1] + counts[1:].tolist())
        for bad in invalid_counts:
            with self.subTest(counts=bad), self.assertRaises(ValueError):
                alignment.align_expert_batches(x, bad, values, IDENTITY, 0, (0, 1), originals)
        slot = next(index for index, count in enumerate(counts) if int(count) >= 2)
        offset = int(counts[:slot].sum())
        duplicate = x.clone(); duplicate[offset + 1] = duplicate[offset]
        fractional = x.clone(); fractional[0, 1] = .5
        wrong_rank = x.clone(); wrong_rank[0, 0] = 3
        bad_token = x.clone(); bad_token[0, 1] = 100
        forged_payload = x.clone(); forged_payload[0, 2] += 1
        nan = x.clone(); nan[0, 2] = float('nan')
        for bad in (duplicate, fractional, wrong_rank, bad_token, forged_payload, nan):
            with self.assertRaises(ValueError):
                alignment.align_expert_batches(bad, counts, values, IDENTITY, 0, (0, 1), originals)
        invalid_values = values.clone(); invalid_values[0, 0] = float('inf')
        with self.assertRaises(ValueError):
            alignment.align_expert_batches(x, counts, invalid_values, IDENTITY, 0, (0, 1), originals)
        with self.assertRaises(ValueError):
            alignment.align_expert_batches(x, counts, values[:-1], IDENTITY, 0, (0, 1), originals)

    def test_invalid_routes_mapping_sources_or_originals_rejected(self):
        originals, routes = fixtures()
        invalid = {**routes, 0: routes[0].clone()}; invalid[0][0, 0] = invalid[0][0, 1]
        bad_range = {**routes, 0: routes[0].clone()}; bad_range[0][0, 0] = 16
        for bad in (invalid, bad_range, {0: routes[0]}, {0: routes[0].float(), 1: routes[1]},
                    {0: routes[0][:, :-1], 1: routes[1]}):
            with self.assertRaises(ValueError):
                alignment.expected_assignments(bad, IDENTITY, 0)
        with self.assertRaises(ValueError):
            alignment.expected_assignments(routes, (0,) * 16, 0)
        with self.assertRaises(ValueError):
            alignment.expected_assignments(routes, IDENTITY, 2)
        x, counts, values = batch(IDENTITY, 0, originals, routes)
        forged = {**originals, 0: originals[0].clone()}; forged[0][0, 1] = 2
        with self.assertRaises(ValueError):
            alignment.align_expert_batches(x, counts, values, IDENTITY, 0, (0, 1), forged)
        with self.assertRaises(ValueError):
            alignment.align_expert_batches(x, counts, values, IDENTITY, 0, (0, 2), originals)

    def test_probe_uses_module_call_hooks_and_preserves_gradient(self):
        events = []
        class ToyMoE(torch.nn.Module):
            def forward(self, hidden_states, *, replay_topk_idx=None):
                self.received = replay_topk_idx
                return hidden_states * 2, None
        moe = ToyMoE()
        probe = alignment.SingleMoEProbe(moe)
        class Wrapper(torch.nn.Module):
            def __init__(self, module):
                super().__init__(); self.module = module
            def forward(self, *args, **kwargs):
                return self.module(*args, **kwargs)
        wrapped = Wrapper(probe)
        for name, module in (('root', wrapped), ('probe', probe), ('moe', moe)):
            module.register_forward_pre_hook(lambda _module, _args, n=name: events.append(n))
        x = torch.ones(2, 3, requires_grad=True)
        indices = torch.zeros(2, 10, dtype=torch.int64)
        y = wrapped(x, replay_topk_idx=indices)
        y.sum().backward()
        self.assertEqual(events, ['root', 'probe', 'moe'])
        self.assertIs(moe.received, indices)
        self.assertTrue(torch.equal(x.grad, torch.full_like(x, 2)))


if __name__ == '__main__':
    unittest.main()
