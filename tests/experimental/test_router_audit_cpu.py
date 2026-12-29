"""CPU contract probe for the actual callback methods; no Megatron or CUDA.

Executes the two method ASTs from callbacks.py with lightweight fixtures so
the real code can be checked even without the pinned Megatron distribution.
This does not replace a real callback integration or GPU training test.
"""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch


source = Path(__file__).resolve().parents[2] / 'src/qwen_sft/megatron/callbacks.py'
tree = ast.parse(source.read_text())
original = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'ActionTrainCallback')
methods = [node for node in original.body if isinstance(node, ast.FunctionDef)
           and node.name in ('_count_routes', '_router_record')]
assert len(methods) == 2
fixture = ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name='Subject', bases=[], keywords=[],
                                                               body=methods, decorator_list=[])], type_ignores=[]))
namespace = {'torch': torch, 'is_activation_recomputing': lambda: False}
exec(compile(fixture, str(source), 'exec'), namespace)
Subject = namespace['Subject']


class Loader:
    grad_accumulation = 2
    dp_rank = 0
    pending = [SimpleNamespace(trace={'sequence_length': 8, 'physical_sequence_length': 8}) for _ in range(2)]
    aborted = False

    def abort(self):
        self.aborted = True


def make_subject():
    subject = Subject()
    subject._observe_routers = True
    subject._tp_size = 1
    subject.router_metrics_interval = 1
    subject._router_topk = {'trunk.0': 2, 'mtp.0': 2}
    modules = [SimpleNamespace(config=SimpleNamespace(num_moe_experts=3), topk=2) for _ in range(2)]
    # Use identity-hashable objects just as real torch modules are.
    modules = [type('Router', (), vars(m))() for m in modules]
    subject._router_keys = dict(zip(modules, subject._router_topk, strict=True))
    subject._router_counts = {key: [] for key in subject._router_topk}
    batches = [SimpleNamespace(input_ids=torch.zeros((1, 8)), lengths=SimpleNamespace(physical=6),
                               segment_lengths=(2, 4, 2)) for _ in range(2)]
    subject.runtime = SimpleNamespace(update_buffer=SimpleNamespace(cursor=2, batches=batches))
    return subject, modules


class RouterAuditTests(unittest.TestCase):
    def exercise(self, compact):
        subject, modules = make_subject()
        maps = []
        for microbatch in range(2):
            ids = torch.tensor([[i % 3, (i + 1) % 3] for i in range(microbatch, microbatch + 8)])
            routing = ids.to(torch.int32) if compact else torch.nn.functional.one_hot(ids, 3).bool().any(dim=1)
            maps.append(routing)
            for module in modules:
                subject._count_routes(module, (), {}, (None, routing))
        loader = Loader()
        real_cpu = torch.Tensor.cpu
        transfers = []
        def count_cpu(tensor, *args, **kwargs):
            transfers.append(1)
            return real_cpu(tensor, *args, **kwargs)
        with patch.object(torch.Tensor, 'cpu', count_cpu):
            record = subject._router_record(loader, 1)
        self.assertEqual(len(transfers), 1)
        for layer in record['layers']:
            mask = torch.tensor([True, True, True, True, True, True, False, False])
            if layer['layer'] == 'mtp.0':
                mask[1] = mask[5] = False
            reference = [0, 0, 0]
            useful = 0
            for routing in maps:
                for row, is_useful in zip(routing.tolist(), mask.tolist(), strict=True):
                    selected = [i for i, flag in enumerate(row) if flag] if not compact else row
                    for expert in selected:
                        if expert >= 0:
                            reference[expert] += 1
                            useful += int(is_useful)
            self.assertEqual(layer['expert_counts'], reference)
            self.assertEqual(layer['useful_tokens'], 2 * int(mask.sum()))
            self.assertEqual(layer['useful_assignments'], useful)
            self.assertEqual(layer['actual_assignments'], 32)
            self.assertEqual(layer['omitted_assignments'], 0)
        self.assertFalse(loader.aborted)

    def test_boolean_and_compact(self):
        for compact in (False, True):
            with self.subTest(compact=compact):
                self.exercise(compact)

    def test_dropped_assignment_aborts(self):
        for compact in (False, True):
            with self.subTest(compact=compact):
                subject, modules = make_subject()
                valid = (torch.tensor([[0, 1]] * 8, dtype=torch.int64) if compact
                         else torch.tensor([[True, True, False]] * 8))
                dropped = valid.clone()
                dropped[0, 1] = -1 if compact else False
                for _ in range(2):
                    subject._count_routes(modules[0], (), {}, (None, valid))
                    subject._count_routes(modules[1], (), {}, (None, dropped))
                loader = Loader()
                with self.assertRaisesRegex(RuntimeError, 'omitted expert assignments'):
                    subject._router_record(loader, 1)
                self.assertTrue(loader.aborted)

    def test_padding_compensation_still_aborts(self):
        subject, modules = make_subject()
        valid = torch.tensor([[True, True, False]] * 8)
        dropped = valid.clone()
        dropped[0, 1] = False
        dropped[6, 2] = True
        for _ in range(2):
            subject._count_routes(modules[0], (), {}, (None, valid))
            subject._count_routes(modules[1], (), {}, (None, dropped))
        loader = Loader()
        with self.assertRaisesRegex(RuntimeError, 'omitted expert assignments'):
            subject._router_record(loader, 1)
        self.assertTrue(loader.aborted)

    def test_two_real_tokens_cannot_cancel_a_missing_assignment(self):
        subject, modules = make_subject()
        valid = torch.tensor([[True, True, False]] * 8)
        compensated = valid.clone()
        compensated[0, 1] = False
        compensated[2, 2] = True
        # Row 0 and row 2 are both useful in trunk and MTP. Both the
        # physical and useful totals still equal topk * tokens.
        for _ in range(2):
            for module in modules:
                subject._count_routes(module, (), {}, (None, compensated))
        loader = Loader()
        with self.assertRaisesRegex(RuntimeError, 'malformed rows'):
            subject._router_record(loader, 1)
        self.assertTrue(loader.aborted)

    def test_compact_duplicate_expert_id_rejected(self):
        subject, modules = make_subject()
        compact = torch.tensor([[0, 1]] * 8, dtype=torch.int64)
        compact[0] = torch.tensor([0, 0])
        for _ in range(2):
            for module in modules:
                subject._count_routes(module, (), {}, (None, compact))
        loader = Loader()
        with self.assertRaisesRegex(RuntimeError, 'malformed rows'):
            subject._router_record(loader, 1)
        self.assertTrue(loader.aborted)

    def test_recompute_and_disabled_observer_do_not_record(self):
        subject, modules = make_subject()
        valid = torch.tensor([[True, True, False]] * 8)
        with patch.dict(namespace, {'is_activation_recomputing': lambda: True}):
            subject._count_routes(modules[0], (), {}, (None, valid))
        subject._observe_routers = False
        subject._count_routes(modules[0], (), {}, (None, valid))
        self.assertEqual(subject._router_counts['trunk.0'], [])

    def test_49_layers_ga4_record_matches_reference(self):
        subject, _ = make_subject()
        keys = [*(f'trunk.{i}' for i in range(48)), 'mtp.0']
        modules = [type('Router', (), {'config': SimpleNamespace(num_moe_experts=32), 'topk': 10})()
                   for _ in keys]
        subject._router_topk = dict.fromkeys(keys, 10)
        subject._router_keys = dict(zip(modules, keys, strict=True))
        subject._router_counts = {key: [] for key in keys}
        segments = [(4, 5, 7), (3, 8, 5), (5, 6, 5), (1, 10, 5)]
        batches = [SimpleNamespace(input_ids=torch.zeros((1, 16)),
                                   lengths=SimpleNamespace(physical=11 if idx else 9),
                                   segment_lengths=parts)
                   for idx, parts in enumerate(segments)]
        subject.runtime.update_buffer = SimpleNamespace(cursor=4, batches=batches)
        loader = Loader()
        loader.grad_accumulation = 4
        loader.pending = [SimpleNamespace(trace={'sequence_length': 16}) for _ in range(4)]
        generator = torch.Generator().manual_seed(291)
        expected = {key: [0] * 32 for key in keys}
        for batch in batches:
            for key, module in zip(keys, modules, strict=True):
                indices = torch.rand((16, 32), generator=generator).topk(10, dim=1).indices
                routing = torch.zeros((16, 32), dtype=torch.bool).scatter_(1, indices, True)
                subject._count_routes(module, (), {}, (None, routing))
                for expert, count in enumerate(routing.sum(dim=0).tolist()):
                    expected[key][expert] += count
        layers = subject._router_record(loader, 1)['layers']
        self.assertEqual([item['layer'] for item in layers], keys)
        for layer in layers:
            key = layer['layer']
            useful = 42 if key != 'mtp.0' else 34
            self.assertEqual(layer['expert_counts'], expected[key])
            self.assertEqual(layer['actual_assignments'], 16 * 4 * 10)
            self.assertEqual(layer['useful_tokens'], useful)
            self.assertEqual(layer['useful_assignments'], useful * 10)
            self.assertEqual(layer['omitted_assignments'], 0)

    def test_missing_microbatch_aborts(self):
        subject, modules = make_subject()
        valid = torch.tensor([[True, True, False]] * 8)
        for module in modules:
            subject._count_routes(module, (), {}, (None, valid))
        loader = Loader()
        with self.assertRaisesRegex(RuntimeError, 'Router calls or token lengths'):
            subject._router_record(loader, 1)
        self.assertTrue(loader.aborted)

    def test_real_end_inside_document_rejected(self):
        subject, modules = make_subject()
        subject.runtime.update_buffer.batches[0].segment_lengths = (2, 5, 1)
        valid = torch.tensor([[True, True, False]] * 8)
        with self.assertRaisesRegex(RuntimeError, 'Real tokens must end at a document boundary'):
            subject._count_routes(modules[1], (), {}, (None, valid))

    def test_legacy_integer_layer_without_staged_buffer(self):
        subject, modules = make_subject()
        subject.runtime.update_buffer = None
        subject._router_keys = {modules[0]: 1}
        subject._router_topk = {1: 2}
        subject._router_counts = {1: []}
        valid = torch.tensor([[0, 1]] * 8, dtype=torch.int64)
        valid[0, 1] = -1  # Legacy reports omissions rather than rejecting them.
        for _ in range(2):
            subject._count_routes(modules[0], (), {}, (None, valid))
        loader = Loader()
        layer = subject._router_record(loader, 1)['layers'][0]
        self.assertEqual(layer['omitted_assignments'], 2)
        self.assertNotIn('useful_tokens', layer)


if __name__ == '__main__':
    unittest.main()
