"""CPU-only mathematical contract; not evidence for real MFSDP/EP training."""
import copy
import unittest

import torch

from qwen_sft.megatron.flash_next.expert_placement_reference import ExpertPlacement, PlacementBook


class PlacementValidationTest(unittest.TestCase):
    def test_inverse_rank_ownership_and_full_tensor_round_trip(self):
        p = ExpertPlacement((3, 0, 5, 1, 4, 2), 3)
        self.assertEqual(p.physical_by_logical, (1, 3, 5, 0, 4, 2))
        self.assertEqual([p.logical_ids_for_rank(i) for i in range(3)], [(3, 0), (5, 1), (4, 2)])
        source = torch.arange(2 * 6 * 3).reshape(2, 6, 3)
        physical = p.logical_to_physical(source, expert_axis=1)
        self.assertTrue(torch.equal(p.physical_to_logical(physical, expert_axis=1), source))
        with self.assertRaises(ValueError): p.logical_ids_for_rank(3)
        with self.assertRaises(ValueError): p.logical_to_physical(source, expert_axis=0)
        with self.assertRaises(ValueError): p.logical_to_physical(source, expert_axis=True)
        with self.assertRaises(ValueError): p.logical_to_physical(torch.empty((6, 2), device='meta'))

    def test_invalid_permutations_are_rejected(self):
        for items, ep in [((0, 1, 1, 3), 2), ((0, 1, 2, 4), 2), ((0, True), 1), ((0, 1, 2), 2), ((), 1)]:
            with self.subTest(items=items, ep=ep), self.assertRaises(ValueError): ExpertPlacement(items, ep)
        with self.assertRaises(ValueError): ExpertPlacement([0, 1], 1)

    def test_book_requires_exact_order_balanced_owners_and_unique_ids(self):
        doc = {'format': 'offline_expert_placement_v1', 'experts': 4, 'ep_size': 2,
               'layers': ['trunk.0', 'mtp.0'],
               'logical_experts_by_layer_and_owner': [[[2, 0], [3, 1]], [[0, 1], [2, 3]]]}
        kwargs = {'expected_layers': ('trunk.0', 'mtp.0'), 'expected_experts': 4, 'expected_ep_size': 2}
        result = PlacementBook.from_offline_document(doc, **kwargs)
        self.assertEqual(len(result.mapping_sha256), 64)
        self.assertEqual(result, PlacementBook.from_offline_document(copy.deepcopy(doc), **kwargs))
        for modify in ('layers', 'duplicate', 'owner_size', 'bool_expert', 'topology'):
            bad = copy.deepcopy(doc)
            if modify == 'layers': bad['layers'].reverse()
            if modify == 'duplicate': bad['logical_experts_by_layer_and_owner'][0][1][0] = 0
            if modify == 'owner_size': bad['logical_experts_by_layer_and_owner'][0][0].pop()
            if modify == 'bool_expert': bad['logical_experts_by_layer_and_owner'][0][0][0] = True
            if modify == 'topology': bad['ep_size'] = 1
            with self.subTest(modify=modify), self.assertRaises(ValueError):
                PlacementBook.from_offline_document(bad, **kwargs)

    def test_rejects_non_topk_or_dense_or_nonfinite_router_results(self):
        p = ExpertPlacement((1, 0, 3, 2), 2)
        probs = torch.tensor([[0.4, 0.6, 0.0, 0.0]])
        mask = torch.tensor([[True, True, False, False]])
        pp, mm = p.route_to_physical(probs, mask, topk=2)
        self.assertTrue(torch.equal(pp, probs[:, [1, 0, 3, 2]]))
        self.assertTrue(torch.equal(mm, mask[:, [1, 0, 3, 2]]))
        with self.assertRaises(ValueError): p.route_to_physical(probs, mask, topk=3)
        with self.assertRaises(ValueError): p.route_to_physical(probs, mask.to(torch.int32), topk=2)
        bad = probs.clone(); bad[0, 3] = 1
        with self.assertRaises(ValueError): p.route_to_physical(bad, mask, topk=2)
        bad = probs.clone(); bad[0, 0] = float('nan')
        with self.assertRaises(ValueError): p.route_to_physical(bad, mask, topk=2)


def forward(x, gate, fc1, fc2, placement=None):
    logits = x @ gate.T
    top_values, top_ids = torch.topk(logits, k=10, dim=-1)
    values = torch.softmax(top_values, dim=-1)
    probs = torch.zeros_like(logits).scatter(1, top_ids, values)
    routing = torch.zeros_like(logits, dtype=torch.bool).scatter(1, top_ids, True)
    logical_route = routing.detach().clone()
    if placement is not None:
        probs, routing = placement.route_to_physical(probs, routing, topk=10)
    hidden = torch.einsum('td,edh->teh', x, fc1).tanh()
    expert_outputs = torch.einsum('teh,ehd->ted', hidden, fc2)
    return (expert_outputs * probs.unsqueeze(-1)).sum(dim=1), logical_route, logits


class PlacementMathTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8123)
        self.mapping = ExpertPlacement((13, 2, 10, 0, 14, 7, 6, 11, 15, 1, 4, 9, 3, 8, 12, 5), 8)
        self.initial = [torch.randn(16, 5, dtype=torch.float64),
                        torch.randn(16, 5, 7, dtype=torch.float64) / 3,
                        torch.randn(16, 7, 5, dtype=torch.float64) / 3]
        self.inputs = [torch.randn(4, 5, dtype=torch.float64) for _ in range(3)]
        self.targets = [torch.randn(4, 5, dtype=torch.float64) for _ in range(3)]

    def parameters(self, placement=None):
        return [torch.nn.Parameter(self.initial[0].clone()),
                torch.nn.Parameter((placement.logical_to_physical(self.initial[1]) if placement else self.initial[1]).clone()),
                torch.nn.Parameter((placement.logical_to_physical(self.initial[2]) if placement else self.initial[2]).clone())]

    def assert_param_and_adam_state(self, logical, physical, opt_a, opt_b):
        for i, (a, b) in enumerate(zip(logical, physical)):
            restore = (lambda t: self.mapping.physical_to_logical(t)) if i else (lambda t: t)
            torch.testing.assert_close(a.detach(), restore(b.detach()), rtol=1e-11, atol=1e-11)
            for key in ('exp_avg', 'exp_avg_sq'):
                torch.testing.assert_close(opt_a.state[a][key], restore(opt_b.state[b][key]), rtol=1e-11, atol=1e-11)
            self.assertEqual(opt_a.state[a]['step'].item(), opt_b.state[b]['step'].item())

    def test_aa_and_b_two_updates_preserve_logical_top10_grads_and_adam(self):
        a, aa, b = self.parameters(), self.parameters(), self.parameters(self.mapping)
        optimizers = [torch.optim.AdamW(x, lr=.002) for x in (a, aa, b)]
        for x, target in zip(self.inputs[:2], self.targets[:2]):
            outputs = []
            for params, opt, mapping in zip((a, aa, b), optimizers, (None, None, self.mapping)):
                opt.zero_grad(set_to_none=True)
                inp = x.clone().requires_grad_()
                out, route, logits = forward(inp, *params, mapping)
                loss = (out - target).square().mean()
                loss.backward()
                outputs.append((out.detach(), route, logits.detach(), inp.grad.detach().clone(),
                                [q.grad.detach().clone() for q in params]))
            for observed in (outputs[1], outputs[2]):
                torch.testing.assert_close(outputs[0][0], observed[0], rtol=1e-11, atol=1e-11)
                self.assertTrue(torch.equal(outputs[0][1], observed[1]))
                torch.testing.assert_close(outputs[0][2], observed[2], rtol=1e-11, atol=1e-11)
                torch.testing.assert_close(outputs[0][3], observed[3], rtol=1e-11, atol=1e-11)
            for i in range(3):
                expected = self.mapping.physical_to_logical(outputs[2][4][i]) if i else outputs[2][4][i]
                torch.testing.assert_close(outputs[0][4][i], expected, rtol=1e-11, atol=1e-11)
                torch.testing.assert_close(outputs[0][4][i], outputs[1][4][i], rtol=1e-11, atol=1e-11)
            for opt in optimizers: opt.step()
            self.assert_param_and_adam_state(a, b, optimizers[0], optimizers[2])
            for pa, paa in zip(a, aa):
                torch.testing.assert_close(pa, paa, rtol=0, atol=0)
                for state_key in ('step', 'exp_avg', 'exp_avg_sq'):
                    torch.testing.assert_close(optimizers[0].state[pa][state_key],
                                               optimizers[1].state[paa][state_key], rtol=0, atol=0)

        # Mathematical test of full in-memory tensors only: not a Megatron or DCP checkpoint.
        saved = copy.deepcopy(optimizers[0].state_dict())
        for index in (1, 2):
            for key in ('exp_avg', 'exp_avg_sq'):
                saved['state'][index][key] = self.mapping.logical_to_physical(saved['state'][index][key])
        resumed = [torch.nn.Parameter(a[0].detach().clone()),
                   torch.nn.Parameter(self.mapping.logical_to_physical(a[1].detach())),
                   torch.nn.Parameter(self.mapping.logical_to_physical(a[2].detach()))]
        opt_resume = torch.optim.AdamW(resumed, lr=.002); opt_resume.load_state_dict(saved)
        self.assert_param_and_adam_state(a, resumed, optimizers[0], opt_resume)
        for params, opt, mapping in ((a, optimizers[0], None), (resumed, opt_resume, self.mapping)):
            opt.zero_grad(set_to_none=True)
            out, _, _ = forward(self.inputs[2], *params, mapping)
            (out - self.targets[2]).square().mean().backward(); opt.step()
        self.assert_param_and_adam_state(a, resumed, optimizers[0], opt_resume)

    def test_permuting_logits_before_topk_can_change_tie_winners(self):
        logits = torch.zeros((1, 16), dtype=torch.float64)
        logical_ids = set(torch.topk(logits, k=10, dim=-1).indices[0].tolist())
        order = torch.tensor(self.mapping.logical_by_physical)
        slots = torch.topk(logits.index_select(1, order), k=10, dim=-1).indices[0]
        incorrectly_remapped = set(order[slots].tolist())
        self.assertNotEqual(logical_ids, incorrectly_remapped)

    def test_ties_decide_logical_topk_before_reordering(self):
        gate = torch.nn.Parameter(torch.zeros(16, 5, dtype=torch.float64))
        a = self.parameters(); b = self.parameters(self.mapping)
        out_a, route_a, _ = forward(self.inputs[0], gate, *a[1:])
        out_b, route_b, _ = forward(self.inputs[0], gate, *b[1:], self.mapping)
        self.assertTrue(torch.equal(route_a, route_b))
        torch.testing.assert_close(out_a, out_b, rtol=1e-11, atol=1e-11)


if __name__ == '__main__': unittest.main()
