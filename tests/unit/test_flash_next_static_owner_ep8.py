"""CPU tests for logical owner permutation; no performance or FSDP claim."""
import random
import unittest
from types import SimpleNamespace

import torch

from qwen_sft.megatron.flash_next.expert_placement_reference import ExpertPlacement
from qwen_sft.megatron.flash_next.memory_diagnostic import _no_checkpoint
from tools.experimental import flash_next_static_owner_ep8 as adapter


class TransferPlanTest(unittest.TestCase):
    def test_no_save_guard_rejects_inactive_or_unpatched_scope(self):
        training = SimpleNamespace(**{name: _no_checkpoint for name in ('save_checkpoint',
            'save_checkpoint_and_time', 'save_grads', 'save_activations', 'save_tokens_per_expert', 'save_dgrads',
            'load_checkpoint')})
        callback = SimpleNamespace(_no_save_research_bridge=SimpleNamespace(active=True))
        guard = adapter.ResearchNoSaveGuard(callback=callback, training=training,
            dcp=SimpleNamespace(save=_no_checkpoint, save_state_dict=_no_checkpoint,
                                load=_no_checkpoint, load_state_dict=_no_checkpoint),
            callbacks_module=SimpleNamespace(publish_completion=_no_checkpoint),
            checkpointing=SimpleNamespace(load_checkpoint=_no_checkpoint),
            dist_checkpointing=SimpleNamespace(load=_no_checkpoint))
        guard.require_active()
        callback._no_save_research_bridge.active = False
        with self.assertRaisesRegex(RuntimeError, 'not active'):
            guard.require_active()
        callback._no_save_research_bridge.active = True
        training.save_checkpoint = lambda: None
        with self.assertRaisesRegex(RuntimeError, 'not active'):
            guard.require_active()

    def test_ep8_transfer_routes_every_logical_expert_once(self):
        for seed in range(20):
            ids = list(range(512))
            random.Random(seed).shuffle(ids)
            placement = ExpertPlacement(tuple(ids), 8)
            plans = [adapter._transfer_plan(placement, rank) for rank in range(8)]
            for source in range(8):
                sends = plans[source][0]
                self.assertEqual(sorted(sum(sends, [])), list(range(source * 64, (source + 1) * 64)))
                for destination in range(8):
                    self.assertEqual(sends[destination], plans[destination][1][source])
            for destination in range(8):
                received = sum(plans[destination][1], [])
                self.assertEqual(sorted(received), sorted(placement.logical_ids_for_rank(destination)))

    def test_dispatch_permutation_preserves_top10_and_probability_gradient(self):
        class Linear(torch.nn.Module):
            def __init__(self):
                super().__init__()
                for i in range(64):
                    self.register_parameter(f'weight{i}', torch.nn.Parameter(torch.tensor([i], dtype=torch.bfloat16)))

            def get_extra_state(self):
                return torch.empty(0, dtype=torch.uint8)

        class Dispatcher:
            def dispatch_preprocess(self, hidden, routing, probs):
                return hidden, routing, probs

        cfg = SimpleNamespace(moe_token_dispatcher_type='alltoall', moe_megakernel_backend=None,
             cuda_graph_impl='none', moe_expert_capacity_factor=None, moe_expert_rank_capacity_factor=None,
             moe_token_dropping=False, moe_router_padding_for_quantization=False,
             moe_training_matches_inference=False, moe_single_grouped_weight=False,
             moe_single_grouped_bias=False, add_bias_linear=False, moe_apply_probs_on_input=False,
             fp8=None, fp4=None, num_moe_experts=512, expert_model_parallel_size=8,
             moe_router_topk=10, params_dtype=torch.bfloat16)
        dispatcher = Dispatcher()
        moe = SimpleNamespace(config=cfg, token_dispatcher=dispatcher,
            fwd_execution_map=['route', 'expert_compute', 'postprocess'], num_local_experts=64,
            experts=SimpleNamespace(linear_fc1=Linear(), linear_fc2=Linear()))
        class Guard:
            def require_active(self):
                pass
        order = list(range(512))
        random.Random(23).shuffle(order)
        placement = ExpertPlacement(tuple(order), 8)
        adapter._wrap_dispatch(moe, placement, Dispatcher, Guard())
        probs = torch.randn(4, 512, requires_grad=True)
        top = torch.topk(probs.detach(), 10, dim=1).indices
        routes = torch.zeros(4, 512, dtype=torch.bool).scatter_(1, top, True)
        _, mapped_routes, mapped_probs = dispatcher.dispatch_preprocess(torch.zeros(4, 1), routes, probs)
        self.assertTrue(torch.equal(mapped_routes, routes[:, order]))
        self.assertTrue(torch.equal(mapped_routes.sum(dim=1), torch.full((4,), 10)))
        coeff = torch.arange(512, dtype=probs.dtype).expand_as(probs)
        (mapped_probs * coeff).sum().backward()
        expected = torch.empty_like(coeff)
        expected[:, order] = coeff
        self.assertTrue(torch.equal(probs.grad, expected))


if __name__ == '__main__':
    unittest.main()
