"""CPU contract for the actual c26 callback hook; not a Megatron/GPU test."""

import importlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.distributed.tensor  # import before stubbing sys.modules

from qwen_sft.megatron.flash_next.router_micro_metrics import build_record


def callback_module():
    names = ['megatron', 'megatron.core', 'megatron.core.activation_policy',
             'megatron.core.activation_policy.recompute',
             'megatron.core.activation_policy.recompute.checkpointing',
             'megatron.core.distributed', 'megatron.core.distributed.fsdp',
             'megatron.core.distributed.fsdp.mcore_fsdp_adapter', 'megatron.core.utils',
             'megatron.training', 'megatron.training.callbacks']
    stubs = {name: ModuleType(name) for name in names}
    stubs[names[4]].is_activation_recomputing = lambda: False
    stubs[names[7]].FullyShardedDataParallelV1 = type('FullyShardedDataParallelV1', (), {})
    stubs[names[8]].unwrap_model = lambda x: x
    stubs[names[10]].Callback = type('Callback', (), {})
    with patch.dict(sys.modules, stubs):
        sys.modules.pop('qwen_sft.megatron.callbacks', None)
        return importlib.import_module('qwen_sft.megatron.callbacks')


class CallbackMicroTest(unittest.TestCase):
    def setUp(self):
        self.module = callback_module()
        self.routes = torch.tensor([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1],
                                    [1, 0, 0, 1], [1, 0, 1, 0]], dtype=torch.bool)
        self.trunk = SimpleNamespace(config=SimpleNamespace(num_moe_experts=4), topk=2)
        self.mtp = SimpleNamespace(config=SimpleNamespace(num_moe_experts=4), topk=2)

    def test_opt_in_does_not_change_original_hook_result_or_route(self):
        # Real c26 hook with one packed 5-token batch: document lengths 2+1, then 2 padding.
        record = SimpleNamespace(trace={'sequence_length': 5})
        batch = SimpleNamespace(input_ids=torch.zeros((1, 5), dtype=torch.int64),
                                lengths=SimpleNamespace(physical=3), segment_lengths=(2, 1, 2))
        loader = SimpleNamespace(pending=[record], grad_accumulation=1, dp_rank=0,
                                 abort=lambda: self.fail('unexpected abort'))
        buffer = SimpleNamespace(cursor=1, batches=[batch], loader=loader)
        runtime = SimpleNamespace(update_buffer=buffer, loader=loader)
        with TemporaryDirectory() as tmp:
            records = []
            for enabled in (False, True):
                cb = self.module.ActionTrainCallback(runtime, Path(tmp), None, memory_diagnostic=True,
                                                     router_metrics_interval=1,
                                                     router_micro_metrics=enabled)
                cb._observe_routers = True
                # SimpleNamespace is unhashable, so use stable callable objects as router module keys.
                trunk = type('Router', (), {'config': self.trunk.config, 'topk': 2})()
                mtp = type('Router', (), {'config': self.mtp.config, 'topk': 2})()
                cb._router_keys = {trunk: 'trunk.0', mtp: 'mtp.0'}
                cb._router_topk = {'trunk.0': 2, 'mtp.0': 2}
                cb._router_counts = {key: [] for key in cb._router_topk}
                cb._router_micro_counts = {key: [] for key in cb._router_topk} if enabled else {}
                before = self.routes.clone()
                for router in (trunk, mtp):
                    cb._count_routes(router, (), {}, (None, self.routes))
                self.assertTrue(torch.equal(before, self.routes))
                records.append(cb._router_record(loader, 1))
                if enabled:
                    micro = build_record(iteration=1, rank=0, expected_layers=list(cb._router_topk),
                                         microbatches=1,
                                         observations=[r for key in cb._router_topk
                                                       for r in cb._router_micro_counts[key]])
                    self.assertEqual(micro['observations'][0]['nonpadding_expert_counts'], [1, 2, 2, 1])
                    # Document-final rows 1 and 2 do not contribute to MTP.
                    self.assertEqual(micro['observations'][1]['mtp_eligible_expert_counts'], [1, 1, 0, 0])
                    self.assertEqual(micro['observations'][1]['mtp_eligible_tokens'], 1)
            self.assertEqual(records[0], records[1])

    def test_scope_restrictions(self):
        with TemporaryDirectory() as tmp:
            runtime = SimpleNamespace()
            with self.assertRaisesRegex(ValueError, 'no-resume'):
                self.module.ActionTrainCallback(runtime, Path(tmp), None, router_metrics_interval=1,
                                                router_micro_metrics=True)
            with self.assertRaisesRegex(ValueError, 'no-resume'):
                self.module.ActionTrainCallback(runtime, Path(tmp), None, memory_diagnostic=True,
                                                router_metrics_interval=0, router_micro_metrics=True)
            with self.assertRaisesRegex(ValueError, 'boolean'):
                self.module.ActionTrainCallback(runtime, Path(tmp), None, router_micro_metrics=1)

    def test_real_512_top10_required_before_registering_hooks(self):
        class TopKRouter:
            config = SimpleNamespace(num_moe_experts=4, moe_pad_expert_input_to_capacity=False)
            topk = 2

        router = TopKRouter()
        model = SimpleNamespace(named_modules=lambda: [('language_model.decoder.layers.0.mlp.router', router)])
        names = ['megatron', 'megatron.core', 'megatron.core.transformer',
                 'megatron.core.transformer.moe', 'megatron.core.transformer.moe.router']
        stubs = {name: ModuleType(name) for name in names}
        stubs[names[-1]].TopKRouter = TopKRouter
        runtime = SimpleNamespace(update_buffer=object())
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, stubs):
            cb = self.module.ActionTrainCallback(runtime, Path(tmp), None, memory_diagnostic=True,
                                                 router_metrics_interval=1, router_micro_metrics=True)
            with self.assertRaisesRegex(RuntimeError, '512-expert Top-10'):
                cb._register_router_observers(model, rank=0, expected=0)

    def test_step_end_writes_only_aggregate_counts_to_private_file(self):
        class Record:
            trace = {'sequence_length': 5}

            def to_record(self):
                return {'sequence_length': 5}

        record = Record()
        batch = SimpleNamespace(input_ids=torch.tensor([[41, 42, 43, 0, 0]]),
                                lengths=SimpleNamespace(physical=3), segment_lengths=(2, 1, 2))
        loader = SimpleNamespace(pending=[record], grad_accumulation=1, dp_rank=0,
                                 abort=lambda: self.fail('unexpected abort'),
                                 commit_update=lambda iteration: [record])
        buffer = SimpleNamespace(cursor=1, accumulation=1, batches=[batch], loader=loader,
                                 global_counts=object(), finish_update=lambda: None)
        runtime = SimpleNamespace(update_buffer=buffer, loader=loader)
        context = SimpleNamespace(skipped_iter=False, loss_dict={'lm loss': torch.tensor(1.0)},
                                  grad_norm=torch.tensor(0.5), train_state=SimpleNamespace(iteration=0),
                                  optimizer=SimpleNamespace(param_groups=[{'lr': 0.001}]))
        with TemporaryDirectory() as tmp:
            cb = self.module.ActionTrainCallback(runtime, Path(tmp), None, memory_diagnostic=True,
                                                 router_metrics_interval=1, router_micro_metrics=True)
            cb.trace = Path(tmp) / 'trace.jsonl'
            cb.router_trace = Path(tmp) / 'router.jsonl'
            cb.router_micro_trace = Path(tmp) / 'micro.jsonl'
            cb.router_micro_trace.touch(mode=0o600)
            cb.learning_rate = 0.001
            cb._observe_routers = True
            trunk = type('Router', (), {'config': self.trunk.config, 'topk': 2})()
            mtp = type('Router', (), {'config': self.mtp.config, 'topk': 2})()
            cb._router_keys = {trunk: 'trunk.0', mtp: 'mtp.0'}
            cb._router_topk = {'trunk.0': 2, 'mtp.0': 2}
            cb._router_counts = {key: [] for key in cb._router_topk}
            cb._router_micro_counts = {key: [] for key in cb._router_topk}
            for router in (trunk, mtp):
                cb._count_routes(router, (), {}, (None, self.routes))
            with patch.object(self.module.dist, 'get_rank', return_value=0):
                cb.on_train_step_end(context)
            import json
            micro = json.loads(cb.router_micro_trace.read_text())
            self.assertEqual(micro['world_rank'], 0)
            self.assertEqual(micro['observations'][1]['mtp_eligible_tokens'], 1)
            # Neither the raw token IDs nor the per-token routing map is emitted.
            self.assertNotIn('input_ids', micro)
            self.assertNotIn('routing_map', micro)
            self.assertEqual(cb.router_micro_trace.stat().st_mode & 0o777, 0o600)
            self.assertEqual(cb._router_micro_counts, {})

    def test_four_microbatch_slots_and_autograd_unchanged(self):
        class Router(torch.nn.Module):
            config = SimpleNamespace(num_moe_experts=4)
            topk = 2

            def forward(self, x):
                probs = x.softmax(dim=-1)
                selected = probs.topk(self.topk, dim=-1).indices
                routing = torch.zeros_like(probs, dtype=torch.bool).scatter_(1, selected, True)
                return probs * routing, routing

        batches = [SimpleNamespace(input_ids=torch.zeros((1, 5), dtype=torch.int64),
                                   lengths=SimpleNamespace(physical=3), segment_lengths=(2, 1, 2))
                   for _ in range(4)]
        loader = SimpleNamespace(pending=[SimpleNamespace(trace={'sequence_length': 5}) for _ in batches],
                                 grad_accumulation=4, dp_rank=0,
                                 abort=lambda: self.fail('unexpected abort'))
        buffer = SimpleNamespace(cursor=0, batches=batches, loader=loader)
        runtime = SimpleNamespace(update_buffer=buffer, loader=loader)
        values = torch.arange(20, dtype=torch.float32).reshape(5, 4) / 10
        gradients, outputs = [], []
        with TemporaryDirectory() as tmp:
            for enabled in (False, True):
                router = Router()
                cb = self.module.ActionTrainCallback(runtime, Path(tmp), None, memory_diagnostic=True,
                                                     router_metrics_interval=1, router_micro_metrics=enabled)
                cb._observe_routers = True
                cb._router_keys = {router: 'trunk.0'}
                cb._router_topk = {'trunk.0': 2}
                cb._router_counts = {'trunk.0': []}
                cb._router_micro_counts = {'trunk.0': []} if enabled else {}
                hook = router.register_forward_hook(cb._count_routes, with_kwargs=True)
                per_output, per_grad = [], []
                for slot in range(4):
                    buffer.cursor = slot + 1
                    x = (values + slot * 0.07).clone().requires_grad_()
                    out, _ = router(x)
                    (out * torch.arange(1, 5, dtype=torch.float32)).sum().backward()
                    per_output.append(out.detach().clone())
                    per_grad.append(x.grad.clone())
                hook.remove()
                outputs.append(per_output)
                gradients.append(per_grad)
                if enabled:
                    micro = build_record(iteration=1, rank=0, expected_layers=['trunk.0'], microbatches=4,
                                         observations=cb._router_micro_counts['trunk.0'])
                    self.assertEqual([row['microbatch'] for row in micro['observations']], [0, 1, 2, 3])
                    for row in micro['observations']:
                        self.assertEqual(sum(row['physical_expert_counts']), 10)
                        self.assertEqual(sum(row['nonpadding_expert_counts']), 6)
                        self.assertEqual(row['invalid_token_rows'], 0)
            for a, b in zip(outputs[0], outputs[1], strict=True):
                self.assertTrue(torch.equal(a, b))
            for a, b in zip(gradients[0], gradients[1], strict=True):
                self.assertTrue(torch.equal(a, b))


if __name__ == '__main__':
    unittest.main()
