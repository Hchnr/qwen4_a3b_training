import unittest
from types import SimpleNamespace

import torch

from tools.experimental.flash_next_static_owner_tiny import (
    TinyNoCheckpointScope, _check_world_metadata, _check_config,
)


def module(*names):
    return SimpleNamespace(**{name: (lambda *_a, **_k: 'original') for name in names})


def guard_modules():
    return dict(training=module('save_checkpoint', 'save_checkpoint_and_time', 'load_checkpoint'),
                checkpointing=module('save_checkpoint', 'load_checkpoint'),
                dcp=module('save', 'save_state_dict', 'load', 'load_state_dict'),
                dist_checkpointing=module('save', 'load'), callbacks=module('publish_completion'))


class StaticOwnerGuardTest(unittest.TestCase):
    def test_checkpoint_scope_blocks_every_pinned_entry_and_restores(self):
        guard = TinyNoCheckpointScope(**guard_modules())
        with self.assertRaisesRegex(RuntimeError, 'not active'):
            guard.require_active()
        with guard:
            guard.require_active()
            for target, name in guard.targets:
                with self.assertRaisesRegex(RuntimeError, 'forbids checkpoint'):
                    getattr(target, name)()
            with self.assertRaisesRegex(RuntimeError, 'already active'):
                guard.__enter__()
        for target, name in guard.targets:
            self.assertEqual(getattr(target, name)(), 'original')
        with self.assertRaisesRegex(RuntimeError, 'not active'):
            guard.require_active()

    def test_missing_guard_entry_point_fails_without_partial_patch(self):
        modules = guard_modules()
        del modules['dcp'].load
        guard = TinyNoCheckpointScope(**modules)
        with self.assertRaisesRegex(RuntimeError, 'missing an entry point'):
            guard.__enter__()
        self.assertEqual(modules['training'].save_checkpoint(), 'original')

    def test_altered_guard_target_is_detected(self):
        guard = TinyNoCheckpointScope(**guard_modules())
        with guard:
            guard.targets[0][0].save_checkpoint = lambda: 'bypass'
            with self.assertRaisesRegex(RuntimeError, 'was altered'):
                guard.require_active()
        self.assertEqual(guard.targets[0][0].save_checkpoint(), 'original')

    def test_cartesian_world_metadata_and_failure_cases(self):
        records = [dict(world_rank=rank, ep_rank=rank % 2,
                        ep_members=(0, 1) if rank < 2 else (2, 3),
                        edp_members=(0, 2) if rank % 2 == 0 else (1, 3),
                        mapping='abc', shapes=(((1,), 'torch.bfloat16', 'cpu'),))
                   for rank in range(4)]
        _check_world_metadata(records)
        for key, value in [('mapping', 'bad'), ('shapes', (((2,), 'torch.bfloat16', 'cpu'),)),
                           ('ep_members', (2, 3)), ('edp_members', (0, 1)), ('ep_rank', 1)]:
            changed = [dict(row) for row in records]
            changed[0][key] = value
            with self.subTest(key=key), self.assertRaises((KeyError, ValueError)):
                _check_world_metadata(changed)

    def test_unsupported_dispatcher_and_config_are_rejected(self):
        cfg = SimpleNamespace(moe_token_dispatcher_type='alltoall', moe_megakernel_backend=None,
                              cuda_graph_impl='none', moe_expert_capacity_factor=None,
                              moe_expert_rank_capacity_factor=None, moe_token_dropping=False,
                              moe_router_padding_for_quantization=False, moe_training_matches_inference=False,
                              moe_single_grouped_weight=False, moe_single_grouped_bias=False,
                              add_bias_linear=False, moe_apply_probs_on_input=False,
                              fp8=None, fp4=None, num_moe_experts=16, expert_model_parallel_size=2,
                              moe_router_topk=10, params_dtype=torch.bfloat16)
        class Dispatcher: pass
        moe = SimpleNamespace(config=cfg, token_dispatcher=Dispatcher(),
                              fwd_execution_map=['route', 'expert_compute', 'postprocess'],
                              num_local_experts=8)
        _check_config(moe, Dispatcher)
        for name, value in [('moe_token_dispatcher_type', 'flex'), ('cuda_graph_impl', 'local'),
                            ('moe_token_dropping', True), ('fp8', 'e4m3'), ('moe_router_topk', 8),
                            ('add_bias_linear', True), ('moe_apply_probs_on_input', True)]:
            original = getattr(cfg, name)
            setattr(cfg, name, value)
            with self.subTest(name=name), self.assertRaises(ValueError):
                _check_config(moe, Dispatcher)
            setattr(cfg, name, original)
        moe._inference_token_dispatcher = object()
        with self.assertRaisesRegex(ValueError, 'inference dispatcher'):
            _check_config(moe, Dispatcher)


if __name__ == '__main__':
    unittest.main()
