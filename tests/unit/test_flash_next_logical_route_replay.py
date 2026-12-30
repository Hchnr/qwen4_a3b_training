"""CPU-only contracts for isolated logical Top-K record/replay fixtures."""
from dataclasses import replace
from enum import Enum
import importlib.util
from pathlib import Path
import sys
import unittest

import torch


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    'flash_next_logical_route_replay', ROOT / 'tools/experimental/flash_next_logical_route_replay.py')
replay = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = replay
spec.loader.exec_module(replay)


class FakeAction(Enum):
    RECORD = 'record'
    REPLAY_FORWARD = 'replay_forward'
    REPLAY_BACKWARD = 'replay_backward'


class FakeRouterReplay:
    """Subset of the pinned RouterReplay public behavior, without CUDA."""
    global_router_replay_instances = []

    def __init__(self, is_mtp_layer=False):
        self.is_mtp_layer = is_mtp_layer
        self.action = None
        self.target_topk_idx = None
        self.recorded_topk_idx = None
        self.global_router_replay_instances.append(self)

    def set_router_replay_action(self, action):
        self.action = action

    def set_target_indices(self, indices):
        self.target_topk_idx = indices

    def get_recorded_indices(self):
        return self.recorded_topk_idx

    def get_replay_topk(self, scores, topk, num_groups=None, group_topk=None,
                        default_compute_topk=None):
        if self.action == FakeAction.RECORD:
            values, indices = default_compute_topk(scores, topk, num_groups=num_groups, group_topk=group_topk)
            self.recorded_topk_idx = indices
            return values, indices
        if self.action == FakeAction.REPLAY_FORWARD:
            indices = self.target_topk_idx.to(scores.device)
            return scores.gather(1, indices), indices
        return default_compute_topk(scores, topk, num_groups=num_groups, group_topk=group_topk)


def actual_topk(scores, k, num_groups=None, group_topk=None):
    if num_groups is not None or group_topk is not None:
        raise AssertionError('unexpected group routing')
    return torch.topk(scores, k=k, dim=-1)


class LogicalRouteReplayContract(unittest.TestCase):
    def setUp(self):
        FakeRouterReplay.global_router_replay_instances.clear()
        self.sentinel = FakeRouterReplay()
        self.scores = (torch.arange(48, dtype=torch.float32).reshape(3, 16) / 16).requires_grad_()

    def tearDown(self):
        self.assertEqual(FakeRouterReplay.global_router_replay_instances, [self.sentinel])
        FakeRouterReplay.global_router_replay_instances.clear()

    def capture(self, scores=None, compute_topk=actual_topk, k=10):
        return replay.capture_real_topk(self.scores if scores is None else scores, k=k,
                                        compute_topk=compute_topk, replay_class=FakeRouterReplay,
                                        action_enum=FakeAction)

    def replay(self, scores, fixture, *, require_anchor_scores=False):
        return replay.replay_topk(scores, fixture, replay_class=FakeRouterReplay,
                                  action_enum=FakeAction, require_anchor_scores=require_anchor_scores)

    def test_native_record_replay_values_and_score_gradients_exact(self):
        natural = self.scores.detach().clone().requires_grad_()
        recorded = self.scores.detach().clone().requires_grad_()
        replayed = self.scores.detach().clone().requires_grad_()
        weights = torch.arange(1, 11, dtype=torch.float32).expand(3, 10)
        baseline = actual_topk(natural, 10)
        live, fixture = self.capture(recorded)
        routed, indices = self.replay(replayed, fixture, require_anchor_scores=True)
        self.assertIsInstance(fixture, replay.LogicalRouteFixture)
        self.assertEqual(tuple(fixture.shape), (3, 16))
        self.assertEqual(fixture.k, 10)
        self.assertEqual(len(fixture.scores_sha256), 64)
        self.assertEqual(len(fixture.sha256), 64)
        self.assertTrue(torch.equal(baseline.indices, fixture.indices))
        self.assertTrue(torch.equal(baseline.indices, indices))
        self.assertTrue(torch.equal(baseline.values, fixture.selected_scores))
        self.assertTrue(torch.equal(baseline.values, live))
        self.assertTrue(torch.equal(baseline.values, routed))
        for values in (baseline.values, live, routed):
            (values * weights).sum().backward()
        self.assertTrue(torch.equal(natural.grad, recorded.grad))
        self.assertTrue(torch.equal(natural.grad, replayed.grad))

    def test_fixture_is_detached_copy_and_changed_scores_replay_correctly(self):
        _, fixture = self.capture()
        original_indices = fixture.indices.clone()
        original_selected = fixture.selected_scores.clone()
        with torch.no_grad():
            self.scores.add_(100)
        self.assertTrue(torch.equal(fixture.indices, original_indices))
        self.assertTrue(torch.equal(fixture.selected_scores, original_selected))
        current = torch.flip(self.scores.detach(), dims=[1]).requires_grad_()
        live, indices = self.replay(current, fixture)
        self.assertTrue(torch.equal(indices, original_indices))
        self.assertTrue(torch.equal(live, current.gather(1, original_indices)))
        live.sum().backward()
        self.assertIsNotNone(current.grad)
        self.assertEqual(int(torch.count_nonzero(current.grad)), 30)
        with self.assertRaises((ValueError, RuntimeError)):
            self.replay(current, fixture, require_anchor_scores=True)

    def test_invalid_input_shape_dtype_nonfinite_and_k_rejected(self):
        for scores, k in ((torch.ones(16), 10), (torch.ones(3, 16, dtype=torch.int64), 10),
                          (torch.full((3, 16), float('nan')), 10),
                          (torch.ones(3, 16), 0), (torch.ones(3, 16), 17)):
            with self.subTest(shape=scores.shape, k=k), self.assertRaises((ValueError, TypeError, RuntimeError)):
                self.capture(scores, k=k)

    def test_callback_must_return_valid_ordered_true_topk(self):
        def invalid(kind):
            def callback(scores, k, **_kwargs):
                values, indices = actual_topk(scores, k)
                values, indices = values.clone(), indices.clone()
                if kind == 'duplicate': indices[:, 1] = indices[:, 0]
                if kind == 'negative': indices[0, 0] = -1
                if kind == 'large': indices[0, 0] = scores.shape[1]
                if kind == 'shape': return values[:, :-1], indices[:, :-1]
                if kind == 'dtype': indices = indices.to(torch.float32)
                if kind == 'nan': values[0, 0] = float('nan')
                if kind == 'wrong_values': values[0, 0] += 100
                if kind == 'not_topk':
                    indices[0, 0] = 0
                    values[0, 0] = scores[0, 0]
                return values, indices
            return callback
        for kind in ('duplicate', 'negative', 'large', 'shape', 'dtype', 'nan', 'wrong_values', 'not_topk'):
            with self.subTest(kind=kind), self.assertRaises((ValueError, TypeError, RuntimeError, IndexError)):
                self.capture(compute_topk=invalid(kind))

    def test_equal_score_topk_boundary_is_valid_with_recorded_order(self):
        scores = torch.tensor([[1.0] * 11 + [0.0] * 5], requires_grad=True)
        def valid_tied_choice(values, k, **_kwargs):
            indices = torch.arange(k - 1, -1, -1, dtype=torch.long).reshape(1, k)
            return values.gather(1, indices), indices
        recorded, fixture = self.capture(scores, compute_topk=valid_tied_choice)
        self.assertTrue(torch.equal(fixture.indices, torch.arange(9, -1, -1).reshape(1, 10)))
        replayed, indices = self.replay(scores, fixture, require_anchor_scores=True)
        self.assertTrue(torch.equal(recorded, replayed))
        self.assertTrue(torch.equal(indices, fixture.indices))

    def test_fixture_tampering_and_bad_replay_input_rejected(self):
        _, fixture = self.capture()
        tampered = (replace(fixture, k=9), replace(fixture, shape=(3, 15)),
                    replace(fixture, sha256='0' * 64), replace(fixture, scores_sha256='0' * 64))
        for changed in tampered:
            with self.subTest(changed=changed.k), self.assertRaises((ValueError, TypeError, RuntimeError)):
                self.replay(self.scores, changed)
        fixture.indices[0, 0] = fixture.indices[0, 1]
        with self.assertRaises((ValueError, TypeError, RuntimeError)):
            self.replay(self.scores, fixture)
        _, fixture = self.capture()
        fixture.selected_scores[0, 0] = float('nan')
        with self.assertRaises((ValueError, TypeError, RuntimeError)):
            self.replay(self.scores, fixture)
        _, fixture = self.capture()
        with self.assertRaises((ValueError, TypeError, RuntimeError)):
            self.replay(torch.ones(3, 15), fixture)
        invalid = self.scores.detach().clone(); invalid[0, 0] = float('nan')
        with self.assertRaises((ValueError, TypeError, RuntimeError)):
            self.replay(invalid, fixture)

    def test_existing_replay_instance_survives_capture_exception(self):
        def fail(*_args, **_kwargs):
            raise RuntimeError('injected topk failure')
        with self.assertRaises(RuntimeError):
            self.capture(compute_topk=fail)


if __name__ == '__main__':
    unittest.main()
