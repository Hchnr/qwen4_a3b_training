import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import torch

PATH = Path(__file__).parents[1] / 'contract' / 'owner_mfsdp_tiny_compare.py'
spec = importlib.util.spec_from_file_location('owner_mfsdp_tiny_compare', PATH)
comp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comp)


def create_arm(root, arm, *, corrupt=False, partial=False, duplicate=False, mask_delta=False):
    mapping = tuple(range(16)) if arm in ('A1', 'A2') else comp.PERMUTED
    nodes = [root / arm / 'node0', root / arm / 'node1']
    for node in nodes:
        node.mkdir(parents=True)
    for rank in range(4):
        records, payload = {}, bytearray()
        owner_names = set()
        def add(key, tensor, *, dtensor=False):
            value = tensor.contiguous()
            data = value.reshape(-1).view(torch.uint8).numpy().tobytes()
            shape = list(value.shape)
            record = {'global_shape': shape, 'local_shape': shape, 'local_stride': list(value.stride()),
                      'dtype': str(value.dtype), 'requires_grad': False, 'sha256': hashlib.sha256(data).hexdigest(),
                      'offset': len(payload), 'nbytes': len(data), 'none': False}
            if dtensor:
                record.update(placements=['S(0)'], mesh_shape=[2], mesh_ranks=[rank % 2, rank % 2 + 2])
            records[key] = record
            payload.extend(data)
        for layer in comp.LAYERS:
            prefix = ('language_model.decoder.layers.' + layer.split('.')[1] if layer.startswith('trunk.')
                      else 'mtp.decoder.layers.0')
            for linear in ('linear_fc1', 'linear_fc2'):
                for slot in range(8):
                    if (rank // 2 != (slot // 4)) and not (duplicate and rank == 2 and slot == 0):
                        continue
                    logical = mapping[(rank % 2) * 8 + slot]
                    for category in comp.PARAM_CATEGORIES:
                        scalar = category.endswith('_step')
                        bad = partial and arm == 'B' and layer == comp.LAYERS[0] and linear == 'linear_fc1' and logical == 0 and category == 'step1_optimizer_master_param'
                        dtype = torch.bfloat16 if category.endswith('_weight') or category == 'init_weight' else torch.float32
                        val = float(logical + (10 if linear == 'linear_fc2' else 0)) / 16
                        if corrupt and arm == 'B' and layer == comp.LAYERS[0] and linear == 'linear_fc1' and logical == 0 and category == 'step1_weight':
                            val += 4
                        value = torch.tensor(1.0, dtype=dtype) if scalar else torch.tensor([[val] if bad else [val, val]], dtype=dtype)
                        key = category + '/module.module.' + prefix + '.mlp.experts.' + linear + '.weight' + str(slot)
                        add(key, value, dtensor=category == 'init_weight' or category.endswith('_gradient') or category.endswith('_weight'))
                        owner_names.add(key.split('/', 1)[1])
        for category in ('router', 'router_prob'):
            for layer in comp.LAYERS:
                for step in range(2):
                    add(f'{category}/{layer}/{step}', torch.tensor([[True, False]], dtype=torch.bool))
        for step in (1, 2):
            for name in [f'{i:02}' for i in range(15)] + ['numerator', 'loss_mask', 'mtp_mask']:
                value = 1.000001 if mask_delta and name == 'loss_mask' and rank == 0 else 1.0
                add(f'step{step}_output/{name}', torch.tensor([value], dtype=torch.float32))
        path = nodes[rank // 2]
        (path / f'tensors-rank-{rank}.bin').write_bytes(payload)
        (path / f'tensors-rank-{rank}.json').write_text(json.dumps({'rank': rank, 'bytes': len(payload), 'records': records}))
        report = {'rank': rank, 'ep_rank': rank % 2, 'arm': arm, 'status': 'PASS', 'routes': {str(i): 2 for i in range(49)},
                  'results': [{'step': 1, 'tokens': 16, 'loss': 1.0}, {'step': 2, 'tokens': 16, 'loss': 0.5}],
                  'mapping_sha256': comp.mapping_sha256(mapping), 'logical_by_physical': list(mapping), 'config_sha256': 'cfg',
                  'input_sha256': {'input': str(rank)}, 'frozen_engram_sha256': str(rank), 'expert_extra_state': {},
                  'optimizer_owner_names': sorted(owner_names), 'trainable_names': sorted(owner_names),
                  'rng_before_build': {'cpu': str(rank)}, 'rng_before_step1': {'cpu': str(rank)},
                  'rng_after': {'cpu': str(rank)}}
        (path / f'owner-tiny-rank-{rank}.json').write_text(json.dumps(report))
    return nodes


class TinyCompareTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.old_layers = comp.LAYERS
        comp.LAYERS = ('trunk.0', 'mtp.0')

    def tearDown(self):
        comp.LAYERS = self.old_layers
        self.tmp.cleanup()

    def test_logical_remap_and_exact_baseline(self):
        a1 = create_arm(self.root, 'A1')
        a2 = create_arm(self.root, 'A2')
        b = create_arm(self.root, 'B')
        self.assertEqual(comp.compare_pair(a1, a2, 'A1', 'A2', exact=True)['status'], 'PASS')
        self.assertEqual(comp.compare_pair(a1, b, 'A1', 'B', exact=False)['status'], 'PASS')

    def test_supervision_masks_are_exact_even_with_ab_tolerance(self):
        a = create_arm(self.root, 'A1')
        b = create_arm(self.root, 'B', mask_delta=True)
        result = comp.compare_pair(a, b, 'A1', 'B', exact=False)
        self.assertEqual(result['status'], 'FAIL')
        self.assertTrue(any('loss_mask' in failure for failure in result['first_failures']))

    def test_mismatched_logical_expert_is_detected(self):
        a = create_arm(self.root, 'A1')
        b = create_arm(self.root, 'B', corrupt=True)
        self.assertEqual(comp.compare_pair(a, b, 'A1', 'B', exact=False)['status'], 'FAIL')

    def test_partial_optimizer_state_is_not_silently_reconstructed(self):
        a = create_arm(self.root, 'A1')
        b = create_arm(self.root, 'B', partial=True)
        with self.assertRaisesRegex(ValueError, 'expert state is partial'):
            comp.compare_pair(a, b, 'A1', 'B', exact=False)

    def test_duplicate_owner_is_rejected(self):
        a = create_arm(self.root, 'A1')
        b = create_arm(self.root, 'B', duplicate=True)
        with self.assertRaisesRegex(ValueError, 'duplicate optimizer-owner'):
            comp.compare_pair(a, b, 'A1', 'B', exact=False)

    def test_rng_difference_fails_baseline(self):
        a = create_arm(self.root, 'A1')
        a2 = create_arm(self.root, 'A2')
        path = a2[0] / 'owner-tiny-rank-0.json'
        report = json.loads(path.read_text())
        report['rng_before_step1']['python'] = 'different'
        path.write_text(json.dumps(report))
        result = comp.compare_pair(a, a2, 'A1', 'A2', exact=True)
        self.assertEqual(result['status'], 'FAIL')
        self.assertTrue(any('rng_before_step1' in item for item in result['first_failures']))

    def test_missing_router_capture_is_rejected(self):
        a = create_arm(self.root, 'A1')
        a2 = create_arm(self.root, 'A2')
        path = a2[0] / 'tensors-rank-0.json'
        archive = json.loads(path.read_text())
        archive['records']['router/trunk.0/0'] = archive['records'].pop('router/trunk.0/1')
        path.write_text(json.dumps(archive))
        with self.assertRaises(ValueError):
            comp.compare_pair(a, a2, 'A1', 'A2', exact=True)

    def test_extra_state_difference_fails_baseline(self):
        a = create_arm(self.root, 'A1')
        a2 = create_arm(self.root, 'A2')
        path = a2[0] / 'owner-tiny-rank-0.json'
        report = json.loads(path.read_text())
        report['expert_extra_state'] = {'unexpected': 'state'}
        path.write_text(json.dumps(report))
        result = comp.compare_pair(a, a2, 'A1', 'A2', exact=True)
        self.assertEqual(result['status'], 'FAIL')
        self.assertTrue(any('expert_extra_state' in item for item in result['first_failures']))


if __name__ == '__main__':
    unittest.main()
