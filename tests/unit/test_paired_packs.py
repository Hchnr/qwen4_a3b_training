from dataclasses import replace

import pytest
import torch

from qwen_sft.data.paired_packs import PairedFixedPackIterator, combine_fixed_packs
from qwen_sft.sft.collate import TokenBatch
from qwen_sft.sft.conversation import SequenceLengths


def pack(offset=0, *, logical=True):
    ids = torch.tensor([[101, 102, 0, 103, 0, 0]]) + offset
    return TokenBatch(
        input_ids=ids, labels=ids + 10, loss_mask=torch.tensor([[0, 1, 0, 1, 0, 0]], dtype=torch.float32),
        pixel_values=torch.arange(8, dtype=torch.float32).reshape(2, 4) + offset,
        image_grid_thw=torch.tensor([[1, 1, 2]]), lengths=SequenceLengths(2, 2, 1, 4),
        segment_lengths=(3, 3), logical_segment_lengths=(2, 1) if logical else (),
        position_ids=torch.arange(18).reshape(3, 1, 6) + offset,
    )


def test_pair_preserves_each_pack_and_document():
    a, b = pack(), pack(100)
    p = combine_fixed_packs(a, b)
    for name in ('input_ids', 'labels', 'loss_mask'):
        x = getattr(p, name)
        assert torch.equal(x[:, :6], getattr(a, name))
        assert torch.equal(x[:, 6:], getattr(b, name))
    assert torch.equal(p.position_ids[..., :6], a.position_ids)
    assert torch.equal(p.position_ids[..., 6:], b.position_ids)
    assert torch.equal(p.pixel_values[:2], a.pixel_values)
    assert torch.equal(p.pixel_values[2:], b.pixel_values)
    assert torch.equal(p.image_grid_thw, torch.cat([a.image_grid_thw, b.image_grid_thw]))
    assert p.segment_lengths == (3, 3, 3, 3)
    assert p.logical_segment_lengths == (2, 1, 2, 1)
    assert sum(p.segment_lengths[:2]) == 6  # no segment crosses pack boundary
    assert p.lengths == SequenceLengths(4, 4, 2, 8)
    assert p.padding_tokens == 4
    assert p.loss_mask.sum().item() == 4


@pytest.mark.parametrize('bad', [
    lambda p: replace(p, segment_lengths=(6, 1)),
    lambda p: replace(p, logical_segment_lengths=(4, 1)),
    lambda p: replace(p, input_ids=p.input_ids[:, :-1]),
    lambda p: replace(p, position_ids=None),
    lambda p: replace(p, image_grid_thw=torch.tensor([1, 1, 2])),
    lambda p: replace(p, logical_segment_lengths=()),
])
def test_pair_fails_closed_for_malformed_or_mixed_inputs(bad):
    with pytest.raises(ValueError):
        combine_fixed_packs(pack(), bad(pack(100)))


def test_iterator_consumes_two_original_slots_and_invalidates_mutation():
    a, b = pack(), pack(100)
    pair = PairedFixedPackIterator(iter([a, b, a, b, a, b, a, b]))
    first = next(pair)
    assert next(pair) is first
    a.labels[0, 0] = 999
    updated = next(pair)
    assert updated is not first
    assert updated.labels[0, 0].item() == 999
    updated.labels[0, 1] = 888
    repaired = next(pair)
    assert repaired is not updated
    assert repaired.labels[0, 1].item() == a.labels[0, 1].item()


def test_per_pack_loss_and_supervised_counts_are_separate():
    from qwen_sft.megatron.step import _paired_native_losses

    rows = torch.tensor([[1., 2., 3., 4., 10., 20., 30., 40.]], requires_grad=True)
    mask = torch.tensor([[1., 0., 1., 0., 0., 1., 1., 1.]])
    calls = []
    def native(mask_part, rows_part):
        calls.append((mask_part.shape, rows_part.shape))
        loss = (mask_part * rows_part).sum()
        count = mask_part.sum().to(torch.int32)
        return loss, count, {"lm loss": torch.stack((loss.detach(), count))}
    combined, reports = _paired_native_losses(rows, mask, native)
    assert len(reports) == 2
    assert torch.equal(reports[0], torch.tensor([4., 2.]))
    assert torch.equal(reports[1], torch.tensor([90., 3.]))
    assert all(not report.requires_grad for report in reports)
    assert calls == [(torch.Size([1, 4]), torch.Size([1, 4]))] * 2
    assert combined[1].item() == 5
    combined[0].backward()
    assert torch.equal(rows.grad, mask)
    with pytest.raises(RuntimeError):
        _paired_native_losses(rows[:, :-1], mask[:, :-1], native)


def test_pair_recipe_is_explicit_and_baseline_unchanged():
    from pathlib import Path
    from qwen_sft.config import load_run_settings

    root = Path(__file__).resolve().parents[2]
    pair = load_run_settings(root / 'configs/run/qwen35_bf16_16128_pair_fixed_pack_ffn4_probe8.toml')
    base = load_run_settings(root / 'configs/run/qwen35_bf16_16128_g32_flashqla_core19_compact_lrope_visionstack_headag_probe8.toml')
    assert pair.train.pair_fixed_packs and not base.train.pair_fixed_packs
    assert (pair.sft.sequence_length, pair.train.global_batch_size, pair.train.micro_batch_size,
            pair.gradient_accumulation(8), pair.train.decoder_retain_mlp_layers) == (16128, 32, 2, 2, 4)
    with pytest.raises(ValueError):
        replace(pair, train=replace(pair.train, pair_fixed_packs=False)).validate()
    with pytest.raises(ValueError):
        replace(pair, data=replace(pair.data, balance_fixed_packs=False)).validate()


def test_pair_performance_geometry_counts_original_packs():
    from tools.compare_performance import _geometry
    from tools.audit_fixed_longer import validated_longer_ga
    snap = {"world_size": 8, "gradient_accumulation": 2, "settings": {
        "parallel": {"tp": 1, "pp": 1, "cp": 1},
        "train": {"micro_batch_size": 2, "global_batch_size": 32, "pair_fixed_packs": True},
        "sft": {"pack_token_budget": 16128}, "data": {"mode": "fixed", "balance_fixed_packs": True},
    }}
    assert _geometry(snap) == (8, 4, 32)
    assert validated_longer_ga(16128, 2, paired=True) == 4
    invalid = {**snap, "gradient_accumulation": 4}
    with pytest.raises(ValueError):
        _geometry(invalid)
    with pytest.raises(ValueError):
        validated_longer_ga(32256, 2, paired=True)


def test_complete_pair_integrity_uses_four_pack_slots_and_two_vision_calls(tmp_path):
    import hashlib
    import json
    from tools.audit_training_run import audit_training_run

    manifest = tmp_path / 'manifest.toml'
    manifest.write_text('[dataloader_train]\ndatasets = [{path = "a", ratio = 1}]\n')
    snapshot = {'world_size': 8, 'gradient_accumulation': 2, 'settings': {
        'parallel': {'tp': 1, 'pp': 1, 'cp': 1},
        'train': {'train_iters': 1, 'micro_batch_size': 2, 'global_batch_size': 32, 'pair_fixed_packs': True},
        'sft': {'packing': True, 'fixed_length_padding': True, 'pack_token_budget': 16128,
                'max_sequence_length': 16128},
        'data': {'mode': 'fixed', 'seed': 42, 'fixed_sources': [0], 'balance_fixed_packs': True,
                 'expected_sources': 1, 'expected_ratio_sum': 1, 'manifest_toml': str(manifest),
                 'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
                 'ordered_pairs_sha256': hashlib.sha256(b'[["a",1]]').hexdigest()},
    }}
    (tmp_path / 'run_config.json').write_text(json.dumps(snapshot))
    (tmp_path / 'trace').mkdir()
    for rank in range(8):
        records = []
        for slot in range(4):
            record = {'rank': rank, 'global_id': slot, 'source': 0, 'iteration': 1, 'optimizer_step': 1,
                      'key': hashlib.sha256(f'{rank}/{slot}'.encode()).hexdigest(), 'grid': [[1, 2, 2]],
                      'camera_valid': [True], 'vision_forwards': 2, 'lr': .01, 'loss': 1., 'grad_norm': .5,
                      'state_dims': 1, 'action_rows': 1, 'action_scalars': 1, 'supervised_tokens': 1,
                      'vision_tokens': 1, 'sequence_length': 16000, 'physical_sequence_length': 16128,
                      'padding_tokens': 128, 'segment_lengths': [16000, 128], 'num_questions': 1,
                      'local_loss_tokens': 1, 'local_loss_sum': 1., 'skips': []}
            record['samples'] = [dict(record)]
            records.append(record)
        path = tmp_path/'trace'/f'dp_rank_{rank:05d}.jsonl'
        path.write_text(''.join(json.dumps(record)+'\n' for record in records))
    report = audit_training_run(tmp_path)
    assert report['gradient_accumulation'] == 2
    assert report['logical_pack_slots_per_rank'] == 4
    assert report['packs_per_model_call'] == 2
    assert report['totals']['physical_tokens'] == 32 * 16128
    assert report['totals']['nonpadding_tokens'] == 32 * 16000
    assert report['totals']['local_ce_tokens'] == 32
    first = tmp_path/'trace'/'dp_rank_00000.jsonl'
    rows = [json.loads(x) for x in first.read_text().splitlines()]
    rows[0]['vision_forwards'] = 4
    first.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    with pytest.raises(ValueError, match='vision_forwards must be 2'):
        audit_training_run(tmp_path)


def test_gpu_gate_capture_splits_and_compares_every_original_pack(tmp_path):
    from qwen_sft.megatron.paired_pack_capture import PairedPackCapture
    from tools.compare_pair_pack_capture import compare

    packs = [replace(pack(i * 100), image_grid_thw=torch.tensor([[1, 2, 2]])) for i in range(4)]
    base = PairedPackCapture(tmp_path/'base', 0, 1, False)
    pair = PairedPackCapture(tmp_path/'pair', 0, 1, True)
    for p in packs:
        base.vision_hook(None, None, (p.input_ids[:, :1].float().T, []))
        base.write(p, (p.input_ids.float(), torch.tensor(0.)))
    for first, second in zip(packs[::2], packs[1::2], strict=True):
        both = combine_fixed_packs(first, second)
        vision = torch.cat((first.input_ids[:, :1].float().T, second.input_ids[:, :1].float().T), dim=0)
        pair.vision_hook(None, None, (vision, []))
        pair.write(both, (both.input_ids.float(), torch.tensor(0.)))
    base.close(); pair.close()
    result = compare(tmp_path/'base', tmp_path/'pair', steps=1, world_size=1, atol=0., rtol=0.)
    assert result['status'] == 'PASS' and len(result['packs']) == 4
    path = tmp_path/'pair'/'pack-rank-00000'/'step-001-slot-01.pt'
    content = torch.load(path, weights_only=True)
    content['ce_rows'][0, 0] += 1
    torch.save(content, path)
    result = compare(tmp_path/'base', tmp_path/'pair', steps=1, world_size=1, atol=0., rtol=0.)
    assert result['status'] == 'MISMATCH'
    content['labels'][0, 0] += 1
    torch.save(content, path)
    with pytest.raises(ValueError, match='original inputs differ'):
        compare(tmp_path/'base', tmp_path/'pair', steps=1, world_size=1, atol=0., rtol=0.)


def test_document_isolation_gate_detects_cross_pack_leak(tmp_path):
    from qwen_sft.megatron.paired_pack_capture import PairedPackCapture
    from tools.compare_pair_isolation import compare

    packs = [replace(pack(i * 100), image_grid_thw=torch.tensor([[1, 2, 2]])) for i in range(4)]
    baseline = PairedPackCapture(tmp_path/'base', 0, 1, True)
    perturbed = PairedPackCapture(tmp_path/'isolation', 0, 1, True, perturb=True)
    for first, second in zip(packs[::2], packs[1::2], strict=True):
        both = combine_fixed_packs(first, second)
        changed = perturbed.perturb_batch(both)
        vision = torch.tensor([[42.], [43.]])
        for capture, batch in ((baseline, both), (perturbed, changed)):
            capture.vision_hook(None, None, (vision, []))
            capture.write(batch, (batch.input_ids.float(), torch.tensor(0.)))
    baseline.close(); perturbed.close()
    result = compare(tmp_path/'base', tmp_path/'isolation', world_size=1, atol=0., rtol=0.)
    assert result['status'] == 'PASS'
    path = tmp_path/'isolation'/'pack-rank-00000'/'step-001-slot-01.pt'
    content = torch.load(path, weights_only=True)
    content['ce_rows'][0, 0] += 1
    torch.save(content, path)
    assert compare(tmp_path/'base', tmp_path/'isolation', world_size=1, atol=0., rtol=0.)['status'] == 'MISMATCH'


def test_resident_vision_sync_verification_detects_early_sync(tmp_path):
    import json
    from tools.verify_pair_residency import verify
    path = tmp_path/'residency-rank-00000.jsonl'
    rows = [{'call': i+1, 'microbatches': 2, 'final': i % 2 == 1,
             'reduce_grads': [i % 2 == 1], 'reshard_after_backward': [i % 2 == 1]} for i in range(6)]
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    assert verify(tmp_path, steps=3, world_size=1, calls_per_step=2)['status'] == 'PASS'
    rows[0]['reduce_grads'] = [True]
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError, match='synchronization flags'):
        verify(tmp_path, steps=3, world_size=1, calls_per_step=2)


def test_live_residency_hook_records_actual_fsdp_group_flags(tmp_path, monkeypatch):
    import json
    import sys
    import types
    from qwen_sft.megatron.fsdp import _torch_fsdp2_delay_global_reduce

    mod = types.ModuleType('megatron.core.num_microbatches_calculator')
    mod.get_num_microbatches = lambda: 2
    monkeypatch.setitem(sys.modules, 'megatron.core.num_microbatches_calculator', mod)
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda: 0)
    monkeypatch.setenv('QWEN35_PAIR_CAPTURE', '1')
    monkeypatch.setenv('QWEN35_PARITY_DIR', str(tmp_path))
    class Unit:
        def __init__(self):
            self.group = types.SimpleNamespace(reduce_grads=True, reshard_after_backward=True)
        def set_requires_gradient_sync(self, value, *, recurse):
            self.group.reduce_grads = value
        def set_reshard_after_backward(self, value, *, recurse):
            self.group.reshard_after_backward = value
        def _get_fsdp_state(self):
            return types.SimpleNamespace(_fsdp_param_groups=[self.group])
    unit = Unit()
    model = torch.nn.Identity().train()
    _torch_fsdp2_delay_global_reduce(model, hybrid_shard=False, resident_units=[unit])
    model(torch.ones(1)); model(torch.ones(1))
    rows = [json.loads(line) for line in (tmp_path/'residency-rank-00000.jsonl').read_text().splitlines()]
    assert [(r['call'], r['final'], r['reduce_grads'], r['reshard_after_backward']) for r in rows] == [
        (1, False, [False], [False]), (2, True, [True], [True])]
