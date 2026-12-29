"""CPU checks for data slicing/comparison in the real-weights GPU diagnostic."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest
import torch


def _load_gate(monkeypatch):
    root = Path(__file__).resolve().parents[2] / "tools" / "vision_group_recompute_gate"
    monkeypatch.syspath_prepend(str(root))
    spec = importlib.util.spec_from_file_location("vision_group_gate", root / "gate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_real_image_layouts_preserve_full_frames_and_order(monkeypatch):
    gate = _load_gate(monkeypatch)
    pixels = torch.arange(12 * 3, dtype=torch.float32).reshape(12, 3)
    grid = torch.tensor([[1, 2, 2], [1, 2, 4]], dtype=torch.int64)
    a, b, ab, ba = gate._extract_images(pixels, grid)
    assert torch.equal(a[0], pixels[:4]) and torch.equal(b[0], pixels[4:])
    assert torch.equal(ab[0], pixels) and torch.equal(ab[1], grid)
    assert torch.equal(ba[0], torch.cat((pixels[4:], pixels[:4])))
    assert torch.equal(ba[1], grid.flip(0))
    with pytest.raises(ValueError, match="cover"):
        gate._extract_images(pixels, torch.tensor([[1, 2, 2], [1, 2, 2]]))
    with pytest.raises(ValueError, match="nonpositive"):
        gate._extract_images(pixels, torch.tensor([[1, 0, 2]]))


def test_full_pack_mode_keeps_all_18_frames_for_each_layout(monkeypatch):
    gate = _load_gate(monkeypatch)
    grid = torch.tensor([[1, 28, 34], [1, 32, 30], [1, 24, 42]] * 6)
    pixels = torch.arange(17520, dtype=torch.float32).reshape(-1, 1)
    full, rotated1, rotated2, reversed_order = gate._extract_images(pixels, grid, 'full')
    assert torch.equal(full[0], pixels) and torch.equal(full[1], grid)
    for data, geometry in (full, rotated1, rotated2, reversed_order):
        assert data.shape == pixels.shape and geometry.shape == grid.shape
        assert torch.equal(data.sort(dim=0).values, pixels)
    with pytest.raises(ValueError, match="18-image"):
        gate._extract_images(pixels[:1912], grid[:2], 'full')


def test_comparison_reports_finite_error_and_fails_closed(monkeypatch):
    gate = _load_gate(monkeypatch)
    base = torch.tensor([1.0, 2.0])
    assert gate._compare(base, base)["within_1p5pct_plus_1e-8_rms"]
    changed = gate._compare(base, base + 1)
    assert not changed["within_1p5pct_plus_1e-8_rms"]
    assert changed["max_abs"] == changed["p99_abs"] == 1
    assert changed["max_relative_floor_1e-8"] == 1
    assert not gate._tensors_have_nonfinite([base])
    assert gate._tensors_have_nonfinite([base, torch.tensor([float('inf')])])
    nonfinite = gate._compare(base, torch.tensor([float("nan"), 1.0]))
    assert nonfinite["candidate_nonfinite"] == 1 and not nonfinite["within_1p5pct_plus_1e-8_rms"]
    with pytest.raises(ValueError, match="shape or dtype"):
        gate._compare(base, base.double())


def test_prior_requires_both_exit_codes_and_same_verified_rank_results(tmp_path):
    path = Path(__file__).resolve().parents[2] / "tools" / "vision_group_recompute_gate" / "prior.py"
    spec = importlib.util.spec_from_file_location("vision_group_prior", path)
    prior = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    (tmp_path / 'gate').mkdir()
    (tmp_path / 'exit').write_bytes(b'0\n')
    (tmp_path / 'train.exit').write_bytes(b'0\n')
    template = {'status':'PASS_LOCAL','world':2,'layers':3,'layout':'small','ga':4,
                'static_compile':True,'pixel_grads':False,'archive_sha256':'archive','fixture_sha256':'fixture'}
    for rank in range(2):
        (tmp_path / 'gate' / f'rank-{rank}.json').write_text(json.dumps({**template,'rank':rank}))
    prior.validate_prior(tmp_path, 'archive', 'fixture', 'small')
    for name in ('exit', 'train.exit'):
        (tmp_path / name).write_bytes(b'1\n')
        with pytest.raises(ValueError, match='did not exit cleanly'):
            prior.validate_prior(tmp_path, 'archive', 'fixture', 'small')
        (tmp_path / name).write_bytes(b'0\n')
    (tmp_path / 'exit').write_bytes(b'0')
    with pytest.raises(ValueError, match='did not exit cleanly'):
        prior.validate_prior(tmp_path, 'archive', 'fixture', 'small')
    (tmp_path / 'exit').write_bytes(b'0\n')
    with pytest.raises(ValueError, match='evidence does not match'):
        prior.validate_prior(tmp_path, 'wrong-sha', 'fixture', 'small')
    rank1 = tmp_path / 'gate' / 'rank-1.json'
    rank1.write_text(json.dumps({**template,'rank':1,'status':'FAIL_CANDIDATE'}))
    with pytest.raises(ValueError, match='rank 1'):
        prior.validate_prior(tmp_path, 'archive', 'fixture', 'small')
    rank1.write_text(json.dumps({**template,'rank':1,'status':'INCONCLUSIVE_DIAGNOSTIC'}))
    with pytest.raises(ValueError, match='rank 1'):
        prior.validate_prior(tmp_path, 'archive', 'fixture', 'small')


def test_nondecoder_checkpoint_loader_reads_and_covers_real_dcp_extents(tmp_path, monkeypatch):
    gate = _load_gate(monkeypatch)
    import weights
    from torch.distributed.checkpoint import save
    source = {'vision_model.patch_embed.proj.weight': torch.arange(12, dtype=torch.bfloat16).reshape(3, 4),
              'vision_model.pos_embed.weight': torch.arange(8, dtype=torch.bfloat16).reshape(2, 4),
              'vision_model.decoder.layers.some.weight': torch.ones(3, 4),
              'language_model.weight': torch.zeros(4)}
    save(source, checkpoint_id=tmp_path)
    loaded = weights.load_other_weights(tmp_path)
    assert set(loaded) == {'patch_embed.proj.weight', 'pos_embed.weight'}
    for name, value in loaded.items():
        assert torch.equal(value, source['vision_model.' + name])


def test_multiseed_diagnostic_runs_all_lanes_despite_failed_baseline(tmp_path, monkeypatch):
    from types import SimpleNamespace
    gate = _load_gate(monkeypatch)
    calls = []
    def fake_run(rank, provider, weights, other_weights, images, group, updates,
                 static_compile, pixel_grads, seed, expected_initial=None, expected_rng=None):
        index = len(calls) % 4
        calls.append((seed, group))
        initial = f'initial-{seed}'
        assert expected_initial in (None, initial)
        return {'0/grad/tensor': torch.tensor([1.0 + (0, 0.03, 0.01, 0.02)[index]])}, {'rng': 1}, initial, []
    monkeypatch.setattr(gate, '_run', fake_run)
    monkeypatch.setattr(gate, '_distributed_any', lambda value: value)
    args = SimpleNamespace(scratch=tmp_path, seeds=(143, 144, 145), updates=3,
                           static_compile=True, pixel_grads=False, layers=3,
                           layout='small', fixture_sha256='fixture')
    gate._diagnostic(args, 0, None, [], {}, None)
    assert calls == [(seed, group) for seed in args.seeds for group in (1, 1, 3, 3)]
    for seed in args.seeds:
        result = json.loads((tmp_path / f'rank-0-seed-{seed}.json').read_text())
        assert result['status'] == 'INCONCLUSIVE_DIAGNOSTIC'
        assert result['lane_order'] == list('ABCD')
        assert not result['baseline_within_preregistered_limit']
        assert set(result['comparisons']) == {'B/A', 'C/A', 'D/A', 'D/B', 'D/C'}


def test_multiseed_diagnostic_stops_immediately_on_nonfinite(tmp_path, monkeypatch):
    from types import SimpleNamespace
    gate = _load_gate(monkeypatch)
    calls = []
    def fake_run(rank, provider, weights, other_weights, images, group, updates,
                 static_compile, pixel_grads, seed, expected_initial=None, expected_rng=None):
        calls.append(group)
        value = 1.0 if len(calls) == 1 else float('nan')
        return {'0/grad/tensor': torch.tensor([value])}, {'rng': 1}, 'initial', []
    monkeypatch.setattr(gate, '_run', fake_run)
    monkeypatch.setattr(gate, '_distributed_any', lambda value: value)
    args = SimpleNamespace(scratch=tmp_path, seeds=(143, 144, 145), updates=3,
                           static_compile=True, pixel_grads=False, layers=3,
                           layout='small', fixture_sha256='fixture')
    with pytest.raises(RuntimeError, match='nonfinite lane'):
        gate._diagnostic(args, 0, None, [], {}, None)
    assert calls == [1, 1]
    result = json.loads((tmp_path / 'rank-0-seed-143.json').read_text())
    assert result['status'] == 'HARD_ERROR_NONFINITE_LANE'
    assert result['failed_lane'] == 'B'
    assert result['lane_order'] == ['A', 'B']


def test_multiseed_diagnostic_stops_on_rng_mismatch(tmp_path, monkeypatch):
    from types import SimpleNamespace
    gate = _load_gate(monkeypatch)
    calls = []
    def fake_run(rank, provider, weights, other_weights, images, group, updates,
                 static_compile, pixel_grads, seed, expected_initial=None, expected_rng=None):
        calls.append(group)
        return {'0/grad/tensor': torch.tensor([1.0])}, {'rng': len(calls) == 1}, 'initial', []
    monkeypatch.setattr(gate, '_run', fake_run)
    monkeypatch.setattr(gate, '_distributed_any', lambda value: value)
    args = SimpleNamespace(scratch=tmp_path, seeds=(143, 144, 145), updates=3,
                           static_compile=True, pixel_grads=False, layers=3,
                           layout='small', fixture_sha256='fixture')
    with pytest.raises(RuntimeError, match='RNG mismatch'):
        gate._diagnostic(args, 0, None, [], {}, None)
    assert calls == [1, 1]
    result = json.loads((tmp_path / 'rank-0-seed-143.json').read_text())
    assert result['status'] == 'HARD_ERROR_RNG_MISMATCH'
    assert result['failed_lane'] == 'B'
    assert set(result['rng']) == {'A', 'B'}


def test_per_microbatch_rng_detects_mismatch_and_records_coordinate(monkeypatch):
    gate = _load_gate(monkeypatch)
    monkeypatch.setattr(gate, '_distributed_any', lambda value: value)
    reference = {'0/0/forward/0/before': 'f0', '0/0/replay/0/after': 'r0',
                 '0/0/future_samples': 'p0', '0/1/forward': 'next'}
    gate._verify_microbatch_rng(dict(reference), reference, 0, 0)
    observed = dict(reference, **{'0/0/future_samples': 'different'})
    with pytest.raises(gate.RNGMismatch) as error:
        gate._verify_microbatch_rng(observed, reference, 0, 0)
    assert (error.value.update, error.value.slot) == (0, 0)
    assert error.value.reference['0/0/future_samples'] == 'p0'
    assert error.value.observed['0/0/future_samples'] == 'different'
    assert '0/1/forward' not in error.value.reference


def test_diagnostic_records_baseline_inconclusive_for_microbatch_rng_mismatch(tmp_path, monkeypatch):
    from types import SimpleNamespace
    gate = _load_gate(monkeypatch)
    calls = []
    def fake_run(rank, provider, weights, other_weights, images, group, updates,
                 static_compile, pixel_grads, seed, expected_initial=None, expected_rng=None):
        calls.append(group)
        if len(calls) == 2:
            assert expected_rng == {'0/0/forward': 'a'}
            raise gate.RNGMismatch(0, 0, {'0/0/forward': 'a'}, {'0/0/forward': 'b'})
        return {'0/grad/tensor': torch.tensor([1.0])}, {'0/0/forward': 'a'}, 'initial', []
    monkeypatch.setattr(gate, '_run', fake_run)
    monkeypatch.setattr(gate, '_distributed_any', lambda value: value)
    args = SimpleNamespace(scratch=tmp_path, seeds=(143, 144, 145), updates=3,
                           static_compile=True, pixel_grads=False, layers=3,
                           layout='small', fixture_sha256='fixture')
    with pytest.raises(gate.RNGMismatch):
        gate._diagnostic(args, 0, None, [], {}, None)
    assert calls == [1, 1]
    result = json.loads((tmp_path / 'rank-0-seed-143.json').read_text())
    assert result['status'] == 'INCONCLUSIVE_BASELINE_RNG'
    assert (result['update'], result['slot']) == (0, 0)
    assert result['reference']['0/0/forward'] == 'a'
    assert result['observed']['0/0/forward'] == 'b'


def test_summary_reconstructs_global_l2_from_per_tensor_aligned_metrics():
    root = Path(__file__).resolve().parents[2] / 'tools' / 'vision_group_recompute_gate'
    spec = importlib.util.spec_from_file_location('vision_group_summary', root / 'summarize_diagnostic.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def metric(ref_norm, rel):
        return {'reference_l2': ref_norm, 'relative_l2': rel,
                'reference_nonfinite': 0, 'candidate_nonfinite': 0,
                'within_1p5pct_plus_1e-8_rms': False}
    ref = {'a': metric(3, .1), 'b': metric(4, .2)}
    trial = {'a': metric(3, .2), 'b': metric(4, .1)}
    result = module.summarize_group(ref, trial, ['a', 'b'])
    assert result['whole_relative_l2'] == pytest.approx((.6**2 + .4**2)**.5 / 5)
    assert result['tensor_delta_relative_l2_vs_BA']['p50'] == pytest.approx(0)
    assert result['tensor_delta_positive'] == 1
