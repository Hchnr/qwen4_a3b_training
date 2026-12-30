"""Trace comparisons must fail on data changes without printing sample details."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('perf_compare', ROOT / 'tools/flash_next_compare_perf_inputs.py')
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def _write(directory, *, change=False, missing=False):
    directory.mkdir()
    for rank in range(2):
        rows = []
        for step in range(3, 5):
            row = {key: [] for key in module.FIELDS}
            row.update(rank=rank, iteration=step, optimizer_step=step, global_id=step - 1,
                       input_ids_hash='changed' if change and rank == 1 and step == 4 else 'input',
                       labels_hash='labels', mask_hash='mask', pixels_hash='pixels',
                       samples=[{'key': 'SECRET_SAMPLE', 'index': 42}])
            if missing and rank == 0 and step == 3:
                del row['mask_hash']
            rows.append(json.dumps(row))
        (directory / f'dp_rank_{rank:05d}.jsonl').write_text('\n'.join(rows) + '\n')


def test_matching_and_different_rank_step(tmp_path):
    _write(tmp_path / 'a')
    _write(tmp_path / 'b')
    _write(tmp_path / 'c', change=True)
    left = module.read_window(tmp_path / 'a', first=3, last=4, world=2)
    assert left == module.read_window(tmp_path / 'b', first=3, last=4, world=2)
    right = module.read_window(tmp_path / 'c', first=3, last=4, world=2)
    assert [key for key in left if left[key] != right[key]] == [(1, 4, 3)]
    assert 'SECRET_SAMPLE' not in str(left)


def test_incomplete_and_missing_fields_rejected(tmp_path):
    _write(tmp_path / 'a', missing=True)
    with pytest.raises(ValueError, match='missing comparison fields'):
        module.read_window(tmp_path / 'a', first=3, last=4, world=2)
    _write(tmp_path / 'b')
    with pytest.raises(ValueError, match='incomplete'):
        module.read_window(tmp_path / 'b', first=3, last=5, world=2)


def test_four_microbatches_per_step_required(tmp_path):
    directory = tmp_path / 'ga4'
    directory.mkdir()
    row = {key: [] for key in module.FIELDS}
    row.update(rank=0, iteration=2, optimizer_step=2)
    path = directory / 'dp_rank_00000.jsonl'
    path.write_text('\n'.join(json.dumps({**row, 'global_id': i}) for i in range(4, 8)) + '\n')
    assert len(module.read_window(directory, first=2, last=2, world=1, ga=4)) == 4
    path.write_text('\n'.join(json.dumps({**row, 'global_id': i}) for i in (4, 5, 6, 6)) + '\n')
    with pytest.raises(ValueError, match='duplicate'):
        module.read_window(directory, first=2, last=2, world=1, ga=4)
