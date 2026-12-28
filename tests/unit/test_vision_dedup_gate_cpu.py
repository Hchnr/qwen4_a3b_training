"""CPU contracts for the opt-in two-rank validation runner."""
import sys
from pathlib import Path
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/vision_dedup_gate'))
from fixture import arrangement, cumulative_frames, file_sha, load_fixture, GRIDS
from gate import compare


def test_three_grid_orders_and_changed_full_shape():
    images = [torch.full((t*h*w, 1), float(i)) for i,(t,h,w) in enumerate(GRIDS)]
    cases = [arrangement(images, i) for i in range(4)]
    assert [tuple(map(tuple, x[1][:3].tolist())) for x in cases] == [
        (GRIDS[0],GRIDS[1],GRIDS[2]), (GRIDS[1],GRIDS[2],GRIDS[0]),
        (GRIDS[2],GRIDS[0],GRIDS[1]), (GRIDS[0],GRIDS[1],GRIDS[2])]
    assert [x[0].shape[0] for x in cases] == [17520, 17520, 17520, 20440]
    assert [cumulative_frames(x[1][:3]) for x in cases] == [
        [0,952,1912,2920], [0,960,1968,2920], [0,1008,1960,2920], [0,952,1912,2920]]


def test_fixture_sha_rejected_before_deserialization(tmp_path):
    path=tmp_path/'invalid.pt'; path.write_bytes(b'not a torch file')
    assert len(file_sha(path)) == 64
    with pytest.raises(ValueError, match='SHA256'):
        load_fixture(path)


def test_numerical_gate_records_tails_and_rejects_large_error(tmp_path):
    with (tmp_path/'audit.jsonl').open('w') as log:
        compare('same', torch.ones(4), torch.ones(4), log)
        with pytest.raises(AssertionError, match='relative L2'):
            compare('bad', torch.zeros(4), torch.ones(4), log)
    contents = (tmp_path/'audit.jsonl').read_text()
    assert 'p99_abs' in contents and 'p99_rel_floor1e-8' in contents
