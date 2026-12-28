import json

import pytest

from tools.attention_ga4_gate.trace import execution_segments


def _trace(path):
    # Reverse data owners relative to actual execution ranks.
    for owner in range(2):
        rows = [dict(rank=owner, iteration=i, execution_rank=1-owner,
                     execution_microbatch=mb, segment_lengths=[2, 2], logical_segment_lengths=[])
                for i in (5, 6) for mb in range(2)]
        (path / f"dp_rank_{owner:05d}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))


def test_execution_layout_reconstructs_slots(tmp_path):
    _trace(tmp_path)
    assert execution_segments(tmp_path, execution_rank=0, iterations=(5, 6), ga=2, width=4, world=2) == [
        ((2, 2), ()) for _ in range(4)
    ]


def test_execution_layout_rejects_missing_slot(tmp_path):
    _trace(tmp_path)
    p = tmp_path / "dp_rank_00001.jsonl"
    lines = p.read_text().splitlines()
    p.write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(ValueError, match="exactly one pack"):
        execution_segments(tmp_path, execution_rank=0, iterations=(6,), ga=2, width=4, world=2)


def test_execution_layout_rejects_wrong_width(tmp_path):
    _trace(tmp_path)
    with pytest.raises(ValueError, match="invalid, duplicate or incomplete"):
        execution_segments(tmp_path, execution_rank=0, iterations=(5,), ga=2, width=5, world=2)
