import json
import unittest

import numpy as np

from tools.flash_next_router_window import fit_placement, read_counts, score, validate_placement


def test_fit_placement_balances_known_loads_without_changing_expert_set():
    counts = np.array([[[[100, 100, 1, 1, 1, 1, 1, 1]]]], dtype=np.int64)
    placement = fit_placement(counts, 2)
    validate_placement(placement, 1, 8, 2)
    assert np.array_equal(placement, fit_placement(counts, 2))
    assert score(counts, placement)["p50"] == 1.0
    contiguous = np.arange(8).reshape(1, 2, 4)
    assert score(counts, contiguous)["p50"] > 1.9


def _write_rank(directory, rank, steps, *, broken=False):
    with (directory / f"dp_rank_{rank:05d}.jsonl").open("w") as f:
        for step in steps:
            entry = {"layer": "trunk.0", "expert_counts": [2, 2, 2, 2],
                     "tokens": 4, "topk": 2, "expected_assignments": 8,
                     "actual_assignments": 8, "omitted_assignments": 0,
                     "invalid_token_rows": 0}
            if broken and step == 11:
                entry["omitted_assignments"] = 1
            f.write(json.dumps({"rank": rank, "iteration": step, "microbatches": 2,
                                "layers": [entry]}) + "\n")


def test_read_counts_validates_every_rank_step_and_router(tmp_path):
    nodes = [tmp_path / "node0", tmp_path / "node1"]
    for node, directory in enumerate(nodes):
        directory.mkdir()
        for local_rank in range(2):
            _write_rank(directory, node * 2 + local_rank, [10, 11])
    kwargs = dict(ep_size=2, experts=4, layers=1, microbatches=2, tokens=4, topk=2)
    counts, names, hashes = read_counts(nodes, 10, 11, **kwargs)
    assert counts.shape == (2, 2, 1, 4)
    assert counts[0, 0, 0].tolist() == [4, 4, 4, 4]
    assert names == ["trunk.0"] and len(hashes) == 4
    _write_rank(nodes[1], 3, [10, 11], broken=True)
    with unittest.TestCase().assertRaisesRegex(ValueError, "router assignment"):
        read_counts(nodes, 10, 11, **kwargs)
    _write_rank(nodes[1], 3, [10])
    with unittest.TestCase().assertRaisesRegex(ValueError, "missing router"):
        read_counts(nodes, 10, 11, **kwargs)


def test_validation_rejects_duplicate_expert_ids():
    placement = np.array([[[0, 1], [1, 3]]])
    with unittest.TestCase().assertRaisesRegex(ValueError, "permutation"):
        validate_placement(placement, layers=1, experts=4, ep_size=2)


if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    test_fit_placement_balances_known_loads_without_changing_expert_set()
    with tempfile.TemporaryDirectory() as directory:
        test_read_counts_validates_every_rank_step_and_router(Path(directory))
    test_validation_rejects_duplicate_expert_ids()
