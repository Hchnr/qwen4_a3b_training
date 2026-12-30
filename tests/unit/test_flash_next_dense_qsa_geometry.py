import random

import pytest
import torch

from qwen_sft.megatron.flash_next.mfu_runtime import FlashRuntimeAudit, capture_forward, record_qsa
from tools.flash_next_dense_qsa_geometry import dense_geometry


def _expanded(valid, block):
    result = []
    for real in valid:
        positions = torch.arange(real)
        blocks = torch.arange(real // block).expand(real, -1)
        result.append(blocks.masked_fill(blocks >= ((positions + 1) // block).unsqueeze(1), -1))
    return result


def test_analytic_dense_counts_match_existing_observer(tmp_path):
    rng = random.Random(1729)
    cases = [([0, 1, 3, 4, 5, 8, 9], 4, 3), ([32, 0, 15], 4, 7), ([7, 1], 1, 2)]
    cases += [([rng.randrange(33) for _ in range(rng.randrange(1, 5))],
               rng.choice((1, 2, 4, 8)), rng.randrange(1, 9)) for _ in range(75)]
    for valid, block, chunk in cases:
        ids = _expanded(valid, block)
        for mtp in (False, True):
            audit = FlashRuntimeAudit(tmp_path, 1, rank=0, world_size=1, dp_rank=0, dp_size=1,
                                      synchronize=lambda: None, clock=iter((1., 2.)).__next__)
            audit.begin(1)
            with capture_forward(audit):
                record_qsa(object(), ids, valid, block_size=block, mtp=mtp, query_chunk=chunk,
                           query=torch.zeros((sum(valid), 1, 1)))
            audit.end()
            expected = dense_geometry(valid, block_size=block, budget_blocks=64, query_chunk=chunk, mtp=mtp)
            assert {key: audit.qsa[0][key] for key in expected} == expected


def test_dense_geometry_rejects_sparse_or_invalid_inputs():
    with pytest.raises(ValueError, match='does not cover'):
        dense_geometry([36], block_size=4, budget_blocks=8, query_chunk=2)
    for valid in ([], [-1], [True], [1.0]):
        with pytest.raises(ValueError, match='invalid'):
            dense_geometry(valid, block_size=4, budget_blocks=8, query_chunk=2)
    with pytest.raises(ValueError, match='invalid'):
        dense_geometry([1], block_size=0, budget_blocks=8, query_chunk=2)
