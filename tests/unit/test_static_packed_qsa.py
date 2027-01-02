"""Qwen4's four-token block selection is independent of physical pack offsets."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from qwen_sft.config import load_run_settings
from qwen_sft.megatron import static_qsa


def test_static_qsa_keeps_causality_tail_bits_and_document_isolation():
    # Cross word and byte boundaries, including a document starting off a 4-token boundary.
    lengths = [37, 58, 33]
    doc = torch.repeat_interleave(torch.arange(len(lengths), dtype=torch.int32), torch.tensor(lengths))
    pos = torch.cat([torch.arange(n, dtype=torch.int32) for n in lengths])
    bits = torch.zeros(sum(lengths), 4, dtype=torch.uint8)
    expected = torch.zeros(sum(lengths), sum(lengths), dtype=torch.bool)
    start = 0
    for n in lengths:
        for p in range(n):
            # Only every third full block is selected, plus the causal partial tail.
            full, tail = divmod(p + 1, 4)
            for block in range(p % 3, full, 3):
                bits[start + p, block // 8] |= 1 << (block % 8)
                first = start + 4 * block
                expected[start + p, first:first + 4] = True
            expected[start + p, start + p + 1 - tail:start + p + 1] = True
        start += n
    idx = torch.arange(sum(lengths), dtype=torch.int32)
    actual = static_qsa._mask(doc, pos, bits)(0, 0, idx[:, None], idx[None, :])
    assert torch.equal(actual, expected)


def test_varying_document_lengths_reuse_the_fixed_physical_bitset(monkeypatch):
    length = 128
    observed = []
    q = torch.empty(length, 16, 256, dtype=torch.bfloat16)
    k = torch.empty(length, 2, 256, dtype=torch.bfloat16)

    def inspect_mask(doc, pos, bits):
        observed.append(bits)
        return object()

    def mock_flex(q, k, v, **kwargs):
        assert kwargs["enable_gqa"] and kwargs["scale"] == 1/16
        return q

    monkeypatch.setattr(static_qsa, "_mask", inspect_mask)
    monkeypatch.setattr(static_qsa, "create_block_mask", lambda *args, **kwargs: None)
    monkeypatch.setattr(static_qsa, "_static_flex", lambda: mock_flex)
    for width in [2, 3, 4, 5]:
        # The optional sentinel byte after the final physical key is unreachable.
        selection = SimpleNamespace(
            positions=torch.arange(length, dtype=torch.int32)[None, :],
            doc_ids=torch.zeros(1, length, dtype=torch.int32),
            selected_bits=torch.ones(length * width, dtype=torch.uint8),
            compress_ratio=4, key_doc_ids=None, key_positions=None,
        )
        out = static_qsa.fast_flex(SimpleNamespace(softmax_scale=1/16), q, k, k, selection, True)
        assert out.shape == (length, 4096)
        assert observed[-1].shape == (length, 4)
        assert observed[-1][:, :width].all() and not observed[-1][:, width:].any()


def test_static_qsa_is_opt_in_and_requires_a_fixed_aligned_pack():
    run = Path(__file__).resolve().parents[2] / "configs/run/qwen4_128gpu_dialogue_balanced_3ep.toml"
    settings = load_run_settings(run)
    native = replace(settings, train=replace(settings.train, static_packed_qsa=False))
    tuned = replace(settings, train=replace(settings.train, static_packed_qsa=True))
    tuned.validate()
    assert tuned.fingerprint != native.fingerprint
    assert "static_packed_qsa" not in native.snapshot_dict()["train"]
    with pytest.raises(ValueError, match="static_packed_qsa"):
        replace(tuned, sft=replace(tuned.sft, pack_token_budget=33793)).validate()
