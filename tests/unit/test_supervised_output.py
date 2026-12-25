import pytest
import torch
from torch.nn import functional as F

from qwen_sft.megatron.supervised_output import (
    _forward_with_supervised_output,
    _project_supervised_rows,
    prepare_supervised_output,
)


def _token_ce(labels, logits):
    return F.cross_entropy(logits[:, 0, :], labels[0], reduction="none").unsqueeze(0)


@pytest.mark.parametrize(("tp_size", "mask", "expected_rows"), [
    (1, [1, 0, 1, 0, 0, 0, 1, 0], 3),
    (2, [1, 0, 1, 0, 0, 0, 1, 0], 4),
    (2, [0, 0, 0, 0, 1, 0, 1, 0], 4),
    (4, [1, 0, 0, 1, 0, 0, 1, 0], 4),
])
def test_supervised_projection_preserves_loss_and_gradients(tp_size, mask, expected_rows):
    dtype = torch.float64
    generator = torch.Generator().manual_seed(18)
    hidden = torch.randn(8, 1, 5, generator=generator, dtype=dtype).requires_grad_()
    weight = torch.randn(11, 5, generator=generator, dtype=dtype).requires_grad_()
    labels = torch.arange(8).reshape(1, -1) + 1
    mask = torch.tensor([mask], dtype=torch.bool)
    dense = _token_ce(labels, F.linear(hidden, weight) * 0.5)
    expected = (dense * mask).sum()
    expected_grads = torch.autograd.grad(expected, (hidden, weight))

    selection = prepare_supervised_output(mask, tp_size=tp_size, device=hidden.device)
    shards = hidden.chunk(tp_size, dim=0)
    for rank, shard in enumerate(shards):
        def project(local_rows, *, weight, runtime_gather_output):
            # Emulate the native output layer's rank-major sequence gather.
            peer_rows = [
                local_rows if peer == rank else value.index_select(0, selection.local_positions[peer])
                for peer, value in enumerate(shards)
            ]
            full_rows = torch.cat(peer_rows)
            assert full_rows.shape[0] == expected_rows and not runtime_gather_output
            return F.linear(full_rows, weight), None

        actual = _project_supervised_rows(
            hidden_states=shard, output_layer=project, output_weight=weight,
            labels=labels, compute_language_model_loss=_token_ce, scale_logits=lambda x: x * 0.5,
            runtime_gather_output=False, context=(selection, rank),
        )
        torch.testing.assert_close(actual, dense * mask)
        assert torch.equal(actual[~mask], torch.zeros_like(actual[~mask]))
        for result, reference in zip(torch.autograd.grad(actual.sum(), (hidden, weight)), expected_grads, strict=True):
            torch.testing.assert_close(result, reference)


def test_forward_preserves_native_path_without_row_map():
    calls = []

    def native(*args, **kwargs):
        assert args == ("input_ids", "position_ids", "attention_mask")
        calls.append(kwargs)

    _forward_with_supervised_output(
        native, 0, "input_ids", "position_ids", "attention_mask", labels=None, output_processor=None,
    )
    assert calls == [{"labels": None, "output_processor": None, "packed_seq_params": None}]
