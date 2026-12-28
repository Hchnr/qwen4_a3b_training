from dataclasses import replace
from pathlib import Path

import pytest
import torch

from qwen_sft.config import load_run_settings
from qwen_sft.megatron.input_transfer import FixedBatchTransfer
from qwen_sft.megatron.vision_grid import host_vision_grid
from qwen_sft.sft.collate import TokenBatch
from qwen_sft.sft.conversation import SequenceLengths


def batch(offset=0):
    return TokenBatch(
        torch.tensor([[1, 2, 3, 4]]), torch.tensor([[2, 3, 4, 0]]), torch.tensor([[1., 1., 1., 0.]]),
        torch.arange(24, dtype=torch.float32).reshape(4, 6) / 7 + offset, torch.tensor([[1, 2, 2]]),
        SequenceLengths(2, 2, 1, 4), segment_lengths=(4,), position_ids=torch.arange(12).reshape(3, 1, 4),
    )


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_forward_gradients_native_values_and_fixed_input_reuse(device_type):
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("megatron.training.forward_steps.llm_step")
    from qwen_sft.megatron.step import action_vl_forward_step
    source = batch()
    original = {k: v.clone() for k, v in source.as_dict().items()}
    device = torch.device(device_type)
    transfer = FixedBatchTransfer(host_vision_grid=True)

    class Vision(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.arange(6, dtype=torch.bfloat16, device=device))

        def forward(self, *, input_ids, pixel_values, labels, image_grid_thw, position_ids, packed_seq_params):
            assert torch.equal(input_ids.cpu(), original["input_ids"])
            assert torch.equal(labels.cpu(), original["labels"])
            assert torch.equal(position_ids.cpu(), original["position_ids"])
            assert torch.equal(pixel_values.cpu(), original["pixel_values"].bfloat16())
            assert host_vision_grid(image_grid_thw) is source.image_grid_thw
            assert packed_seq_params.max_seqlen_q == 4
            return (pixel_values @ self.weight).reshape_as(labels)

    def train(cache):
        model = Vision()
        records = []
        for _ in range(2):
            pred, _ = action_vl_forward_step(iter([source]), model, host_vision_grid=True, fixed_batch_transfer=cache)
            pred.float().sum().backward()
            records.append((pred.detach().clone(), model.weight.grad.detach().clone()))
            with torch.no_grad():
                model.weight.sub_(model.weight.grad * 0.01)
            model.zero_grad()
        return (*records, model.weight.detach().clone())

    prepared = train(transfer)
    torch.testing.assert_close(prepared, train(None), rtol=0, atol=0)
    assert (transfer.hits, transfer.uploads, transfer.bypasses) == (1, 1, 0)
    for name, tensor in source.as_dict().items():
        assert torch.equal(tensor, original[name])


def test_cache_evicts_and_revalidates_both_sides():
    t = FixedBatchTransfer()
    a, b, c = batch(), batch(1), batch(2)
    old = t.prepare(a, "cpu")
    t.prepare(b, "cpu")
    assert t.prepare(a, "cpu") is old
    t.prepare(c, "cpu")
    assert len(t.entries) == 2
    assert t.prepare(b, "cpu").pixel_values[0, 0] == 1
    refreshed = t.prepare(a, "cpu")
    assert refreshed is not old
    a.pixel_values.add_(2)
    assert torch.equal(t.prepare(a, "cpu").pixel_values, a.pixel_values.bfloat16())
    uploaded = t.prepare(a, "cpu")
    uploaded.pixel_values.zero_()
    assert torch.equal(t.prepare(a, "cpu").pixel_values, a.pixel_values.bfloat16())
    source_with_grad = replace(a, pixel_values=a.pixel_values.detach().requires_grad_())
    assert t.prepare(source_with_grad, "cpu") is None
    with torch.inference_mode():
        assert t.prepare(a, "cpu") is None
    t.max_entry_bytes = 1
    assert t.prepare(batch(4), "cpu") is None


def test_configuration_preserves_data_fingerprint_and_rejects_nonfixed_reuse():
    configs = Path(__file__).resolve().parents[2] / "configs/run"
    for variant, base in [("qwen35_bf16_16k_g32_swiglu_fixed_inputs", "qwen35_bf16_static_units_16k_g32_keep32_swiglu"),
                          ("qwen35_bf16_16k_g32_swiglu_grid_fixed_inputs", "qwen35_bf16_16k_g32_swiglu_host_grid")]:
        config = load_run_settings(configs / (variant + ".toml"))
        original = load_run_settings(configs / (base + ".toml"))
        assert config.data.fixed_device_inputs and config.fingerprint == original.fingerprint
        assert replace(config, data=replace(config.data, fixed_device_inputs=False)) == original
        with pytest.raises(ValueError, match="fixed_device_inputs"):
            replace(config, data=replace(config.data, mode="weighted", fixed_sources=())).validate()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires independent CUDA streams")
def test_different_streams_do_not_reuse_inflight_uploads():
    t = FixedBatchTransfer()
    source = batch()
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    with torch.cuda.stream(streams[0]):
        first = t.prepare(source, "cuda")
    with torch.cuda.stream(streams[1]):
        second = t.prepare(source, "cuda")
        assert t.prepare(source, "cuda") is second
    assert first is not second
    torch.cuda.synchronize()
    assert torch.equal(first.pixel_values.cpu(), second.pixel_values.cpu())


def test_three_fixed_inputs_cycle_without_evicting_a_live_slot():
    transfer = FixedBatchTransfer(slots=3)
    sources = [batch(i) for i in range(3)]
    first = [transfer.prepare(source, "cpu") for source in sources]
    for source, uploaded in zip(sources, first, strict=True):
        assert transfer.prepare(source, "cpu") is uploaded
    assert (transfer.hits, transfer.uploads, transfer.bypasses) == (3, 3, 0)
    assert len(transfer.entries) == 3
