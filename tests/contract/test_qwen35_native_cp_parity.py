"""Two-H100 packed multimodal numerical gate, independent of the throughput measurement.

Under the pinned training environment, run the CUDA test using
QWEN35_NATIVE_CP_GATE=1 torchrun --standalone --nproc-per-node=2 \
    -m pytest -q tests/contract/test_qwen35_native_cp_parity.py -k cuda
"""

import os
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist


def _config(cp):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    from megatron.bridge.models.qwen.qwen35.qwen35_vl_bridge import Qwen35VLBridge

    # Two native HF blocks: one headwise GDN and one full attention, each with its FFN.
    # Retain the 128-wide TE GDN head on Hopper. Vision includes one block and its merger.
    hf = Qwen3_5Config(
        image_token_id=500, video_token_id=501, vision_start_token_id=502, vision_end_token_id=503,
        tie_word_embeddings=False,
        text_config=dict(
            num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
            hidden_size=256, num_attention_heads=4, num_key_value_heads=2, head_dim=64,
            linear_num_key_heads=4, linear_num_value_heads=8, linear_key_head_dim=128,
            linear_value_head_dim=128, intermediate_size=512, vocab_size=512,
            max_position_embeddings=256, mtp_num_hidden_layers=0, dtype="bfloat16",
        ),
        vision_config=dict(
            depth=1, hidden_size=128, intermediate_size=256, num_heads=2, out_hidden_size=256,
            patch_size=16, temporal_patch_size=2, spatial_merge_size=2, num_position_embeddings=16,
        ),
    )
    cfg = Qwen35VLBridge().hf_config_to_model_config(hf)
    cfg.hybrid_layer_pattern = cfg.hybrid_layer_pattern.partition("/")[0]
    cfg.mtp_num_layers = None
    cfg.context_parallel_size = cp
    cfg.seq_length = cfg.language_max_sequence_length = 256
    cfg.mrope_section = [3, 3, 2]  # Rotary percent .25 * 64 channels gives eight frequency pairs.
    cfg.params_dtype = cfg.pipeline_dtype = torch.bfloat16
    cfg.bf16 = cfg.calculate_per_token_loss = True
    cfg.gradient_accumulation_fusion = False
    cfg.gdn_kernel_backend = "transformer_engine"
    cfg.finalize()
    main_pattern, _, mtp_pattern = cfg.hybrid_layer_pattern.partition("/")
    assert main_pattern == "G-*-" and not mtp_pattern
    assert cfg.linear_cp_mode == "headwise" and not cfg.vision_dp_when_cp
    return cfg


def _batch(device):
    # Two real document prefixes and unequal right padding. The masked suffix must not leak
    # across the boundary. A vision patch falls in a different mirrored CP lane in each doc.
    generator = torch.Generator().manual_seed(491)
    ids = torch.randint(16, 450, (1, 256), generator=generator, device="cpu")
    for start in (4, 178):
        ids[0, start:start + 3] = torch.tensor([502, 500, 503])
    ids[0, 127] = 0
    ids[0, 253:] = 0
    mask = torch.zeros_like(ids, dtype=torch.float32)
    for start, width in ((8, 119), (182, 71)):
        mask[0, start:start + width:3] = 1
    labels = torch.randint(16, 450, (1, 256), generator=generator).masked_fill(~mask.bool(), 0)
    pixels = torch.randn((8, 3 * 2 * 16**2), generator=generator).to(device, torch.bfloat16).requires_grad_()
    return SimpleNamespace(
        input_ids=ids.to(device), labels=labels.to(device), loss_mask=mask.to(device),
        position_ids=None, pixel_values=pixels, image_grid_thw=torch.tensor([[1, 2, 2]] * 2, device=device),
        segment_lengths=(128, 128), logical_segment_lengths=(127, 125),
    )


def _lane_indices(lane, device):
    blocks = torch.arange(256, device=device).reshape(2, 4, 32)
    return blocks[:, [lane, 3 - lane], :].reshape(-1)


def test_native_cp_gate_geometry():
    pytest.importorskip("megatron.bridge")
    cfg = _config(2)
    assert cfg.context_parallel_size == 2 and cfg.num_layers == 4
    batch = _batch("cpu")
    assert batch.image_grid_thw.prod(1).sum() == batch.pixel_values.shape[0]
    assert batch.input_ids.eq(cfg.image_token_id).sum() == 2
    lanes = [_lane_indices(lane, "cpu") for lane in range(2)]
    assert torch.cat(lanes).sort().values.equal(torch.arange(256))
    local_counts = [batch.loss_mask[:, index].sum().item() for index in lanes]
    assert local_counts[0] != local_counts[1] and sum(local_counts) == batch.loss_mask.sum()
    assert all(batch.input_ids[:, index].eq(cfg.image_token_id).sum() == 1 for index in lanes)


def _run_pass(cp, device, state=None):
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from qwen_sft.megatron.step import action_vl_forward_step

    groups = parallel_state.initialize_model_parallel(context_parallel_size=cp, create_gloo_process_groups=False)
    try:
        torch.manual_seed(761)
        model_parallel_cuda_manual_seed(761)
        cfg = _config(cp)
        model = cfg.get_builder_cls()(cfg).build_model(groups).to(device).train()
        assert model.vision_model.config.context_parallel_size == 1
        assert model.language_model.config.context_parallel_size == cp
        params = dict(model.named_parameters())
        weights = {}
        with torch.no_grad():
            for name, value in params.items():
                if state is None:
                    dist.broadcast(value, src=0)  # Identical reference on the two DP replicas.
                    weights[name] = value.detach().cpu().clone()
                else:
                    value.copy_(state[name])
            if state is not None:
                assert params.keys() == state.keys()
        batch = _batch(device)
        rows, loss_fn = action_vl_forward_step(iter([batch]), model, context_parallel_size=cp)
        numerator, count, _ = loss_fn(rows)
        (numerator / batch.loss_mask.sum()).backward()

        grads = {}
        for name, parameter in params.items():
            assert parameter.requires_grad and parameter.grad is not None, name
            grad = parameter.grad.detach().float()
            if cp > 1:
                dist.all_reduce(grad, group=groups.cp)
            grads[name] = grad.cpu()
        pixel_grad = batch.pixel_values.grad.detach().float()
        if cp > 1:
            dist.all_reduce(pixel_grad, group=groups.cp)
        torch.cuda.synchronize()
        return weights, rows.detach().float().cpu(), numerator.item(), count.item(), grads, pixel_grad.cpu()
    finally:
        parallel_state.destroy_model_parallel()


def _check_gradient(name, actual, expected):
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all(), name
    # BF16 order of accumulation differs across the two CP partitions. Use a
    # tensor-relative norm so a wrong small parameter is not hidden by large gradients.
    error = (actual - expected).norm().item()
    scale = expected.norm().item()
    assert error <= .06 * scale + 1e-8 * expected.numel() ** .5, (name, error, scale)


@pytest.mark.skipif(os.environ.get("QWEN35_NATIVE_CP_GATE") != "1", reason="explicit two-rank Hopper CUDA gate")
def test_cuda_native_packed_qwen35_cp2_matches_cp1():
    from megatron.training.global_vars import set_run_config

    assert int(os.environ["WORLD_SIZE"]) == 2
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    assert torch.cuda.get_device_capability(device) == (9, 0)
    dist.init_process_group("nccl", timeout=timedelta(minutes=2))
    try:
        set_run_config(SimpleNamespace(rerun_state_machine=SimpleNamespace(
            check_for_nan_in_loss=False, check_for_spiky_loss=False,
        )))
        state, full, full_sum, full_count, expected, pixel_reference = _run_pass(1, device)
        _, local, local_sum, local_count, actual, pixel_grad = _run_pass(2, device, state)
        index = _lane_indices(dist.get_rank(), "cpu")
        local_mask = _batch("cpu").loss_mask.index_select(1, index).bool()
        assert local_count == local_mask.sum().item() and local.shape == local_mask.shape
        torch.testing.assert_close(local[local_mask], full.index_select(1, index)[local_mask], rtol=.003, atol=.03)
        sums = torch.tensor([local_sum, local_count], device=device)
        dist.all_reduce(sums)
        assert sums[1].item() == full_count
        torch.testing.assert_close(sums[0].cpu(), torch.tensor(full_sum), rtol=.002, atol=.03)
        assert actual.keys() == expected.keys()
        for name in expected:
            _check_gradient(name, actual[name], expected[name])
        assert pixel_reference.norm().item() > 0
        _check_gradient("image patch input", pixel_grad, pixel_reference)
    finally:
        dist.destroy_process_group()
