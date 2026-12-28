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


def _config(cp, *, split_frames=False):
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
    cfg.vision_dp_when_cp = split_frames
    cfg.finalize()
    main_pattern, _, mtp_pattern = cfg.hybrid_layer_pattern.partition("/")
    assert main_pattern == "G-*-" and not mtp_pattern
    assert cfg.linear_cp_mode == "headwise" and cfg.vision_dp_when_cp is split_frames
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


def _frame_batch(device):
    # The first two frames are encoded on rank 0 and all their placeholders land on
    # language rank 1. Rank 1's third frame lands on language rank 0.
    batch = _batch(device)
    batch.input_ids[0, 4:7] = batch.input_ids[0, 178:181] = 32
    for start, count in ((35, 1), (90, 2), (136, 1)):
        batch.input_ids[0, start:start + count + 2] = torch.tensor([502] + [500] * count + [503], device=device)
    batch.image_grid_thw = torch.tensor([[1, 2, 2], [1, 2, 4], [1, 2, 2]], device=device)
    batch.pixel_values = torch.randn((16, 3 * 2 * 16**2), generator=torch.Generator().manual_seed(492)).to(
        device, torch.bfloat16
    )
    return batch


def test_native_vision_frame_split_geometry_and_pixel_grad_contract():
    pytest.importorskip("megatron.bridge")
    from megatron.bridge.models.qwen.qwen3.modeling.utils import qwen3vl_cp_split, get_vision_cp_data

    batch = _frame_batch("cpu")
    with pytest.raises(AssertionError):
        qwen3vl_cp_split(2, batch.pixel_values.clone().requires_grad_(), batch.image_grid_thw)
    pixels, grid, counts, padding = qwen3vl_cp_split(2, batch.pixel_values, batch.image_grid_thw)
    assert counts == [2, 1] and not any(padding)
    for rank, (start, end) in enumerate(((0, 12), (12, 16))):
        local, _, seqlens = get_vision_cp_data(pixels, grid, 4, counts, padding, rank, 2)
        torch.testing.assert_close(local, batch.pixel_values[start:end], rtol=0, atol=0)
        assert [v.sum().item() for v in seqlens] == [3, 1]
        assert batch.input_ids[:, _lane_indices(rank, "cpu")].eq(500).sum().item() == (1, 3)[rank]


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


def _run_pass(cp, device, state=None, *, chunk_rows=None, head_capture=None, frame_capture=None, split_frames=False):
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from qwen_sft.megatron.step import action_vl_forward_step

    groups = parallel_state.initialize_model_parallel(context_parallel_size=cp, create_gloo_process_groups=False)
    try:
        torch.manual_seed(761)
        model_parallel_cuda_manual_seed(761)
        cfg = _config(cp, split_frames=split_frames)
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
        if chunk_rows is not None:
            from qwen_sft.megatron.linear_ce import enable_chunked_head

            enable_chunked_head([model], chunk_rows=chunk_rows)
        if head_capture is not None:
            from torch.distributed.device_mesh import DeviceMesh
            from torch.distributed.fsdp import fully_shard

            head = model.language_model.output_layer
            captured = []

            def save_hidden(_module, inputs):
                inputs[0].retain_grad()
                captured.append(inputs[0])

            head.register_forward_pre_hook(save_hidden)
            # Exercise the real gather/reshard/reduce-scatter boundary on the same DP×CP mesh
            # used by the production output head. The rest of the tiny model stays replicated.
            mesh = DeviceMesh.from_group(groups.dp_cp, "cuda")
            fully_shard(head, mesh=mesh)
            if frame_capture is not None:
                def capture_vision(_module, _args, kwargs, output):
                    frame_capture["patches"] = kwargs["hidden_states"].shape[0]
                    frame_capture["embeddings"] = output[0].detach().float().cpu()

                model.vision_model.register_forward_hook(capture_vision, with_kwargs=True)
                fully_shard(model.vision_model, mesh=mesh)
            params = dict(model.named_parameters())
        batch = _batch(device) if frame_capture is None else _frame_batch(device)
        rows, loss_fn = action_vl_forward_step(iter([batch]), model, context_parallel_size=cp)
        numerator, count, _ = loss_fn(rows)
        (numerator / batch.loss_mask.sum()).backward()

        grads = {}
        for name, parameter in params.items():
            assert parameter.requires_grad and parameter.grad is not None, name
            if ((head_capture is not None and name == "language_model.output_layer.weight")
                    or (frame_capture is not None and name.startswith("vision_model."))):
                from torch.distributed.tensor import DTensor
                assert isinstance(parameter.grad, DTensor)
                # Mean over the two FSDP ranks. CP1 samples are replicas, whereas CP2
                # partitions one sample; undo only the CP averaging for the reference sum.
                grad = parameter.grad.detach().full_tensor().float() * cp
            else:
                grad = parameter.grad.detach().float()
                if cp > 1:
                    dist.all_reduce(grad, group=groups.cp)
            grads[name] = grad.cpu()
        if head_capture is not None:
            assert len(captured) == 1 and captured[0].grad is not None
            assert "language_model.output_layer.weight" in grads
            head_capture["input"] = captured[0].detach().cpu()
            head_capture["dinput"] = captured[0].grad.detach().float().cpu()
        pixel_grad = None
        if frame_capture is None:
            pixel_grad = batch.pixel_values.grad.detach().float()
            if cp > 1:
                dist.all_reduce(pixel_grad, group=groups.cp)
            pixel_grad = pixel_grad.cpu()
        else:
            assert not batch.pixel_values.requires_grad and batch.pixel_values.grad is None
        torch.cuda.synchronize()
        return weights, rows.detach().float().cpu(), numerator.item(), count.item(), grads, pixel_grad
    finally:
        parallel_state.destroy_model_parallel()


def _check_gradient(name, actual, expected, rtol=.06):
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all(), name
    # BF16 order of accumulation differs across the two CP partitions. Use a
    # tensor-relative norm so a wrong small parameter is not hidden by large gradients.
    error = (actual - expected).norm().item()
    scale = expected.norm().item()
    assert error <= rtol * scale + 1e-8 * expected.numel() ** .5, (name, error, scale)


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


@pytest.mark.skipif(os.environ.get("QWEN35_CP_CHUNK_HEAD_GATE") != "1", reason="explicit two-rank Hopper CUDA gate")
def test_cuda_packed_cp_chunked_head_matches_native_fsdp_head():
    """Run with QWEN35_CP_CHUNK_HEAD_GATE=1 and two torchrun ranks, selecting -k cp_chunked_head."""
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
        state = None
        full_mask = _batch("cpu").loss_mask.bool()
        for cp in (1, 2):
            reference_head, chunked_head = {}, {}
            saved, rows, loss, count, grads, pixels = _run_pass(cp, device, state, head_capture=reference_head)
            if state is None:
                state = saved
                full_rows, full_loss = rows, loss
                full_head, full_grads = reference_head, grads
            lane = torch.arange(256) if cp == 1 else _lane_indices(dist.get_rank(), "cpu")
            mask = full_mask.index_select(1, lane)
            # Force four 128-word stripes in this tiny 512-word vocabulary.
            _, actual, chunked_loss, chunked_count, chunked_grads, chunked_pixels = _run_pass(
                cp, device, state, chunk_rows=len(lane) // 4, head_capture=chunked_head,
            )
            assert rows.shape == actual.shape == mask.shape
            assert count == chunked_count == mask.sum().item()
            assert torch.isfinite(actual).all() and torch.isfinite(rows).all()
            torch.testing.assert_close(actual, rows, rtol=.002, atol=.02)
            torch.testing.assert_close(actual[mask], full_rows.index_select(1, lane)[mask], rtol=.003, atol=.03)
            assert abs(chunked_loss - loss) <= .002 * abs(loss) + .03
            sums = torch.tensor([chunked_loss, chunked_count], device=device)
            if cp > 1:
                dist.all_reduce(sums)
            assert sums[1].item() == full_mask.sum().item()
            torch.testing.assert_close(sums[0].cpu(), torch.tensor(full_loss), rtol=.002, atol=.03)
            torch.testing.assert_close(chunked_head["input"], reference_head["input"], rtol=.01, atol=.02)
            _check_gradient("output head input", chunked_head["dinput"], reference_head["dinput"], rtol=.02)
            _check_gradient("CP1 output head input", chunked_head["dinput"], full_head["dinput"].index_select(0, lane))
            assert chunked_head["dinput"].transpose(0, 1)[~mask].count_nonzero() == 0
            assert chunked_grads.keys() == grads.keys()
            for name in grads:
                _check_gradient(name, chunked_grads[name], grads[name],
                                rtol=.02 if name == "language_model.output_layer.weight" else .06)
                if cp == 2:
                    _check_gradient(name, chunked_grads[name], full_grads[name])
            assert grads["language_model.output_layer.weight"].norm() > 0
            _check_gradient("image patch input", chunked_pixels, pixels)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(os.environ.get("QWEN35_CP_VISION_FRAMES_GATE") != "1", reason="explicit two-rank Hopper CUDA gate")
def test_cuda_cp_vision_frames_match_replicated_vision():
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
        full_vision, local_vision = {}, {}
        full_head, local_head = {}, {}
        weights, rows, numerator, count, grads, _ = _run_pass(
            2, device, chunk_rows=32, head_capture=full_head, frame_capture=full_vision,
        )
        _, actual, local_numerator, local_count, actual_grads, _ = _run_pass(
            2, device, weights, chunk_rows=32, head_capture=local_head, frame_capture=local_vision, split_frames=True,
        )
        rank = dist.get_rank()
        assert full_vision["patches"] == 16 and local_vision["patches"] == (12, 4)[rank]
        expected_frames = full_vision["embeddings"].split([3, 1], dim=0)[rank]
        torch.testing.assert_close(local_vision["embeddings"], expected_frames, rtol=.01, atol=.01)
        torch.testing.assert_close(local_head["input"], full_head["input"], rtol=.01, atol=.02)
        torch.testing.assert_close(actual, rows, rtol=.002, atol=.02)
        mask = _frame_batch("cpu").loss_mask
        assert count == local_count == mask[:, _lane_indices(rank, "cpu")].sum().item()
        sums = torch.tensor([numerator, count, local_numerator, local_count], device=device)
        dist.all_reduce(sums)
        assert sums[1].item() == sums[3].item() == mask.sum().item()
        torch.testing.assert_close(sums[0] / sums[1], sums[2] / sums[3], rtol=.002, atol=.002)
        assert actual_grads.keys() == grads.keys()
        for name in grads:
            _check_gradient(name, actual_grads[name], grads[name])
        for prefix in ("vision_model.patch_embed.", "vision_model.decoder.", "vision_model.merger.", "language_model."):
            assert any(grad.norm() > 0 for name, grad in grads.items() if name.startswith(prefix)), prefix
    finally:
        dist.destroy_process_group()
