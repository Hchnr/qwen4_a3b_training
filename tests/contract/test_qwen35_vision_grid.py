from types import SimpleNamespace

import pytest
import torch

from qwen_sft.megatron.vision_grid import copy_vision_grid, enable_host_vision_grid


@pytest.mark.parametrize("cache_geometry", [False, True])
def test_vision_positions_and_live_embedding_gradients_match_native_on_dynamic_grids(cache_geometry):
    native = pytest.importorskip("megatron.bridge.models.qwen.qwen3.modeling.vision_model")
    from megatron.bridge.models.qwen.qwen3.modeling.utils import reorganize_inputs

    vision = native.Qwen3VLVisionModel.__new__(native.Qwen3VLVisionModel)
    torch.nn.Module.__init__(vision)
    vision.config = SimpleNamespace(spatial_merge_size=2)
    vision.spatial_merge_size = 2
    vision.num_grid_per_side = 48
    vision.pos_embed = torch.nn.Embedding(48**2, 8, dtype=torch.bfloat16)
    vision.rotary_pos_emb = native.Qwen3VLVisionRotaryEmbedding(8)
    vision.rotary_pos_emb.register_buffer("inv_freq", 10000. ** (-torch.arange(0, 8, 2) / 8))
    native_interpolate = vision.fast_pos_embed_interpolate
    native_rotary = vision.rot_pos_emb
    observed = []

    def interpolate(grid_thw):
        observed.append(grid_thw)
        return native_interpolate(grid_thw)

    def rotary(grid_thw):
        observed.append(grid_thw)
        return native_rotary(grid_thw)

    vision.fast_pos_embed_interpolate = interpolate
    vision.rot_pos_emb = rotary
    enable_host_vision_grid([SimpleNamespace(vision_model=vision)], cache_geometry=cache_geometry)

    # Shapes observed in the 32K Action58 pack, plus one multi-frame grid.
    host = torch.tensor([[1, 28, 34], [1, 32, 30], [1, 24, 42], [2, 6, 8]])
    copied = copy_vision_grid(host, device="cpu")
    _, grid, _ = reorganize_inputs(torch.zeros(1, 1, dtype=torch.long),
                                   pixel_values=torch.ones(1), image_grid_thw=copied)
    assert grid is copied and copied is not host
    for trial, expected_source in enumerate((host, host, grid)):
        got = vision.fast_pos_embed_interpolate(grid)
        expected = native_interpolate(grid)
        assert torch.equal(got, expected)
        # A nonuniform gradient checks patch order and all four interpolation weights.
        dy = torch.randn_like(got)
        assert torch.equal(torch.autograd.grad(got, vision.pos_embed.weight, dy)[0],
                           torch.autograd.grad(expected, vision.pos_embed.weight, dy)[0])
        assert torch.equal(vision.rot_pos_emb(grid), native_rotary(grid))
        if cache_geometry and expected_source is host:
            assert not observed
        else:
            assert len(observed) == 2 and all(source is expected_source for source in observed)
        observed.clear()
        # A modified grid no longer aliases the original geometry.
        with torch.no_grad():
            vision.pos_embed.weight.add_(0.125)
        if trial == 1:
            grid[0, 1] += 2


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_host_packed_frames_follow_bridge_and_keep_offsets_private(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    native = pytest.importorskip("megatron.bridge.models.qwen.qwen3.modeling.vision_model")
    from qwen_sft.megatron.vision_grid import _packed_frames_from_host

    def build(grid):
        return native.Qwen3VLVisionModel.build_packed_seq_params(None, grid)

    host = torch.tensor([[1, 28, 34], [2, 6, 8], [1, 32, 30]])
    grid = copy_vision_grid(host, device)
    actual = _packed_frames_from_host(build, grid)
    expected = build(grid)
    assert torch.equal(actual.cu_seqlens_q, expected.cu_seqlens_q)
    assert actual.cu_seqlens_q is actual.cu_seqlens_kv
    assert actual.cu_seqlens_q.dtype == torch.int32
    assert actual.cu_seqlens_q.tolist() == [0, 952, 1000, 1048, 2008]
    assert type(actual.max_seqlen_q) is int
    assert actual.max_seqlen_q == actual.max_seqlen_kv == int(expected.max_seqlen_q)
    assert actual.pad_between_seqs is False
    actual.cu_seqlens_q.zero_()
    assert torch.equal(_packed_frames_from_host(build, grid).cu_seqlens_q, expected.cu_seqlens_q)
    grid[0, 1] += 2
    assert torch.equal(_packed_frames_from_host(build, grid).cu_seqlens_q, build(grid).cu_seqlens_q)
