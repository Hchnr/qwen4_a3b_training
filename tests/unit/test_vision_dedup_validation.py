from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from torch import nn

from qwen_sft.megatron.vision_dedup_validation import build_plan, transfer_for_validation, validation_forward


class Vision(nn.Module):
    def __init__(self, *, stochastic=False):
        super().__init__()
        self.config = SimpleNamespace(hidden_dropout=0., attention_dropout=0.,
                                      context_parallel_size=1, deepstack_visual_indexes=[])
        self.spatial_merge_size = 2
        self.proj = nn.Linear(3, 4, bias=True, dtype=torch.bfloat16)
        self.stochastic = stochastic
        self.calls = []

    def forward(self, hidden_states, grid_thw):
        self.calls.append((tuple(hidden_states.shape), tuple(map(tuple, grid_thw.tolist()))))
        if self.stochastic:
            hidden_states = hidden_states + torch.rand_like(hidden_states)
        outputs = []
        start = 0
        for t, h, w in grid_thw.tolist():
            n = t*h*w
            x = hidden_states[start:start+n]
            # Per-image mixing models independent vision attention and patch merger.
            y = self.proj(x + x.mean(dim=0, keepdim=True))
            outputs.append(y.reshape(-1, 4, 4).mean(dim=1))
            start += n
        assert start == len(hidden_states)
        return torch.cat(outputs, dim=0), []


def data():
    torch.manual_seed(74)
    a = torch.randn(8, 3)
    b = torch.randn(4, 3)
    # A and B repeat interleaved; C has the same bytes as A but different THW.
    pixels = torch.cat((a, b, a.clone(), a.clone(), b.clone()), dim=0)
    grid = torch.tensor([[1,2,4], [1,2,2], [1,2,4], [1,4,2], [1,2,2]], dtype=torch.int64)
    return pixels, grid


def test_exact_thw_pixels_and_full_output_gradients():
    pixels, grid = data()
    plan = build_plan(pixels, grid)
    assert plan.original_grids == tuple(map(tuple, grid.tolist()))
    assert plan.unique_image_indices == (0, 1, 3)
    assert plan.image_to_unique == (0, 1, 0, 2, 1)
    audit = plan.audit_geometry()
    assert audit['original'] == {'image_count': 5, 'patches': 32, 'attention_pairs': 224, 'merged_tokens': 8}
    assert audit['unique'] == {'image_count': 3, 'patches': 20, 'attention_pairs': 144, 'merged_tokens': 5}
    assert plan.duplicates and len(plan.pixel_indices) == 20 and len(plan.expand_indices) == 8
    reference = Vision().train()
    candidate = deepcopy(reference)
    binding = transfer_for_validation(plan, 'cpu')
    original_grid = binding.grid.clone()
    native, _ = reference(hidden_states=binding.pixels, grid_thw=binding.grid)
    unique, _ = validation_forward(candidate, binding, validation_only=True)
    assert reference.calls[0][0][0] == 32 and candidate.calls[0][0][0] == 20
    assert torch.equal(binding.grid, original_grid)  # the language/mRoPE side sees full grid
    torch.testing.assert_close(unique, native, rtol=0, atol=0)
    weights = torch.tensor([[0.25, 0.5, 0.75, 1.0]]).expand_as(native)
    ((native.float() * weights).sum()).backward()
    ((unique.float() * weights).sum()).backward()
    for (name, ref), (got_name, value) in zip(reference.named_parameters(), candidate.named_parameters(), strict=True):
        assert name == got_name and ref.grad is not None and value.grad is not None
        torch.testing.assert_close(value.grad, ref.grad, rtol=0.02, atol=1e-3)
    with pytest.raises(RuntimeError, match='cannot be reused'):
        validation_forward(candidate, binding, validation_only=True)


def test_byte_equality_including_hash_collision_and_signed_zero(monkeypatch):
    from qwen_sft.megatron import vision_dedup_validation as vd
    pixels = torch.zeros(12, 3, dtype=torch.float32)
    pixels[4, 0] = -0.0  # numerically equal but bytewise different
    grid = torch.tensor([[1,2,2], [1,2,2], [1,2,2]])
    monkeypatch.setattr(vd.hashlib, 'sha256', lambda *_: SimpleNamespace(digest=lambda: b'x'))
    plan = build_plan(pixels, grid)
    assert plan.unique_image_indices == (0, 1)
    assert plan.expand_indices == (0, 1, 0)


def test_guards_mutation_and_unsupported_config():
    pixels, grid = data()
    with pytest.raises(ValueError, match='non-grad'):
        build_plan(pixels.requires_grad_(), grid)
    pixels = pixels.detach()
    plan = build_plan(pixels, grid)
    binding = transfer_for_validation(plan, 'cpu')
    vision = Vision().train()
    with pytest.raises(RuntimeError, match='disabled'):
        validation_forward(vision, binding)
    vision.config.hidden_dropout = .1
    with pytest.raises(ValueError, match='zero dropout'):
        validation_forward(vision, binding, validation_only=True)
    vision.config.hidden_dropout = 0
    vision.config.deepstack_visual_indexes = [8]
    with pytest.raises(ValueError, match='no deepstack'):
        validation_forward(vision, binding, validation_only=True)
    vision.config.deepstack_visual_indexes = []
    vision.config.context_parallel_size = 2
    with pytest.raises(ValueError, match='CP1'):
        validation_forward(vision, binding, validation_only=True)
    vision.config.context_parallel_size = 1
    # External NumPy writes bypass Tensor._version but the byte snapshot catches them.
    old_version = pixels._version
    pixels.numpy()[0, 0] += 1
    assert pixels._version == old_version
    with pytest.raises(RuntimeError, match='source changed'):
        validation_forward(vision, binding, validation_only=True)


def test_no_duplicate_uses_original_inputs():
    pixels, _ = data()
    grid = torch.tensor([[1, 2, 4], [1, 2, 2]])
    plan = build_plan(pixels[:12].contiguous(), grid)
    assert not plan.duplicates
    binding = transfer_for_validation(plan, 'cpu')
    vision = Vision().train()
    actual, _ = validation_forward(vision, binding, validation_only=True)
    assert actual.shape[0] == 3 and vision.calls[0][0][0] == 12


def test_rng_difference_is_detectable_even_with_zero_dropout():
    pixels, grid = data()
    plan = build_plan(pixels, grid)
    binding = transfer_for_validation(plan, 'cpu')
    vision = Vision(stochastic=True).train()
    torch.manual_seed(123)
    vision(hidden_states=binding.pixels, grid_thw=binding.grid)
    native_rng = torch.random.get_rng_state()
    torch.manual_seed(123)
    validation_forward(vision, binding, validation_only=True)
    candidate_rng = torch.random.get_rng_state()
    assert not torch.equal(native_rng, candidate_rng)


def test_device_pixel_data_and_grid_data_mutation_are_rejected():
    pixels, grid = data()
    plan = build_plan(pixels, grid)
    binding = transfer_for_validation(plan, 'cpu')
    # .data writes can bypass the version counter, so compare actual bytes too.
    original_version = binding.pixels._version
    binding.pixels.data[0, 0] += 1
    assert binding.pixels._version == original_version
    with pytest.raises(RuntimeError, match='Actual device pixels/grid differ'):
        validation_forward(Vision().train(), binding, validation_only=True)

    plan2 = build_plan(pixels, grid)
    binding2 = transfer_for_validation(plan2, 'cpu')
    binding2.grid.data[0, 1] += 2
    with pytest.raises(RuntimeError, match='Actual device pixels/grid differ'):
        validation_forward(Vision().train(), binding2, validation_only=True)


def test_static_compiler_specializes_when_unique_shapes_change():
    from torch._dynamo.testing import CompileCounter
    from torch._dynamo import reset
    reset()
    counter = CompileCounter()
    def block(x):
        return x.sin() + 1
    f = torch.compile(block, backend=counter, dynamic=False)
    for n in (20, 12, 20):
        torch.testing.assert_close(f(torch.ones(n, 3)), block(torch.ones(n, 3)))
    assert counter.frame_count == 2
    reset()


def test_multi_frame_attention_geometry_counts_each_frame_independently():
    image = torch.arange(24, dtype=torch.float32).reshape(8, 3)
    pixels = torch.cat((image, image.clone(), image.clone()))
    grid = torch.tensor([[2, 2, 2], [2, 2, 2], [1, 2, 4]], dtype=torch.int32)
    plan = build_plan(pixels, grid)
    assert plan.unique_image_indices == (0, 2)
    assert plan.audit_geometry()['original']['attention_pairs'] == 128
    assert plan.audit_geometry()['unique']['attention_pairs'] == 96
    assert len(plan.expand_indices) == 6


def test_cpu_ga4_three_step_fp32_master_adam():
    reference = Vision().train()
    candidate = deepcopy(reference)
    masters = []
    optimizers = []
    for vision in (reference, candidate):
        master = [nn.Parameter(p.detach().float().clone()) for p in vision.parameters()]
        masters.append(master)
        optimizers.append(torch.optim.AdamW(master, lr=1e-4))
    for step in range(3):
        reference.zero_grad(set_to_none=True)
        candidate.zero_grad(set_to_none=True)
        for micro in range(4):
            pixels, grid = data()
            plan = build_plan(pixels, grid)
            binding = transfer_for_validation(plan, 'cpu')
            ref, _ = reference(hidden_states=binding.pixels, grid_thw=binding.grid)
            out, _ = validation_forward(candidate, binding, validation_only=True)
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
            factor = .5 + .1 * micro + .03 * step
            (ref.float().square().sum() * factor / 4).backward()
            (out.float().square().sum() * factor / 4).backward()
        for param_a, param_b in zip(reference.parameters(), candidate.parameters(), strict=True):
            assert torch.isfinite(param_a.grad).all() and torch.isfinite(param_b.grad).all()
            torch.testing.assert_close(param_a.grad, param_b.grad, rtol=.02, atol=.02)
        for vision, master, opt in zip((reference, candidate), masters, optimizers, strict=True):
            for p, m in zip(vision.parameters(), master, strict=True):
                m.grad = p.grad.detach().float().clone()
            opt.step()
            opt.zero_grad(set_to_none=True)
            for p, m in zip(vision.parameters(), master, strict=True):
                with torch.no_grad():
                    p.copy_(m.to(p.dtype))
        for a, b in zip(masters[0], masters[1], strict=True):
            torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-5)


def test_mapping_is_immutable_and_rederived_before_execution():
    from dataclasses import FrozenInstanceError
    pixels, grid = data()
    plan = build_plan(pixels, grid)
    binding = transfer_for_validation(plan, 'cpu')
    assert isinstance(plan.pixel_indices, tuple) and isinstance(plan.expand_indices, tuple)
    with pytest.raises(TypeError):
        plan.expand_indices[0] = 1
    with pytest.raises(FrozenInstanceError):
        plan.expand_indices = (1,) + plan.expand_indices[1:]
    # Even bypassing frozen dataclass deliberately cannot bypass recomputation.
    object.__setattr__(plan, 'expand_indices', (1,) + plan.expand_indices[1:])
    with pytest.raises(RuntimeError, match='canonical mapping changed'):
        validation_forward(Vision().train(), binding, validation_only=True)
    plan2 = build_plan(pixels, grid)
    binding2 = transfer_for_validation(plan2, 'cpu')
    object.__setattr__(plan2, 'pixel_indices', (1,) + plan2.pixel_indices[1:])
    with pytest.raises(RuntimeError, match='canonical mapping changed'):
        validation_forward(Vision().train(), binding2, validation_only=True)


def test_source_dtype_and_storage_identity_cannot_be_reinterpreted():
    pixels, grid = data()
    plan = build_plan(pixels, grid)
    binding = transfer_for_validation(plan, 'cpu')
    old_version = pixels._version
    pixels.data = pixels.data.view(torch.int32)
    assert pixels._version == old_version
    with pytest.raises(RuntimeError, match='source changed'):
        validation_forward(Vision().train(), binding, validation_only=True)
    pixels, grid = data()
    plan = build_plan(pixels, grid)
    binding = transfer_for_validation(plan, 'cpu')
    # Same values/shape/strides but different storage must also fail closed.
    pixels.data = pixels.data.clone()
    with pytest.raises(RuntimeError, match='source changed'):
        validation_forward(Vision().train(), binding, validation_only=True)


def test_device_dtype_reinterpretation_and_grid_metadata_are_rejected():
    pixels, grid = data()
    plan = build_plan(pixels, grid)
    binding = transfer_for_validation(plan, 'cpu')
    old_version = binding.pixels._version
    binding.pixels.data = binding.pixels.data.view(torch.float16)
    assert binding.pixels._version == old_version
    with pytest.raises(RuntimeError, match='device inputs changed'):
        validation_forward(Vision().train(), binding, validation_only=True)
    plan2 = build_plan(pixels, grid)
    binding2 = transfer_for_validation(plan2, 'cpu')
    binding2.grid.data = binding2.grid.data.view(torch.int32)
    with pytest.raises(RuntimeError, match='device inputs changed'):
        validation_forward(Vision().train(), binding2, validation_only=True)


def test_bf16_dedup_backward_can_differ_even_with_exact_forward():
    # Identical A occurs twice; B may have identical activations but a distinct
    # THW, so the valid mapping must keep it separate. BF16 aggregation rounds
    # 256 + 1 before cancellation with -256 in the parameter gradient.
    native_weight = nn.Parameter(torch.ones(1, 1, dtype=torch.bfloat16))
    candidate_weight = nn.Parameter(native_weight.detach().clone())
    native_input = torch.ones(4, 1, dtype=torch.bfloat16)
    unique_input = torch.ones(2, 1, dtype=torch.bfloat16)
    order = torch.tensor([0, 0, 1, 1])
    native = native_input @ native_weight
    candidate = (unique_input @ candidate_weight).index_select(0, order)
    assert torch.equal(native, candidate)
    upstream = torch.tensor([[256], [1], [-256], [0]], dtype=torch.bfloat16)
    native.backward(upstream)
    candidate.backward(upstream)
    assert native_weight.grad.item() == 1
    assert candidate_weight.grad.item() == 0
