"""Check the pinned TE remainder layout and the native Megatron update on FSDP2 shards."""

import io
import os
from contextlib import nullcontext

import pytest
import torch
from torch import distributed as dist, nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from qwen_sft.megatron.fsdp import _torch_fsdp2_adam_storage


def reconstruct(param, remainder):
    # TE d05e4b8, common/multi_tensor/adam.cu: a set bit 15 in the low
    # word increments the BF16 high word on write and is undone on read.
    assert param.dtype == torch.bfloat16 and remainder.dtype == torch.int16
    high = param.detach().view(torch.int16).int() - (remainder < 0).int()
    return ((high << 16) | (remainder.int() & 0xFFFF)).view(torch.float32)


def test_te_bit_layout_and_state_roundtrip_on_cpu(monkeypatch):
    from megatron.core import optimizer
    from transformer_engine.pytorch.optimizers import fused_adam

    # The constructor's overflow flag is the only device-specific allocation
    # for this state initialization and serialization test. No kernels run.
    monkeypatch.setattr(fused_adam, "te_device_type", lambda: "cpu")
    raw_high = torch.tensor([0x3F80, 0x3F81, 0xBF80, 0xBF81], dtype=torch.int32)[:, None]
    low = torch.arange(65536, dtype=torch.int32)[None, :]
    bits = (raw_high << 16) | low
    expected = bits.view(torch.float32)
    stored = (raw_high + (low >> 15)).to(torch.int16).view(torch.bfloat16)
    remainders = low.expand_as(bits).to(torch.int16)
    assert torch.equal(reconstruct(stored, remainders).view(torch.int32), bits)
    # Standard BF16 ties-to-even can differ at exactly the half-way low word.
    assert torch.equal(stored != expected.bfloat16(), ((low == 0x8000) & (raw_high % 2 == 0)))

    with _torch_fsdp2_adam_storage(bf16_moments=False, master_remainders=True):
        p = nn.Parameter(stored.clone())
        adam = optimizer.Adam([p])
        adam.initialize_state(p)
        state = adam.state[p]
        assert state["master_param"].dtype == torch.int16
        assert state["master_param"].count_nonzero() == 0
        assert torch.equal(reconstruct(p, state["master_param"]), p.float())
        for key in ("exp_avg", "exp_avg_sq"):
            assert state[key].dtype == torch.float32 and state[key].count_nonzero() == 0
        state["master_param"].copy_(remainders)
        state["exp_avg"].copy_(expected)
        state["exp_avg_sq"].copy_(expected.square())
        adam.param_groups[0]["step"] = 19

        # A remainder checkpoint needs the BF16 model and int16 low words
        # together. A standard FP32-master optimizer checkpoint has another layout.
        buf = io.BytesIO()
        torch.save((p.detach(), adam.state_dict()), buf)
        buf.seek(0)
        weights, saved = torch.load(buf, weights_only=True)
        other = nn.Parameter(weights)
        restored = optimizer.Adam([other])
        restored.load_state_dict(saved)
        assert restored.param_groups[0]["step"] == 19
        for key, value in state.items():
            assert restored.state[other][key].dtype == value.dtype
            assert torch.equal(restored.state[other][key], value)
        assert torch.equal(reconstruct(other, restored.state[other]["master_param"]).view(torch.int32), bits)


class _Weights(nn.Module):
    def __init__(self, initial):
        super().__init__()
        self.early = nn.Parameter(initial.clone())
        self.late = nn.Parameter(initial.flip(0).clone())

    def forward(self, x):
        # Prescribed weight gradients isolate update arithmetic from changes in
        # subsequent forwards caused by the BF16 rounding tie convention.
        return (x * self.early).sum() + (x.flip(1) * self.late).sum()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires pinned GPU TE Adam and native FSDP2")
def test_cuda_fp32_moments_remainder_shards_against_native(tmp_path):
    from megatron.core import optimizer
    from megatron.core.optimizer import OptimizerConfig
    from megatron.core.optimizer.clip_grads import clip_grad_by_total_norm_fp32

    if "LOCAL_RANK" in os.environ:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
    else:
        dist.init_process_group("nccl", init_method=(tmp_path / "pg").as_uri(), rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cuda", (dist.get_world_size(),))
        torch.manual_seed(107)
        initial = torch.randn(129, 64, device="cuda").bfloat16()
        opts = dict(lr=1e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, adam_w_mode=True)
        cfg = OptimizerConfig(bf16=True, params_dtype=torch.bfloat16, use_distributed_optimizer=False)
        models, wrappers = [], []
        for compact in (False, True):
            model = _Weights(initial)
            fully_shard(model, mesh=mesh)
            scope = _torch_fsdp2_adam_storage(bf16_moments=False, master_remainders=True) if compact else nullcontext()
            with scope:
                opt = optimizer.Adam(model.parameters(), **opts)
                wrapped = optimizer.Float16OptimizerWithFloat16Params(opt, cfg, None, None)
            models.append(model)
            wrappers.append(wrapped)
        native, trial = wrappers
        torch.manual_seed(193 + dist.get_rank())
        for step in range(32):
            x = torch.randn_like(initial)
            for model, wrapped in zip(models, wrappers, strict=True):
                wrapped.zero_grad()
                model(x).backward()
                if step < 5 or step == 17:
                    model.late.grad = None
                assert not wrapped.prepare_grads()

            sumsq = sum(p.grad.to_local().square().sum() for p in native.get_parameters() if p.grad is not None)
            dist.all_reduce(sumsq)
            norm = sumsq.sqrt().item()
            assert norm > 1
            for wrapper in wrappers:
                params = wrapper.get_parameters()
                clip_grad_by_total_norm_fp32(params, 1.0, norm, use_decoupled_grad=wrapper._uses_decoupled_grad(params))
            for master, p in zip(native.get_parameters(), trial.get_parameters(), strict=True):
                assert (master.grad is None) == (p.decoupled_grad is None)
                if master.grad is not None:
                    assert master.grad.dtype == p.decoupled_grad.dtype == torch.float32
                    torch.testing.assert_close(p.decoupled_grad.to_local(), master.grad.to_local(), rtol=0, atol=0)
            for wrapper in wrappers:
                assert wrapper.step_with_ready_grads()
            for original, master, p in zip(models[0].parameters(), native.get_parameters(), trial.get_parameters(), strict=True):
                assert p.decoupled_grad is None
                m = master.detach().to_local()
                state = trial.optimizer.state[p]
                raw = state["master_param"].to_local()
                assert raw.dtype == torch.int16
                reconstructed = reconstruct(p.to_local(), raw)
                torch.testing.assert_close(reconstructed, m, rtol=0, atol=0)
                native_bf = original.to_local().detach()
                assert torch.equal(native_bf, m.bfloat16())
                # Require identical BF16 bits except for TE's exact halfway case.
                bits = m.view(torch.int32)
                halfway_even = ((bits & 0xFFFF) == 0x8000) & (((bits >> 16) & 1) == 0)
                expected_bits = native_bf.view(torch.int16) + halfway_even.to(torch.int16)
                assert torch.equal(p.to_local().detach().view(torch.int16), expected_bits)
                for key in ("exp_avg", "exp_avg_sq"):
                    val = state[key]
                    ref = native.optimizer.state[master][key]
                    assert val.dtype == ref.dtype == torch.float32
                    assert val.placements == p.placements == ref.placements
                    torch.testing.assert_close(val.to_local(), ref.to_local(), rtol=0, atol=0)
            assert trial.optimizer.param_groups[0]["step"] == native.optimizer.param_groups[0]["step"] == step + 1
        assert trial.optimizer.state[models[1].late]["master_param"].to_local().count_nonzero() > 0
    finally:
        dist.destroy_process_group()
