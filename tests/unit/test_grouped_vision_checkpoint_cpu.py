"""CPU demonstration of group replay and per-layer reentrant RNG boundaries.

There is no CUDA graph or TE/FSDP inference in these tests.
"""

import copy

import pytest
import torch
from torch.utils.checkpoint import checkpoint


class RandomFrameLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(4, 4) * 0.1)

    def forward(self, x):
        return x + (x @ self.weight) * (torch.rand_like(x) > 0.3)


def native(layers, x):
    for layer in layers:
        x = checkpoint(layer, x, use_reentrant=True)
    return x


def grouped_emulation(layers, x, *, restore_boundaries):
    """Precompute 3 boundaries and expose them through 3 native checkpoints."""
    boundaries, before, after = [], [], []
    start = torch.get_rng_state().clone()
    with torch.no_grad():
        current = x
        for layer in layers:
            before.append(torch.get_rng_state().clone())
            current = layer(current)
            boundaries.append(current.detach().clone())
            after.append(torch.get_rng_state().clone())
    # The grouped precomputation itself must not advance the logical caller.
    torch.set_rng_state(start)

    for index, layer in enumerate(layers):
        def call(current, index=index, layer=layer):
            if torch.is_grad_enabled():
                return layer(current)
            if index and not torch.equal(current, boundaries[index - 1]):
                raise RuntimeError("checkpoint boundary value changed")
            if restore_boundaries:
                if not torch.equal(torch.get_rng_state(), before[index]):
                    raise RuntimeError("wrong checkpoint entry RNG state")
                torch.set_rng_state(after[index])
            elif index == 0:
                # A naive grouped replay consumes all 3 layers' RNG at once.
                torch.set_rng_state(after[-1])
            return boundaries[index]
        x = checkpoint(call, x, use_reentrant=True)
    return x


def run_lane(layers, state, inputs, *, grouped, restore_boundaries=True):
    torch.set_rng_state(state)
    x = inputs.detach().clone().requires_grad_()
    y = grouped_emulation(layers, x, restore_boundaries=restore_boundaries) if grouped else native(layers, x)
    forward_rng = torch.get_rng_state().clone()
    y.square().sum().backward()
    backward_rng = torch.get_rng_state().clone()
    return y.detach(), x.grad.clone(), forward_rng, backward_rng


def test_three_layer_reentrant_boundaries_3_updates_ga4():
    with torch.random.fork_rng():
        torch.manual_seed(23)
        base = torch.nn.ModuleList([RandomFrameLayer() for _ in range(3)])
        models = {"baseline_a": base, "baseline_b": copy.deepcopy(base), "candidate": copy.deepcopy(base)}
        optimizers = {name: torch.optim.AdamW(model.parameters(), lr=1e-4) for name, model in models.items()}
        torch.manual_seed(100)
        seed_state = torch.get_rng_state().clone()
        states = {name: seed_state.clone() for name in models}
        inputs = torch.Generator().manual_seed(93)
        for _step in range(3):
            for opt in optimizers.values():
                opt.zero_grad()
            for _slot in range(4):
                data = torch.randn((7, 4), generator=inputs)
                results = {name: run_lane(model, states[name], data, grouped=(name == "candidate"))
                           for name, model in models.items()}
                for name in models:
                    assert torch.equal(results[name][2], results[name][3])
                    states[name] = results[name][3]
                for name in ("baseline_b", "candidate"):
                    for index in (0, 1):
                        torch.testing.assert_close(results[name][index], results["baseline_a"][index], rtol=0, atol=0)
                    assert torch.equal(states[name], states["baseline_a"])
                    for left, right in zip(models[name].parameters(), models["baseline_a"].parameters(), strict=True):
                        torch.testing.assert_close(left.grad, right.grad, rtol=0, atol=0)
            for opt in optimizers.values():
                opt.step()
            for name in ("baseline_b", "candidate"):
                for left, right in zip(models[name].parameters(), models["baseline_a"].parameters(), strict=True):
                    torch.testing.assert_close(left, right, rtol=0, atol=0)
                    for moment in ("exp_avg", "exp_avg_sq"):
                        torch.testing.assert_close(optimizers[name].state[left][moment],
                                                   optimizers["baseline_a"].state[right][moment], rtol=0, atol=0)


def test_naive_group_consumes_rng_at_wrong_checkpoint_boundaries():
    with torch.random.fork_rng():
        torch.manual_seed(44)
        baseline = torch.nn.ModuleList([RandomFrameLayer() for _ in range(3)])
        candidate = copy.deepcopy(baseline)
        torch.manual_seed(300)
        seed = torch.get_rng_state().clone()
        x = torch.ones(7, 4)
        left = run_lane(baseline, seed, x, grouped=False)
        right = run_lane(candidate, seed, x, grouped=True, restore_boundaries=False)
        assert torch.equal(left[0], right[0])
        assert not torch.equal(left[1], right[1])
        assert any(not torch.equal(a.grad, b.grad) for a, b in zip(baseline.parameters(), candidate.parameters(), strict=True))


def test_grouped_frame_perturbation_keeps_other_frames_separate():
    with torch.random.fork_rng():
        torch.manual_seed(81)
        layers = torch.nn.ModuleList([RandomFrameLayer() for _ in range(3)])
        x = torch.randn(9, 4)
        offsets = (0, 2, 5, 9)
        seed = torch.get_rng_state().clone()
        original = grouped_emulation(layers, x.requires_grad_(), restore_boundaries=True).detach()
        for start, end in zip(offsets, offsets[1:]):
            torch.set_rng_state(seed)
            changed = x.detach().clone()
            changed[start:end] += 1
            out = grouped_emulation(layers, changed.requires_grad_(), restore_boundaries=True).detach()
            assert torch.equal(original[:start], out[:start])
            assert torch.equal(original[end:], out[end:])
            assert not torch.equal(original[start:end], out[start:end])


def test_group_rejects_input_alias_and_stale_replay_before_cuda(monkeypatch):
    import importlib.util
    from pathlib import Path

    directory = Path(__file__).resolve().parents[2] / "tools/vision_forward_graph_p0"
    monkeypatch.syspath_prepend(str(directory))
    from lifecycle import GenerationClock
    spec = importlib.util.spec_from_file_location("grouped_capture_contract", directory / "grouped_capture.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tensor = torch.ones(2)
    with pytest.raises(RuntimeError, match="aliases its input"):
        module.GroupedCapture._check_result((tensor.view(2), None), tensor)
    layer = torch.nn.Linear(2, 2)
    clock = GenerationClock()
    grouped = object.__new__(module.GroupedCapture)
    grouped.layers = (layer,)
    grouped.leases = [clock.lease(layer.named_parameters())]
    clock.before_optimizer_step()
    with pytest.raises(RuntimeError, match="invalidated"):
        grouped.replay(None, None, None)


def test_group_rejects_unknown_packed_metadata_or_distinct_offsets(monkeypatch):
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    directory = Path(__file__).resolve().parents[2] / "tools/vision_forward_graph_p0"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location("grouped_capture_thd_contract", directory / "grouped_capture.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    offsets = torch.tensor([0, 2, 4], dtype=torch.int32)
    packed = SimpleNamespace(qkv_format="thd", cu_seqlens_q=offsets, cu_seqlens_kv=offsets,
                             max_seqlen_q=2, max_seqlen_kv=2, pad_between_seqs=False, other=None)
    module.check_packed_metadata(packed, offsets.device)
    packed.other = torch.ones(1)
    with pytest.raises(RuntimeError, match="additional"):
        module.check_packed_metadata(packed, offsets.device)
    packed.other = None
    packed.cu_seqlens_kv = offsets.clone()
    with pytest.raises(RuntimeError, match="offsets"):
        module.check_packed_metadata(packed, offsets.device)
