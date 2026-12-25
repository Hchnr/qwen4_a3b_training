from dataclasses import replace
from pathlib import Path

import pytest


def test_true_top8_placement_preserves_output_and_router_gradient():
    torch = pytest.importorskip("torch")
    from qwen_sft.megatron.expert_placement import _route_hook

    torch.manual_seed(28)
    permutation = torch.randperm(256)
    logits = torch.randn(19, 256, requires_grad=True)
    probs = logits.softmax(-1)
    ids = probs.topk(8, dim=-1).indices.to(torch.int16)
    weights = torch.randn(256, 7)
    expected = (weights[ids.long()] * probs.gather(1, ids.long()).unsqueeze(-1)).sum(1)
    mapped, physical = _route_hook(permutation.tolist(), device="cpu")(
        None, (), (probs, ids)
    )
    actual = (
        weights[permutation][physical.long()]
        * mapped.gather(1, physical.long()).unsqueeze(-1)
    ).sum(1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grad = torch.randn_like(actual)
    a = torch.autograd.grad(actual, logits, grad, retain_graph=True)[0]
    b = torch.autograd.grad(expected, logits, grad)[0]
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    sentinel = torch.full_like(ids, -1)
    assert (
        _route_hook(permutation.tolist(), device="cpu")(None, (), (probs, sentinel))[1]
        == -1
    ).all()


def test_placement_config_validates_mapping_and_fingerprints_it():
    from qwen_sft.config import load_run_settings

    config = (
        Path(__file__).resolve().parents[2]
        / "configs/run/qwen4_16gpu_tulu_12k_placement.toml"
    )
    settings = load_run_settings(config)
    plan = settings.train.expert_placement
    assert len(plan) == 40
    identity = [list(range(256)) for _ in range(40)]
    changed = replace(
        settings, train=replace(settings.train, expert_placement=identity)
    )
    assert changed.fingerprint != settings.fingerprint
    for invalid in (plan[:-1], [[0] * 256] * 40, [[False] + list(range(1, 256))] * 40):
        with pytest.raises(ValueError, match="40 permutations"):
            replace(
                settings, train=replace(settings.train, expert_placement=invalid)
            ).validate()
