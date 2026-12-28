"""CPU contracts and explicit SM90 numerical gate for replay-state reuse.

Run the CPU tests normally. The SM90 test is opt-in and never allocates a GPU
unless QWEN35_FLASHQLA_REPLAY_H_GPU_GATE=1 is explicitly set.
"""
import asyncio
from contextvars import ContextVar
import os
import sys
import types

import pytest
import torch

from qwen_sft.megatron import gdn_flashqla_replay_h as rh


def _fake_megatron(monkeypatch):
    state = ContextVar("fake_activation_recompute", default=False)
    for name in ("megatron", "megatron.core", "megatron.core.activation_policy",
                 "megatron.core.activation_policy.recompute"):
        module = types.ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    name = "megatron.core.activation_policy.recompute.checkpointing"
    module = types.ModuleType(name)
    module.is_activation_recomputing = state.get
    monkeypatch.setitem(sys.modules, name, module)
    return state


def test_default_off_and_requires_both_scope_and_recompute(monkeypatch):
    state = _fake_megatron(monkeypatch)
    monkeypatch.delenv(rh._ENV, raising=False)
    assert not rh.enabled_for_replay()
    with rh.replay_core_scope():
        state.set(True)
        assert not rh.enabled_for_replay()
    monkeypatch.setenv(rh._ENV, "1")
    assert not rh.enabled_for_replay()
    state.set(False)
    with rh.replay_core_scope():
        assert not rh.enabled_for_replay()
        state.set(True)
        assert rh.enabled_for_replay()
    assert not rh.enabled_for_replay()
    with pytest.raises(RuntimeError, match="scoped checkpoint"):
        rh.replay_h_gdn(None, None, None, None, None, None)
    with rh.replay_core_scope(), pytest.raises(ValueError, match="packed THD"):
        t = torch.zeros(1)
        rh.replay_h_gdn(t, t, t, t, t, t)


def test_scope_nesting_exception_and_async_isolation(monkeypatch):
    state = _fake_megatron(monkeypatch)
    monkeypatch.setenv(rh._ENV, "1")
    state.set(True)
    with pytest.raises(LookupError):
        with rh.replay_core_scope():
            with rh.replay_core_scope():
                assert rh.enabled_for_replay()
            assert rh.enabled_for_replay()
            raise LookupError()
    assert not rh.enabled_for_replay()

    async def task(scoped):
        if scoped:
            with rh.replay_core_scope():
                await asyncio.sleep(0)
                return rh.enabled_for_replay()
        await asyncio.sleep(0)
        return rh.enabled_for_replay()
    async def run():
        return await asyncio.gather(task(True), task(False))
    assert asyncio.run(run()) == [True, False]


@pytest.mark.skipif(os.environ.get("QWEN35_FLASHQLA_REPLAY_H_GPU_GATE") != "1",
                    reason="explicit single-H100 gate")
@pytest.mark.parametrize("case", ["state", "gradients", "interleaving", "isolation", "reentrant"])
def test_sm90_thd_numerics_and_isolation(monkeypatch, case):
    from megatron.core.activation_policy.recompute.checkpointing import activation_recompute_context
    from flash_qla import chunk_gated_delta_rule

    assert torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
    monkeypatch.setenv(rh._ENV, "1")
    device = torch.device("cuda")
    torch.manual_seed(142857)
    # Irregular boundaries, tails and one document extending beyond a full chunk.
    offsets = torch.tensor([0, 17, 90, 214, 297], device=device, dtype=torch.int32)
    T = int(offsets[-1])
    q = torch.nn.functional.normalize(torch.randn(1, T, 16, 128, device=device), dim=-1).bfloat16()
    k = torch.nn.functional.normalize(torch.randn_like(q.float()), dim=-1).bfloat16()
    v = torch.randn(1, T, 32, 128, device=device, dtype=torch.bfloat16)
    g = -torch.rand(1, T, 32, device=device, dtype=torch.float32) * .2
    beta = torch.rand_like(g)
    seeds = (q, k, v, g, beta)
    if case == "state":
        c = rh._kernel()
        scale = 128 ** -.5
        gs, a, out, h, _, _ = c.chunk_gated_delta_rule_fwd(
            q=q, k=k, v=v, g=g, beta=beta, scale=scale, initial_state=None,
            cu_seqlens=offsets, output_final_state=False, output_h=True,
            auto_cp=False, state_v_first=False, enable_fwd_cp_cache=False, is_train=True)
        h_original, _, _ = c.fused_gdr_h(k=k, v=v, a=a, g=gs, b=beta, initial_state=None,
            output_final_state=False, output_h=True, cu_seqlens=offsets, state_v_first=False)
        assert torch.isfinite(h).all() and torch.isfinite(h_original).all()
        torch.testing.assert_close(h, h_original, rtol=0, atol=0,
                                   msg=lambda msg: "forward h versus native backward h: " + msg)

        return

    def fresh():
        return tuple(t.detach().clone().requires_grad_(True) for t in seeds)
    def forward(args, candidate):
        if candidate:
            with rh.replay_core_scope(), activation_recompute_context():
                return rh.replay_h_gdn(*args, offsets)[0]
        return chunk_gated_delta_rule(*args, cu_seqlens=offsets, auto_cp=False, is_train=True)[0]
    upstream = torch.randn_like(v)
    if case == "gradients":
        ref, opt = fresh(), fresh()
        r = forward(ref, False)
        y = forward(opt, True)
        torch.testing.assert_close(y, r, rtol=0, atol=0)
        (r.float() * upstream.float()).sum().backward()
        (y.float() * upstream.float()).sum().backward()
        failures = []
        for name, t, u in zip(("q", "k", "v", "g", "beta"), ref, opt):
            assert t.grad is not None and u.grad is not None
            assert torch.isfinite(t.grad).all() and torch.isfinite(u.grad).all()
            delta = (u.grad.float() - t.grad.float())
            ref_norm = torch.linalg.vector_norm(t.grad.float()).item()
            err_norm = torch.linalg.vector_norm(delta).item()
            print(f"gradient {name}: mismatched={(u.grad != t.grad).sum().item()}/{t.grad.numel()} "
                  f"max_abs={delta.abs().max().item():.8g} rel_l2={err_norm/max(ref_norm, 1e-30):.8g}", flush=True)
            try:
                torch.testing.assert_close(u.grad, t.grad, rtol=0, atol=0)
            except AssertionError:
                failures.append(name)
        assert not failures, f"strict gradient mismatch: {failures}"

        return

    if case == "interleaving":
        # Two different microbatches remain live simultaneously and backpropagate
        # in reverse order: their autograd nodes must keep independent states.
        refs, opts, r_out, o_out = [], [], [], []
        for i in range(2):
            ref, opt = fresh(), fresh()
            ref[2].data.add_(i * .2)
            opt[2].data.add_(i * .2)
            refs.append(ref); opts.append(opt)
            r_out.append(forward(ref, False)); o_out.append(forward(opt, True))
        for i in (1, 0):
            (r_out[i].float() * upstream.float()).sum().backward()
            (o_out[i].float() * upstream.float()).sum().backward()
            for t, u in zip(refs[i], opts[i]):
                torch.testing.assert_close(u.grad, t.grad, rtol=0, atol=0)

        return

    if case == "isolation":
        y = forward(fresh(), True)
        changed = list(fresh())
        changed[2].data[:, 17:90].add_(10)
        isolated = forward(changed, True)
        torch.testing.assert_close(isolated[:, :17], y[:, :17], rtol=0, atol=0)
        torch.testing.assert_close(isolated[:, 90:], y[:, 90:], rtol=0, atol=0)

        return

    # Reentrant autograd: launch one GDN backward from a hook of another.
    ra, rb, oa, ob = fresh(), fresh(), fresh(), fresh()
    ra_y, rb_y = forward(ra, False), forward(rb, False)
    oa_y, ob_y = forward(oa, True), forward(ob, True)
    ref_b = torch.autograd.grad((rb_y.float() * upstream.float()).sum(), rb)
    nested = []
    def reenter(grad):
        with torch.enable_grad():
            nested.extend(torch.autograd.grad((ob_y.float() * upstream.float()).sum(), ob))
        return grad
    oa_y.register_hook(reenter)
    (ra_y.float() * upstream.float()).sum().backward()
    (oa_y.float() * upstream.float()).sum().backward()
    assert len(nested) == len(ref_b)
    for t, u in zip(ref_b, nested):
        torch.testing.assert_close(u, t, rtol=0, atol=0)
    for t, u in zip(ra, oa):
        torch.testing.assert_close(u.grad, t.grad, rtol=0, atol=0)
