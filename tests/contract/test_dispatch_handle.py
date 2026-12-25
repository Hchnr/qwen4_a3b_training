from types import SimpleNamespace

import pytest
import torch

from qwen_sft.megatron.dispatch_handle import _patch_handle


@pytest.mark.parametrize("changed", [True, False])
def test_handle_replay_requires_same_routes_and_uses_live_inputs(changed):
    handle = object()
    counts = torch.tensor([1, 1])
    ctx = SimpleNamespace()

    class Op:
        @staticmethod
        def forward(ctx, *args):
            return args[0], args[2], None, counts, handle

    class Manager:
        def dispatch(self, x, probs, indices):
            args = [
                x,
                None,
                probs,
                None,
                2,
                None,
                None,
                None,
                None,
                True,
                None,
                1,
                None,
                indices,
                2,
            ]
            return Op.forward(ctx, *args)

    def dispatch_with_permute(**kw):
        assert kw["handle"] is handle and kw["num_permuted_tokens"] == 2
        return kw["hidden"], kw["probs"], None, None, handle

    backend = SimpleNamespace(
        HybridEPDispatch=Op,
        _hybrid_ep_buffer=SimpleNamespace(dispatch_with_permute=dispatch_with_permute),
    )
    ck = SimpleNamespace(
        is_checkpointing=lambda: True, is_activation_recomputing=torch.is_grad_enabled
    )
    indices = torch.tensor([0, 1])
    x = torch.randn(2, 4)
    probs = torch.randn(2)
    m = Manager()
    with _patch_handle(Manager, backend, ck):
        with torch.no_grad():
            m.dispatch(x, probs, indices)
        counts.zero_()
        if changed:
            indices.zero_()
            with pytest.raises(RuntimeError, match="route changed"):
                m.dispatch(x, probs, indices)
        else:
            y, p, _, c, h = m.dispatch(x + 1, probs + 1, indices)
            assert ctx.handle is h is handle and c.tolist() == [1, 1]
            torch.testing.assert_close(y, x + 1)
            torch.testing.assert_close(p, probs + 1)
