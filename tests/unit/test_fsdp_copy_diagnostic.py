import json
from types import SimpleNamespace

import pytest
import torch

from qwen_sft.megatron.fsdp_copy_diagnostic import fsdp_copy_diagnostic


def test_markers_preserve_native_order_and_arguments():
    calls = []
    def native(grads, out, world):
        calls.append(("native", grads, out, world))
        out.copy_(grads[0].reshape(-1))
        return "native result"
    module = SimpleNamespace(foreach_reduce_scatter_copy_in=native)
    grad = torch.arange(16, dtype=torch.float32).reshape(8, 2)
    out = torch.empty(16)
    def push(s):
        calls.append(("push", json.loads(s.removeprefix("qwen_fsdp_rs_copy "))))
    def pop(): calls.append(("pop",))
    with fsdp_copy_diagnostic(lambda x: x + 1, rank=6, get_ga=lambda: 4,
                              collectives=module, push=push, pop=pop) as forward:
        assert forward(10) == 11
        assert module.foreach_reduce_scatter_copy_in([grad], out, 8) == "native result"
        assert forward(12) == 13
        assert module.foreach_reduce_scatter_copy_in([grad], out, 8) == "native result"
    assert module.foreach_reduce_scatter_copy_in is native
    assert [x[0] for x in calls] == ["push", "native", "pop"] * 2
    assert calls[1][1][0] is grad and calls[1][2] is out
    assert torch.equal(out, grad.flatten())
    m = calls[0][1]
    assert m["rank"] == 6 and m["microbatch_inferred"] == 0
    assert m["group_size"] == 1 and m["input"][0]["stride"] == [2, 1]
    assert m["input"][0]["needs_dim0_padding"] is False
    assert m["single_tensor_layout_candidate_only"] is True
    assert calls[3][1]["microbatch_inferred"] == 1


def test_metadata_gates_padding_dtype_and_multi_tensor():
    rows = []
    mod = SimpleNamespace(foreach_reduce_scatter_copy_in=lambda *a: None)
    with fsdp_copy_diagnostic(lambda: None, rank=0, get_ga=lambda: 4, collectives=mod,
                              push=lambda s: rows.append(json.loads(s.split(' ', 1)[1])), pop=lambda: None):
        grad = torch.ones(5, 2)
        mod.foreach_reduce_scatter_copy_in([grad], torch.empty(12), 4)
        mod.foreach_reduce_scatter_copy_in([grad, grad], torch.empty(24), 4)
        mod.foreach_reduce_scatter_copy_in([torch.ones(4, 2)], torch.empty(8, dtype=torch.bfloat16), 4)
    assert rows[0]["microbatch_inferred"] is None
    assert rows[0]["input"][0]["needs_dim0_padding"] is True
    assert all(not r["single_tensor_layout_candidate_only"] for r in rows)


def test_native_exception_still_pops_and_restores():
    events = []
    def fail(*a):
        events.append("native")
        raise RuntimeError("native failed")
    mod = SimpleNamespace(foreach_reduce_scatter_copy_in=fail)
    with pytest.raises(RuntimeError, match="native failed"):
        with fsdp_copy_diagnostic(lambda: None, rank=0, get_ga=lambda: 1, collectives=mod,
                                  push=lambda _: events.append("push"), pop=lambda: events.append("pop")):
            mod.foreach_reduce_scatter_copy_in([torch.ones(4)], torch.empty(4), 1)
    assert events == ["push", "native", "pop"]
    assert mod.foreach_reduce_scatter_copy_in is fail


def test_dynamic_ga_is_rejected():
    vals = iter([4, 2])
    mod = SimpleNamespace(foreach_reduce_scatter_copy_in=lambda *a: None)
    with fsdp_copy_diagnostic(lambda: None, rank=0, get_ga=lambda: next(vals), collectives=mod,
                              push=lambda _: None, pop=lambda: None) as forward:
        forward()
        with pytest.raises(ValueError, match="fixed GA"):
            forward()
