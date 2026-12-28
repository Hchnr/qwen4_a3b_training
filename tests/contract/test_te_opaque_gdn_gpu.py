"""Real FlashQLA GDN contract with TE projections statically compiled.

This exercises the existing native packed GDN/rematerialization/FSDP contract
on two ranks. The separate TE opaque GPU gate compares baseline and overlay FFN
numerics; this test does not compare GDN tensors between two processes/lanes.
"""
import os

import pytest
import torch


@pytest.mark.skipif(os.environ.get("QWEN35_TE_OPAQUE_GDN_GATE") != "1", reason="explicit two-rank CUDA gate")
def test_compiled_te_projections_in_flashqla_gdn(tmp_path, monkeypatch):
    import test_qwen35_gdn_core_recompute as native_contract

    captured = []

    def backend(gm, examples):
        captured.extend(
            str(node.target) for node in gm.graph.nodes
            if node.op == "call_function" and "transformer_engine_compile" in str(node.target)
        )
        return torch._inductor.compile(gm, examples)

    original = native_contract.check_pair

    def compiled_pair(layer, *args, **kwargs):
        layer.self_attention.in_proj.compile(backend=backend, dynamic=False, fullgraph=False)
        layer.self_attention.out_proj.compile(backend=backend, dynamic=False, fullgraph=False)
        return original(layer, *args, **kwargs)

    monkeypatch.setattr(native_contract, "check_pair", compiled_pair)
    native_contract.test_cuda_native_gdn_projections_and_all_sharded_gradients(
        tmp_path, monkeypatch, native_contract.FLASHQLA_RECIPE,
    )
    print(f"GDN compiled TE custom-op nodes: {captured}", flush=True)
    if os.environ.get("QWEN35_EXPECT_TE_OP_CAPTURE") == "1" and not captured:
        raise AssertionError("no TE custom op was captured in compiled GDN projections")
