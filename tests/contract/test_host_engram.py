"""Check host ownership against the native distributed Engram row protocol."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import MethodType, SimpleNamespace

import pytest
import torch

from qwen_sft.megatron.ep_ngram import trainable_lookup
from qwen_sft.megatron.host_engram import HostEngramOwner, enable_host_engram


def test_host_master_is_in_trainable_parameter_audit(tmp_path):
    callbacks = pytest.importorskip("qwen_sft.megatron.callbacks")
    model = torch.nn.Module()
    model.decoder = torch.nn.Module()
    embedding = model.decoder.ngram_embedding = torch.nn.Module()
    owner = HostEngramOwner(torch.zeros(8, 3, dtype=torch.bfloat16))
    embedding.register_buffer("weight", owner.checkpoint_weight)
    embedding._host_engram_owner = owner
    loader = SimpleNamespace(dp_rank=0, save_state=lambda: {"iteration": 0})
    callback = callbacks.ActionTrainCallback(SimpleNamespace(loader=loader), tmp_path, None)
    callback.on_train_start(SimpleNamespace(
        model=[model], optimizer=SimpleNamespace(), train_state=SimpleNamespace(iteration=0),
    ))

    audit = json.loads((tmp_path / "parameters_dp_rank_00000.json").read_text())
    assert audit["trainable"] == {"decoder.ngram_embedding.weight": 24}
    assert audit["trainable_elements"] == 24
    assert callback._engram.weight_source == "fp32_master"
    assert callback._engram.weight is owner.master


def test_host_gradients_preserve_native_bf16_rounding():
    weight = torch.arange(24).reshape(8, 3).bfloat16() / 10
    owner = HostEngramOwner(weight)
    owner.master.grad = owner.gradient
    reference = torch.zeros_like(owner.gradient)
    random = torch.Generator().manual_seed(58)
    requests = [torch.tensor([[3, 7, 3], [0, 2, 2]]).t(), torch.tensor([], dtype=torch.int64)]
    for ids in requests:
        native_weight = owner.master.detach().bfloat16().requires_grad_()
        actual = owner.lookup(ids)
        expected = torch.nn.functional.embedding(ids, native_weight)
        gradient = torch.randn(actual.shape, generator=random).bfloat16()
        actual.backward(gradient)
        expected.backward(gradient)
        reference.add_(native_weight.grad.float())
        assert torch.equal(actual, expected)
        assert torch.equal(owner.gradient, reference)
        assert owner.master.grad is owner.gradient


def test_host_engram_preserves_row_protocol_and_checkpoints():
    pytest.importorskip("megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding")
    subprocess.run([
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
        str(Path(__file__).resolve()),
    ], env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}, check=True, timeout=90)


def _compare_rank():
    import torch.distributed as dist

    from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding

    rank = dist.get_rank()
    owner_groups = [dist.new_group([peer]) for peer in range(2)]
    config = SimpleNamespace(
        expert_tensor_parallel_size=1, use_cpu_initialization=True, params_dtype=torch.bfloat16,
        perform_initialization=False,
    )
    embedding = FrozenEPNgramEmbedding(
        config, 8, 3, init_method=None, ep_group=dist.group.WORLD, expt_dp_group=owner_groups[rank],
    )
    initial = torch.arange(24).reshape(8, 3).bfloat16() / 10
    weight = initial[rank * 4 : (rank + 1) * 4]
    with torch.no_grad():
        embedding.weight.copy_(weight)
    embedding.weight.requires_grad_(True)
    embedding.forward = MethodType(trainable_lookup, embedding)
    model = torch.nn.Module()
    model.add_module("engram", embedding)
    model.register_parameter("other", torch.nn.Parameter(torch.ones(1)))
    enable_host_engram([model])
    owner = embedding._host_engram_owner
    model.to(dtype=torch.float64)
    assert set(dict(model.named_parameters())) == {"other"}
    assert model.other.dtype == torch.float64
    assert embedding.weight is owner.checkpoint_weight
    assert embedding.weight.dtype == torch.bfloat16

    dense = SimpleNamespace(
        ep_size=2, ep_group=dist.group.WORLD, local_num_embeddings=4, embedding_dim=3,
        weight=torch.nn.Parameter(weight.clone()),
    )
    observed = []
    embedding._observe_training_rows = observed.append
    requests = (
        [torch.tensor([[4, 7, 7]]), torch.tensor([[6, 4]])],
        [torch.tensor([[3, 7], [3, 5]]).t(), torch.tensor([[0, 3, 2]])],
    )
    reference = torch.zeros_like(owner.gradient)
    random = torch.Generator().manual_seed(58 + rank)
    for by_rank in requests:
        actual = embedding(by_rank[rank])
        expected = trainable_lookup(dense, by_rank[rank])
        gradient = torch.randn(actual.shape, generator=random).bfloat16()
        expected.backward(gradient)
        actual.backward(gradient)
        reference.add_(dense.weight.grad.float())
        dense.weight.grad = None
        assert torch.equal(actual, expected)
        assert torch.equal(owner.gradient, reference)
        assert observed[-1].tolist() == [
            row % 4 for ids in by_rank for row in ids.flatten().tolist() if row // 4 == rank
        ]

    with torch.no_grad():
        owner.master.add_(0.0625)
    expected_weight = owner.master.detach().bfloat16()
    standard = model.state_dict()
    assert set(standard) == {"other", "engram.weight"}
    assert torch.equal(standard["engram.weight"], expected_weight)
    sharded = embedding.sharded_state_dict(prefix="engram.")["engram.weight"]
    assert sharded.global_shape == (8, 3)
    assert sharded.global_offset == (rank * 4, 0)
    assert sharded.dtype == torch.bfloat16
    assert torch.equal(sharded.data, expected_weight)

    snapshot = {name: value.clone() for name, value in standard.items()}
    with torch.no_grad():
        owner.master.zero_()
    model.load_state_dict(snapshot, strict=True, assign=True)
    assert embedding.weight is owner.checkpoint_weight
    assert torch.equal(owner.master, expected_weight.float())


if __name__ == "__main__":
    import torch.distributed as dist

    dist.init_process_group("gloo")
    try:
        _compare_rank()
    finally:
        dist.destroy_process_group()
