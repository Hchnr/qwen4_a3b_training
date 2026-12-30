"""Verify a native FSDP host Engram checkpoint preserves the FP32 master."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_fsdp_host_engram_preserves_fp32_master_on_resume(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding")
    if not torch.distributed.is_gloo_available():
        pytest.skip("The CPU FSDP checkpoint contract requires Gloo")
    src = str(Path(__file__).resolve().parents[2] / "src")
    subprocess.run([
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
        str(Path(__file__).resolve()), str(tmp_path),
    ], env={
        **os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
        "PYTHONPATH": os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")])),
    }, check=True, timeout=90)


def _run_distributed(directory):
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.tensor import DTensor, DeviceMesh, Shard
    from torch.nn import functional as F
    from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding
    from megatron.core import dist_checkpointing, parallel_state
    from megatron.core.distributed import DistributedDataParallelConfig
    from megatron.core.distributed.fsdp.mcore_adapter_v2 import FullyShardedDataParallelV2
    from megatron.core.optimizer.fully_sharded_optimizer import FullyShardedOptimizer
    from megatron.core.optimizer.optimizer_config import OptimizerConfig
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.training.checkpointing import preprocess_fsdp_dtensor_state_dict

    from qwen_sft.megatron.ep_ngram import world_engram_rows
    from qwen_sft.megatron.fsdp import prepare_fsdp_model
    from qwen_sft.megatron.fsdp_optimizer import make_cpu_fsdp_optimizer
    from qwen_sft.megatron.host_engram_optimizer import FSDPHostEngramOptimizerChain, HostEngramOptimizer
    from qwen_sft.megatron.host_engram_training import _include_host_optimizer

    dist.init_process_group("gloo")
    groups = parallel_state.initialize_model_parallel(expert_model_parallel_size=1, create_gloo_process_groups=False)
    try:
        rank = dist.get_rank()
        config = OptimizerConfig(optimizer="adam", lr=0.01, min_lr=0.01, bf16=True,
                                 use_precision_aware_optimizer=True)
        transformer = TransformerConfig(num_layers=1, hidden_size=8, num_attention_heads=2,
                                        gated_linear_unit=True, activation_func=F.silu)
        embedding_config = SimpleNamespace(expert_tensor_parallel_size=1, use_cpu_initialization=True,
                                           params_dtype=torch.bfloat16, perform_initialization=False)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = transformer
                self.embedding = FrozenEPNgramEmbedding(embedding_config, 8, 3, init_method=None,
                                                         ep_group=groups.ep, expt_dp_group=groups.expt_dp)

            def sharded_state_dict(self, metadata=None):
                return self.embedding.sharded_state_dict(prefix="embedding.", metadata=metadata)

        # Start from a Bridge layout where MoE data-parallel peers share the table.
        initial = (torch.arange(24).view(8, 3) / 32 + 0.5).bfloat16()
        bridge = directory / "bridge"
        if rank == 0:
            bridge.mkdir()
        dist.barrier()
        legacy = Model()
        legacy.embedding.weight.copy_(initial)
        dist_checkpointing.save({"model": legacy.sharded_state_dict()}, bridge)

        mesh = DeviceMesh.from_group(dist.group.WORLD, "cpu")
        dense_initial = (torch.arange(6).view(2, 3) / 16 + rank).bfloat16()

        native_tensor = torch.tensor

        def cpu_tensor(*args, **kwargs):
            if kwargs.get("device") == "cuda":
                kwargs["device"] = "cpu"
            return native_tensor(*args, **kwargs)

        def cpu_host_optimizer(owner, config, *, ep_group, reduction_device, zero_weight_decay=False):
            return HostEngramOptimizer(owner, config, ep_group=ep_group, reduction_device="cpu",
                                       zero_weight_decay=zero_weight_decay)

        def make_runtime(init):
            with world_engram_rows():
                model = Model()
            model.embedding.weight.requires_grad_(True)
            prepare_fsdp_model([model], init=init, trainable_engram=True, host_engram=True)
            model.dense = torch.nn.Parameter(DTensor.from_local(dense_initial.clone(), mesh, (Shard(0),)))
            model.dense.grad_dtype = torch.float32
            owner = model.embedding._host_engram_owner
            assert model.embedding.ep_group is dist.group.WORLD and model.embedding.expt_dp_group is groups.tp
            assert "embedding.weight" not in dict(model.named_parameters())
            if init is not None:
                assert torch.equal(owner.master, initial[rank * 4:(rank + 1) * 4].float())
            # Emulate the wrapper's resting DTensor storage without CUDA streams.
            wrapper = FullyShardedDataParallelV2.__new__(FullyShardedDataParallelV2)
            torch.nn.Module.__init__(wrapper)
            wrapper.module, wrapper.config = model, transformer
            wrapper.ddp_config = DistributedDataParallelConfig(use_megatron_fsdp=True, megatron_fsdp_version=2)
            base_optimizer = torch.optim.AdamW([model.dense], lr=config.lr)
            cls = make_cpu_fsdp_optimizer(FullyShardedOptimizer, owner_key="ordinary", load_owner_key="ordinary")
            with patch.object(torch, "tensor", cpu_tensor):
                ordinary = cls(base_optimizer, config, None, None, model_chunks=[wrapper])
            ordinary.grad_stats_parallel_group = dist.group.WORLD
            with (
                patch.object(torch.cuda, "current_device", return_value=0),
                patch("qwen_sft.megatron.host_engram_optimizer.HostEngramOptimizer", cpu_host_optimizer),
            ):
                chain = _include_host_optimizer(lambda *_: ordinary, config, [wrapper], native_fsdp=True)
            assert isinstance(chain, FSDPHostEngramOptimizerChain)
            return model, owner, ordinary, chain.chained_optimizers[-1], chain

        def update(model, owner, ordinary, host):
            model.dense.grad = DTensor.from_local(0.4 + dense_initial.float(), mesh, (Shard(0),))
            ordinary.optimizer.step()
            host.zero_grad()
            owner.lookup(torch.tensor([0, 2, 2])).sum().backward()
            host.step_with_ready_grads()

        before = make_runtime(bridge)
        model, owner, ordinary, host, chain = before
        update(*before[:4])
        expected = owner.master.detach().clone()
        state = preprocess_fsdp_dtensor_state_dict(transformer, {
            "model": model.state_dict(), "optimizer": chain.sharded_state_dict({}),
        }, model)
        assert state["optimizer"]["state"] == {}
        chunk, = state["model"]["embedding.weight"].__create_chunk_list__()
        assert chunk.offsets == (rank * 4, 0)
        dcp.save(state, checkpoint_id=directory / "dcp")

        after = make_runtime(None)
        restored, restored_owner, restored_ordinary, restored_host, restored_chain = after
        raw_model = restored.state_dict()
        raw_optimizer = restored_chain.sharded_state_dict({}, is_loading=True)
        load = preprocess_fsdp_dtensor_state_dict(transformer, {
            "model": raw_model, "optimizer": raw_optimizer,
        }, restored)
        dcp.load(load, checkpoint_id=directory / "dcp")
        restored.load_state_dict(raw_model, strict=True)
        assert torch.equal(restored.embedding.weight, model.embedding.weight)
        assert torch.equal(restored_owner.master, expected)
        assert not torch.equal(expected, expected.bfloat16().float())
        restored_chain.load_state_dict(raw_optimizer)
        assert restored_host.state_dict()["step"] == host.state_dict()["step"] == 1
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(restored_host.state_dict()[key], host.state_dict()[key])
        update(*before[:4])
        update(*after[:4])
        assert torch.equal(restored_owner.master, owner.master)
        assert torch.equal(restored.dense.to_local(), model.dense.to_local())
        assert torch.equal(restored_ordinary.optimizer.state[restored.dense]["master_param"],
                           ordinary.optimizer.state[model.dense]["master_param"])
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    _run_distributed(Path(sys.argv[1]))
