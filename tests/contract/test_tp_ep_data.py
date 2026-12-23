"""Ensure TP peers share the logical batch and keep distinct rank evidence."""

import json
import os
from types import SimpleNamespace

import pytest


pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN_MEGATRON_CPU_CONTRACT") != "1",
    reason="set QWEN_MEGATRON_CPU_CONTRACT=1 with the pinned Megatron checkout on PYTHONPATH",
)


def test_tp_batch_checks_each_dp_stream_before_model_collectives(monkeypatch):
    from qwen_sft.megatron import provider

    trace = {"input_ids_hash": "tokens", "labels_hash": "labels", "mask_hash": "mask",
             "pixels_hash": "pixels", "grid": [[1, 2, 2]], "segment_lengths": [3, 5]}
    record = SimpleNamespace(global_id=5, samples=(), key="sample", trace=trace)
    runtime = SimpleNamespace(loader=SimpleNamespace(dp_size=2, dp_rank=0, pending=(record,)))
    mismatched = False

    def gather(target, local):
        rank, identity = local
        assert rank == 0 and identity == (5, ("sample",), tuple(trace.values()))
        other = (5, ("other",), tuple(trace.values()))
        different_boundaries = (5, ("sample",), (*tuple(trace.values())[:-1], [4, 4]))
        target[:] = [(0, identity), (0, different_boundaries if mismatched else identity), (1, other), (1, other)]

    monkeypatch.setattr(provider.dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(provider.dist, "all_gather_object", gather)
    provider.check_tensor_parallel_batch(runtime, 2)
    mismatched = True
    with pytest.raises(RuntimeError, match="different Action58 microbatches"):
        provider.check_tensor_parallel_batch(runtime, 2)


@pytest.mark.parametrize("fsdp_v1", [False, True])
def test_tp_peers_record_distinct_ep_owner_evidence(tmp_path, monkeypatch, fsdp_v1):
    import torch
    from megatron.core.distributed.fsdp.mcore_fsdp_adapter import FullyShardedDataParallelV1
    from megatron.core.distributed.fsdp.src.megatron_fsdp import MegatronFSDP
    from megatron.core.transformer.module import Float16Module
    from megatron.training.callbacks import CallbackContext
    from megatron.training.state import TrainState

    from qwen_sft.data.loader import Fetched, TransactionalLoader
    from qwen_sft.data.schedule import SourceSchedule
    from qwen_sft.megatron.callbacks import ActionTrainCallback

    for tp_rank in (0, 1):
        model = torch.nn.Module()
        model.pg_collection = SimpleNamespace(tp=SimpleNamespace(rank=lambda: tp_rank, size=lambda: 2))
        wrapped = model
        if fsdp_v1:
            model.vision_model = torch.nn.Linear(1, 1)
            # The real wrapper constructors require CUDA and process groups.
            # Preserve the training wrapper types and their nesting on CPU.
            for cls in (Float16Module, MegatronFSDP, FullyShardedDataParallelV1):
                wrapper = cls.__new__(cls)
                torch.nn.Module.__init__(wrapper)
                wrapper.module = wrapped
                wrapped = wrapper
        loader = TransactionalLoader(
            SourceSchedule([1]), [[(0, 8)]],
            lambda candidate: Fetched(None, f"window-{candidate.index}", 0, {}),
            dp_rank=0, dp_size=1, grad_accumulation=1, fingerprints={"dataset": "tp-test"},
        )
        context = CallbackContext(
            model=[wrapped], optimizer=SimpleNamespace(param_groups=[{"lr": 0.01}]), train_state=TrainState(),
            loss_dict={"lm loss": torch.tensor(1.0)},
        )
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: tp_rank + 1)
        monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: tp_rank + 1)
        callback = ActionTrainCallback(SimpleNamespace(loader=loader), tmp_path, None)
        callback.on_train_start(context)
        callback.on_train_step_start(context)
        next(loader)
        if fsdp_v1:
            model.vision_model(torch.ones(1))
        callback.on_train_step_end(context)
        callback.on_train_end(context)
        assert loader.save_state()["iteration"] == 1

    primary = tmp_path / "trace" / "dp_rank_00000.jsonl"
    peer = tmp_path / "trace" / "tp_rank_00001" / "dp_rank_00000.jsonl"
    main_row, peer_row = (json.loads(path.read_text()) for path in (primary, peer))
    assert main_row["key"] == peer_row["key"]
    assert (main_row["cuda_peak_allocated"], peer_row["cuda_peak_allocated"]) == (1, 2)
    assert (tmp_path / "parameters_dp_rank_00000.json").is_file()
    assert (tmp_path / "parameters_dp_rank_00000_tp_rank_00001.json").is_file()
    if fsdp_v1:
        assert main_row["vision_forwards"] == peer_row["vision_forwards"] == 1
        assert main_row["parameter_probes"]["vision"]["name"] == "vision_model.weight"
