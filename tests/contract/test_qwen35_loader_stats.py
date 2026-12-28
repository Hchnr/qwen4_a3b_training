import json
from datetime import timedelta
from types import SimpleNamespace

import pytest


def _write_rank_trace(rank, rendezvous, out):
    import torch
    import torch.distributed as dist
    from megatron.training.callbacks import CallbackContext
    from megatron.training.state import TrainState
    from qwen_sft.data.loader import Fetched, TransactionalLoader
    from qwen_sft.data.schedule import SourceSchedule
    from qwen_sft.megatron.callbacks import ActionTrainCallback

    dist.init_process_group("gloo", init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=45))
    try:
        loader = TransactionalLoader(
            SourceSchedule([1]), [[(0, 8), (8, 8)]], lambda c: Fetched(c.index, str(c.index), 0, {}),
            dp_rank=rank, dp_size=2, grad_accumulation=2, fingerprints={"data": "stats"},
            physical_workers=2, prefetch_limit=4, collate=lambda samples: (samples[0].batch, {}),
        )
        context = CallbackContext(model=[torch.nn.Module()], optimizer=SimpleNamespace(param_groups=[{"lr": 0.1}]),
                                  train_state=TrainState(), loss_dict={"lm loss": torch.tensor(1.0)})
        callback = ActionTrainCallback(SimpleNamespace(loader=loader), out, None)
        callback.on_train_start(context)
        for i in range(2):
            context.train_state.iteration = i
            callback.on_train_step_start(context)
            next(loader)
            next(loader)
            callback.on_train_step_end(context)
        loader.close()
    finally:
        dist.destroy_process_group()


def test_each_rank_records_one_loader_stats_entry_per_update(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("megatron.training.callbacks")
    if not torch.distributed.is_gloo_available():
        pytest.skip("Two CPU ranks require Gloo")
    monkeypatch.setenv("QWEN_SFT_LOADER_STATS", "1")
    torch.multiprocessing.spawn(_write_rank_trace, args=((tmp_path / "store").as_uri(), tmp_path), nprocs=2)
    for rank in range(2):
        path = tmp_path / "trace" / f"dp_rank_{rank:05d}.jsonl"
        records = list(map(json.loads, path.read_text().splitlines()))
        assert [r["rank"] for r in records] == [rank] * 4
        assert [r["optimizer_step"] for r in records if "loader_stats" in r] == [1, 2]
        assert ["loader_stats" in r for r in records] == [False, True, False, True]
        for row in records[1::2]:
            stats = row["loader_stats"]
            assert stats["collate_calls"] == stats["future_ready"] + stats["future_not_ready"] == 2
