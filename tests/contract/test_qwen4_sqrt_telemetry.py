"""Check the actual callback trace and all-reduced telemetry for two packs on two ranks."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from qwen_sft.assets import QWEN4_HF_REVISION
from qwen_sft.data.loader import Candidate, Delivered
from qwen_sft.telemetry import TrainingTelemetry


def _run(rank, directory):
    from qwen_sft.megatron.callbacks import ActionTrainCallback

    root = Path(directory)
    dist.init_process_group("gloo", init_method=(root / "store").as_uri(), rank=rank, world_size=2)
    try:
        packs = (([100, 400], [1600]), ([4, 9], [25]))[rank]
        raw = (([900., 500.], [6400., 1600.]), ([57., 13.], [50., 25.]))[rank]
        weighted = (([50., 30.], [160., 40.]), ([21., 5.], [10., 5.]))[rank]
        pending = []
        for slot, lengths in enumerate(packs):
            candidate = Candidate(slot, rank, 0, 0, slot, slot, 0)

            def record(n, samples=()):
                trace = {"sequence_length": n + 1, "supervised_tokens": n}
                return Delivered(rank, candidate, "key", 0, trace, (), 0, samples)

            pending.append(record(sum(lengths), tuple(record(n) for n in lengths)))
        loader = SimpleNamespace(dp_size=2, grad_accumulation=2, pending=pending, commit_update=lambda it: pending)
        snapshot = {"world_size": 2, "settings": {"model": {"hf_revision": QWEN4_HF_REVISION},
                                                 "data": {"dialogue": {}}, "train": {"loss_weighting": "sqrt"}}}
        telemetry = TrainingTelemetry(root, snapshot, rank=rank, enabled=True)
        reports, weighted_reports = [None], [None]
        callback = ActionTrainCallback(SimpleNamespace(loader=loader), root, None, loss_reports=reports,
                                       weighted_loss_reports=weighted_reports, telemetry=telemetry)
        callback.trace = root / f"rank-{rank}.jsonl"
        context = SimpleNamespace(train_state=SimpleNamespace(iteration=0), skipped_iter=False, grad_norm=1.,
                                  loss_dict={"lm loss": torch.tensor(241. / 80.)},
                                  optimizer=SimpleNamespace(param_groups=[{"lr": 1.e-5}]))
        callback.on_train_step_start(context)
        assert reports == weighted_reports == []
        reports.extend(map(torch.tensor, raw))
        weighted_reports.extend(map(torch.tensor, weighted))
        callback.on_train_step_end(context)
        telemetry.close()
        rows = list(map(json.loads, callback.trace.read_text().splitlines()))
        for row, (ce, tokens), (num, denom) in zip(rows, raw, weighted, strict=True):
            assert row["local_loss_sum"] == ce and row["local_loss_tokens"] == tokens
            assert row["local_weighted_loss_sum"] == num and row["local_loss_weight_sum"] == denom
            assert row["loss"] == pytest.approx(241 / 80)
    finally:
        dist.destroy_process_group()


def test_two_rank_sqrt_loss_and_token_ce_trace(tmp_path, monkeypatch):
    pytest.importorskip("megatron.training")
    monkeypatch.setenv("SWANLAB_MODE", "disabled")
    monkeypatch.delenv("QWEN_SFT_COMPILE_STATS", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.multiprocessing.start_processes(_run, args=(str(tmp_path),), nprocs=2, start_method="fork")
    row = json.loads((tmp_path / "telemetry/steps.jsonl").read_text())
    assert row["train/loss"] == pytest.approx(241 / 80)
    assert row["train/token_loss"] == pytest.approx(7407 / 2138)
    assert row["train/weighted_loss_sum"] == 241.
    assert row["train/loss_weight_sum"] == 80.
    assert row["tokens/supervised"] == 2138
