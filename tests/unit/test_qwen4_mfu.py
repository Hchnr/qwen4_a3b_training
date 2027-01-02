import pytest

from qwen_sft.megatron.mfu import _component_flops, _step_geometry


def test_qwen4_flops_exclude_padding_and_keep_sample_and_frame_boundaries():
    samples = [
        {"sequence_length": 4, "vision_tokens": 2, "grid": [[2, 2, 2]]},
        {"sequence_length": 7, "vision_tokens": 2, "grid": [[1, 2, 4]]},
    ]
    row = {"iteration": 5, "sequence_length": 11, "samples": samples}
    padded = dict(row, physical_sequence_length=16, segment_lengths=[4, 7, 5])
    geometry = _step_geometry([padded], dense_limit=10, merge_unit=4)[5]
    assert geometry == {
        "language_positions": 11, "language_causal_pairs": 38,
        "vision_raw_patches": 16, "vision_noncausal_pairs": 96, "vision_merged_tokens": 4,
    }
    assert _step_geometry([row | {"segment_lengths": [4, 7]}], dense_limit=10, merge_unit=4)[5] == geometry

    coefficients = {"qsa_core": 2, "gdn": 3, "vision_patch_linears": 5, "vision_core": 7, "vision_merger": 11}
    assert _component_flops(coefficients, geometry) == {
        "qsa_core": 76, "gdn": 33, "vision_patch_linears": 80, "vision_core": 672, "vision_merger": 44,
    }


def test_qwen4_dense_estimator_rejects_long_qsa_segments():
    row = {
        "iteration": 5, "sequence_length": 8, "vision_tokens": 1, "grid": [[1, 2, 2]],
        "physical_sequence_length": 12, "segment_lengths": [12],
    }
    with pytest.raises(ValueError, match="Sparse QSA padding"):
        _step_geometry([row], dense_limit=10, merge_unit=4)
    with pytest.raises(ValueError, match="Sparse QSA documents"):
        _step_geometry([dict(row, sequence_length=11)], dense_limit=10, merge_unit=4)


def test_text_only_compact_head_counts_only_supervised_rows():
    row = dict(iteration=1, sequence_length=8, supervised_tokens=3, grid=[], vision_tokens=0)
    geometry = _step_geometry([row], 10, 4, supervised_output=True)[1]
    coefficients = {"lm_head": 10, "gdn": 2, "vision_core": 5}
    assert _component_flops(coefficients, geometry) == {"lm_head": 30, "gdn": 16, "vision_core": 0}
    full = _step_geometry([row], 10, 4)[1]
    assert _component_flops(coefficients, full)["lm_head"] == 80


@pytest.mark.parametrize("length", [1, 3, 4, 5, 2047, 2048, 2049, 2050, 2051, 2052, 2053, 32768])
def test_sparse_qsa_counts_complete_blocks_and_incomplete_tail(length):
    from qwen_sft.megatron.mfu import _qsa_pairs

    expected = sum(min(j // 4, 512) * 4 + j % 4 for j in range(1, length + 1))
    assert _qsa_pairs(length, ratio=4, budget=2048) == expected


def _dialogue_run(tmp_path, monkeypatch, *, compact, broken=False):
    import json
    from collections import Counter

    from qwen_sft.assets import QWEN4_HF_REVISION
    from qwen_sft.megatron import mfu
    from qwen_sft.telemetry import TrainingTelemetry

    monkeypatch.setenv("SWANLAB_MODE", "disabled")
    monkeypatch.setenv("QWEN_SFT_PEAK_BF16_TFLOPS", "989.4")
    coefficients = {"lm_head": 17, "qsa_core": 13, "gdn": 11, "vision_core": 7, "vision_patch_linears": 3}
    monkeypatch.setattr(mfu, "qwen4_coefficients", lambda *args: coefficients)
    snapshot = {"gradient_accumulation": 2, "world_size": 2, "settings": {
        "model": {"hf_revision": QWEN4_HF_REVISION}, "data": {"dialogue": {"plan_sha256": "plan"}},
        "train": {"global_batch_size": 4, "supervised_output": compact},
        "sft": {"max_sequence_length": 4096, "pack_token_budget": 5000}}}
    (tmp_path / "run_config.json").write_text(json.dumps(snapshot))
    (tmp_path / "trace").mkdir()
    telemetry = TrainingTelemetry(tmp_path, snapshot, enabled=True, model=snapshot["settings"]["model"])
    for step, elapsed in ((1, 10.), (2, 2.), (3, 3.)):
        counts = Counter()
        for rank in range(2):
            rows = []
            for slot in range((step - 1) * 2, step * 2):
                samples = [
                    dict(sequence_length=4096, supervised_tokens=32, vision_tokens=12, grid=[[3, 4, 4]]),
                    dict(sequence_length=12, supervised_tokens=3, vision_tokens=0, grid=[]),
                ]
                row = dict(iteration=step, optimizer_step=step, rank=rank, global_id=slot, bfd_pack=slot * 2 + rank,
                           bfd_plan_sha256="plan", samples=samples, num_questions=2, segment_lengths=[4096, 12, 892],
                           sequence_length=4108, padding_tokens=892, physical_sequence_length=5000,
                           supervised_tokens=35, vision_tokens=12)
                if broken and rank == 1 and slot == 3:
                    row["bfd_plan_sha256"] = "other"
                rows.append(row)
            with (tmp_path / "trace" / f"dp_rank_{rank:05d}.jsonl").open("a") as out:
                for row in rows:
                    out.write(json.dumps(row) + "\n")
            counts.update(telemetry.local_counts(rows))
        telemetry.record_step(step, metrics_inputs=dict(
            loss=1., grad_norm=1., learning_rate=2e-5, physical_tokens=counts["physical_tokens"],
            nonpadding_tokens=counts["tokens"], supervised_tokens=counts["supervised_tokens"],
            elapsed_seconds=elapsed, world_size=2, geometry=dict(counts),
        ))
        telemetry.flush_step(megatron_tflops_per_gpu=600.)
    telemetry.close()
    return list(map(json.loads, (tmp_path / "telemetry/steps.jsonl").read_text().splitlines()))


@pytest.mark.parametrize("compact", [False, True])
def test_online_and_replayed_dialogue_mfu_agree(tmp_path, monkeypatch, compact):
    from qwen_sft.megatron.mfu import replay_dialogue_mfu

    rows = _dialogue_run(tmp_path, monkeypatch, compact=compact)
    # Each dialogue resets block alignment. Video attention is per frame, not across time.
    pairs = sum(min(j // 4, 512) * 4 + j % 4 for length in (4096, 12) for j in range(1, length + 1))
    flops = 4 * (13 * pairs + 11 * 4108 + 17 * (35 if compact else 4108) + 7 * 3 * 16**2 + 3 * 48)
    for row in rows:
        assert row["mfu/incomplete"] == 0
        assert "mfu/model_percent" not in row
        assert row["mfu/count/language_causal_pairs"] == 4 * pairs
        assert row["mfu/count/vision_noncausal_pairs"] == 4 * 3 * 16**2
        assert row["flops/useful_total"] == flops
        assert row["mfu/useful_percent"] == pytest.approx(100 * flops / (row["elapsed_seconds"] * 2 * 989.4e12))
    result = replay_dialogue_mfu(tmp_path, warmup_steps=1)
    assert list(result["step_results"]) == [2, 3]
    assert result["useful_mfu_percent"] == pytest.approx(100 * 2 * flops / (5 * 2 * 989.4e12))
    assert result["nonpadding_tokens_per_second"] == pytest.approx(2 * 4 * 4108 / 5)


def test_incomplete_rank_disables_dialogue_mfu_and_replay_rejects_bad_plan(tmp_path, monkeypatch):
    from qwen_sft.megatron.mfu import replay_dialogue_mfu

    rows = _dialogue_run(tmp_path, monkeypatch, compact=False, broken=True)
    assert rows[1]["mfu/incomplete"] == 1
    assert "mfu/model_percent" not in rows[1] and "mfu/useful_percent" not in rows[1]
    assert rows[1]["nonpadding_tokens_per_second"] == 4 * 4108 / 2
    with pytest.raises(ValueError, match="pinned pack"):
        replay_dialogue_mfu(tmp_path, warmup_steps=1)


@pytest.mark.parametrize("bad_model,bad_train", [
    ({"mtp": True}, {}), ({}, {"fp8": "hybrid"}), ({}, {"fp8_param": True}), ({}, {"precision": "fp16"}),
])
def test_qwen4_mfu_rejects_unaccounted_precision_and_mtp(tmp_path, bad_model, bad_train):
    from qwen_sft.assets import MEGATRON_REVISION, QWEN4_HF_REVISION
    from qwen_sft.megatron.mfu import qwen4_coefficients

    snapshot = {"megatron_revision": MEGATRON_REVISION, "settings": {
        "model": {"hf_revision": QWEN4_HF_REVISION, "trainable": "all", "mtp": False, **bad_model},
        "train": {"precision": "bf16", **bad_train},
    }}
    with pytest.raises(ValueError, match="pinned BF16"):
        qwen4_coefficients(tmp_path, snapshot)
