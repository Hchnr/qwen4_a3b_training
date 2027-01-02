import json
from dataclasses import replace
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from qwen_sft.config import load_run_settings
from qwen_sft.data.bfd import open_bfd_plan
from tools import prepare_dialogue_plan


RUN_CONFIG = Path(__file__).resolve().parents[2] / "configs/run/qwen4_128gpu_dialogue_v121.toml"


@pytest.mark.parametrize(("template", "expected"), [
    (RUN_CONFIG, 3211),
    (RUN_CONFIG.with_name("qwen38_64gpu_dialogue_v15.toml"), 1070),
])
def test_dialogue_lr_horizon_uses_packed_steps_for_each_recipe(tmp_path, template, expected):
    result = dict(plan=str(tmp_path / "plan"), plan_sha256="f" * 64,
                  updates=3211, epoch_boundaries=[1070, 2141, 3211])
    output = tmp_path / "train.toml"
    prepare_dialogue_plan.write_training_config(template, load_run_settings(template), result, output)
    train = load_run_settings(output).train
    assert train.train_iters == 3211
    assert train.lr_decay_iters == expected


def test_qwen4_dialogue_preset_maps_full_gpu_sft_to_128_ranks():
    settings = load_run_settings(RUN_CONFIG)
    assert settings.model.is_qwen4 and settings.model.trainable == "all"
    assert settings.model.ple_embedding_sharding == "world"
    assert settings.train.loss_weighting == "sqrt"
    assert settings.parallel.torch_fsdp2 and settings.train.torch_fsdp2_hybrid_shard
    assert settings.parallel.ep == 8
    assert settings.ordinary_dp_size(128) == 128
    assert settings.gradient_accumulation(128) == 7
    assert settings.sft.sequence_length == 40000
    assert settings.sft.max_sequence_length == 32768
    assert settings.train.save_interval == 50
    assert settings.train.checkpoint_keep_last == 3
    assert settings.train.checkpoint_keep_every == 1000
    assert settings.data.dialogue.plan is None
    assert settings.train.lr == 2e-5 and settings.train.min_lr == 2e-7
    assert settings.train.lr_decay_style == "cosine" and settings.train.vision_lr == 2e-6
    assert settings.train.warmup_iters == 100
    with pytest.raises(ValueError, match="at least two full EP8 nodes"):
        settings.ordinary_dp_size(8)

    with pytest.raises(ValueError, match="Qwen4 dialogue requires EP8"):
        replace(settings, parallel=replace(settings.parallel, ep=1)).validate()


def test_sqrt_loss_is_explicit_and_part_of_the_dialogue_run_identity():
    settings = load_run_settings(RUN_CONFIG)
    token = replace(settings, train=replace(settings.train, loss_weighting="token"))
    assert token.fingerprint != settings.fingerprint
    assert "loss_weighting" not in token.snapshot_dict()["train"]
    assert settings.snapshot_dict()["train"]["loss_weighting"] == "sqrt"
    with pytest.raises(ValueError, match="loss_weighting"):
        replace(settings, train=replace(settings.train, loss_weighting="sample")).validate()
    dense = load_run_settings(RUN_CONFIG.with_name("qwen38_64gpu_dialogue_v15.toml"))
    assert dense.train.loss_weighting == "token"
    with pytest.raises(ValueError, match="sqrt loss requires"):
        replace(dense, train=replace(dense.train, loss_weighting="sqrt")).validate()


def test_qwen4_dialogue_full_shard_keeps_ep8_and_data_topology():
    settings = load_run_settings(RUN_CONFIG)
    full = load_run_settings(RUN_CONFIG.with_name("qwen4_128gpu_dialogue_v121_fullshard.toml"))
    full.validate()
    assert full == replace(settings, train=replace(
        settings.train, torch_fsdp2_hybrid_shard=False, fused_expert_activation=True,
    ))
    assert full.train.decoder_recompute_group_size == 4
    assert full.ordinary_dp_size(128) == 128
    assert full.gradient_accumulation(128) == 7
    assert full.fingerprint != settings.fingerprint
    with pytest.raises(ValueError, match="at least two full EP8 nodes"):
        full.ordinary_dp_size(8)
    with pytest.raises(ValueError, match="Qwen4 dialogue requires EP8"):
        replace(full, parallel=replace(full.parallel, ep=16)).validate()
    with pytest.raises(ValueError, match="default forward reshard policy"):
        replace(full, train=replace(full.train, torch_fsdp2_forward_reshard_size=8)).validate()


def test_qwen4_hsdp16_preserves_dialogue_limits_and_recompute():
    base = load_run_settings(RUN_CONFIG)
    preset = load_run_settings(RUN_CONFIG.with_name("qwen4_128gpu_dialogue_v121_hsdp16.toml"))
    assert preset == replace(
        base, sft=replace(base.sft, pack_token_budget=33792),
        train=replace(base.train, torch_fsdp2_dense_shard_size=16, fused_expert_activation=True),
    )


@pytest.mark.parametrize("size", [16, 32])
def test_qwen4_dialogue_ordinary_shard_size_is_independent_of_expert_sharding(size):
    base = load_run_settings(RUN_CONFIG)
    settings = replace(base, train=replace(base.train, torch_fsdp2_dense_shard_size=size))
    settings.validate()
    assert settings.ordinary_dp_size(128) == 128
    assert settings.gradient_accumulation(128) == 7
    assert settings.snapshot_dict()["train"]["torch_fsdp2_dense_shard_size"] == size
    assert settings.parallel.ep == 8 and settings.train.decoder_recompute_group_size == 4
    with pytest.raises(ValueError, match="shard size must divide"):
        settings.ordinary_dp_size(40)
    with pytest.raises(ValueError, match="whole EP8 nodes"):
        replace(settings, train=replace(settings.train, torch_fsdp2_dense_shard_size=12)).validate()
    with pytest.raises(ValueError, match="dialogue HSDP"):
        replace(settings, train=replace(settings.train, torch_fsdp2_hybrid_shard=False)).validate()


def test_qwen4_length_index_only_quarantines_measured_overlength(tmp_path):
    from qwen_sft.data.dialogue_qwen4 import DialogueTooLong

    settings = load_run_settings(RUN_CONFIG)

    def measure(source, row):
        if row == 1:
            raise DialogueTooLong(33001, 32768)
        if row == 2:
            raise OSError("media missing")
        return SimpleNamespace(physical=1040, answer=512, image=20)

    inputs = SimpleNamespace(settings=settings, catalogs=[range(2)], identity={"fixture": 1}, measure=measure)
    for _ in range(2):
        report = prepare_dialogue_plan.index(inputs, tmp_path, 0, 1)
        assert report["sources"][0]["overlength"] == 1
    with np.load(next(tmp_path.glob("*.npz"))) as shard:
        assert shard["lengths"].tolist() == [1040, 33001]
    with pytest.raises(ValueError, match="source 0, row 2: media missing"):
        prepare_dialogue_plan._measure_rows(inputs, 0, 0, 3, {})
    with pytest.raises(ValueError, match="index Qwen4 afresh"):
        prepare_dialogue_plan._measure_action_reference(inputs, 0, 1, tmp_path)
    with pytest.raises(ValueError, match="scan Qwen4 lengths afresh"):
        prepare_dialogue_plan._read_vqa_review(inputs, tmp_path)


def test_qwen4_rejects_27b_plan_before_megatron_or_output_creation(tmp_path, monkeypatch):
    from qwen_sft import train
    from qwen_sft.assets import QWEN38_HF_REVISION

    settings = load_run_settings(RUN_CONFIG)
    manifest = json.dumps({
        "schema": "qwen-sft-external-bfd-v1", "epochs": [101], "updates": 101,
        "identity": {"model_revision": QWEN38_HF_REVISION},
    }).encode()
    (tmp_path / "plan.json").write_bytes(manifest)
    dialogue = replace(settings.data.dialogue, plan=str(tmp_path), plan_sha256=hashlib.sha256(manifest).hexdigest())
    settings = replace(settings, data=replace(settings.data, dialogue=dialogue))
    monkeypatch.setattr(train, "load_run_settings", lambda _: settings)
    monkeypatch.setattr("sys.argv", ["train", "--config", str(RUN_CONFIG), "--init", str(tmp_path),
                                     "--out", str(tmp_path / "run")])
    with pytest.raises(ValueError, match="measured with its own processor"):
        train.main()
    assert not (tmp_path / "run").exists()


def test_qwen4_plan_preserves_lengths_and_requires_explicit_overlength_exclusion(tmp_path):
    template = tmp_path / "indexing.toml"
    template.write_text(
        f"include = [{json.dumps(str(RUN_CONFIG))}]\n[train]\nglobal_batch_size = 16\nwarmup_iters = 1\n"
    )
    settings = load_run_settings(template)
    source_lengths = ([40001] + [22000] * 64, [22000] * 16)
    inputs = SimpleNamespace(
        settings=settings, identity={"model_revision": settings.model.hf_revision}, catalogs=source_lengths,
    )
    index = tmp_path / "index"
    index.mkdir()
    for source, values in enumerate(source_lengths):
        filename, start, stop = prepare_dialogue_plan._part(index, len(values), source, 0, 1)
        np.savez(filename, lengths=np.asarray(values, dtype=np.int32), has_image=np.ones(len(values), dtype=np.bool_),
                 metadata=json.dumps({"identity": inputs.identity, "start": start, "stop": stop}))

    plan_path = tmp_path / "plan"
    with pytest.raises(ValueError, match="explicitly select --exclude-overlength"):
        prepare_dialogue_plan.build(inputs, index, 1, plan_path, 16, 2, None)
    assert not plan_path.exists()
    result = prepare_dialogue_plan.build(inputs, index, 1, plan_path, 16, 2, None, exclude_overlength=True)
    assert result["overlength_exclusions"] == [1, 0]
    assert result["epoch_boundaries"] == [5, 10]
    assert result["counts_per_epoch"] == [64, 16]
    plan = open_bfd_plan(plan_path, identity=inputs.identity, dp_size=16, accumulation=1, budget=40000,
                         expected_sha256=result["plan_sha256"])
    assert plan.meta["excluded_rows"] == [[0], []]
    assert np.all(plan.docs[plan.docs[:, 0] == 0, 1] != 0)
    output = tmp_path / "train.toml"
    prepare_dialogue_plan.write_training_config(template, settings, result, output)
    generated = load_run_settings(output)
    assert generated.data.dialogue.plan == str(plan_path)
    assert generated.data.dialogue.plan_sha256 == plan.sha256
    assert generated.train.train_iters == 10
    assert generated.train.lr_decay_iters == 10


def test_balanced_three_epoch_training_uses_the_pinned_dialogue_plan():
    run = load_run_settings(RUN_CONFIG.with_name("qwen4_128gpu_dialogue_balanced_3ep.toml"))
    base = load_run_settings(RUN_CONFIG.with_name("qwen4_128gpu_dialogue_v121_hsdp16.toml"))
    dialogue = run.data.dialogue
    assert str(dialogue.plan) == "/share-mixed/project/liyue/Project/Qwen4-35A3-balanced/balanced-3ep/plan"
    assert dialogue.plan_sha256 == "2fdbde16c633a12e51b795da60cf045025fffd6a97208150340e8ae94ec629ad"
    assert run == replace(
        base,
        data=replace(base.data, dialogue=replace(
            base.data.dialogue, plan=dialogue.plan, plan_sha256=dialogue.plan_sha256,
        )),
        train=replace(base.train, torch_fsdp2_dense_shard_size=32, train_iters=3801, lr_decay_iters=3801),
    )
    assert run.train.loss_weighting == "sqrt"
    assert run.gradient_accumulation(128) == 7


def test_production_fast_preset_keeps_the_measured_workload_and_schedule():
    base = load_run_settings(RUN_CONFIG.with_name("qwen4_128gpu_dialogue_balanced_3ep.toml"))
    fast = load_run_settings(RUN_CONFIG.with_name("qwen4_128gpu_dialogue_balanced_3ep_fast.toml"))
    assert fast == replace(base, train=replace(
        base.train, static_packed_qsa=True, triton_hc_write=True, joint_hc_projection=True,
        fused_hc_grad=True, triton_gdn_output=True, strided_gdn_gate=True, fused_gdn_layout=True,
        fused_vision_absolute_rope=True, moe_use_grouped_tensor=True,
        torch_fsdp2_retain_expert_layers=8, torch_fsdp2_accumulate_expert_gradients=True,
        torch_fsdp2_retain_dense_layers=8,
    ))
    assert fast.model.trainable == "all" and not fast.model.freeze_ngram_embeddings
    assert fast.train.decoder_recompute_group_size == 4
    assert (fast.train.save_interval, fast.train.checkpoint_keep_last, fast.train.checkpoint_keep_every) == (50, 3, 1000)
    assert not fast.train.balance_dialogue_packs and not fast.train.torch_fsdp2_expert_prefetch
