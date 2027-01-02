"""Offline checks with the pinned Qwen4 processor, real releases and native Megatron."""

from contextlib import closing
import json
import os
from pathlib import Path

import pytest

from qwen_sft.config import load_run_settings


pytestmark = pytest.mark.skipif(
    os.getenv("QWEN4_DIALOGUE_CPU_CONTRACT") != "1",
    reason="requires the pinned local model, Megatron checkout and dialogue releases",
)
PRESET = Path(__file__).resolve().parents[2] / "configs/run/qwen4_128gpu_dialogue_v121.toml"


def test_qwen4_native_dialogue_recipe(tmp_path):
    from qwen_sft.megatron.recipe import build_recipe

    settings = load_run_settings(PRESET)
    cfg = build_recipe(settings, tmp_path, validate_only=True)
    cfg.validate()
    model = cfg.model.transformer
    assert cfg.model.get_builder_cls().__name__ == "Qwen4ExpVLModelBuilder"
    assert cfg.model.seq_length == 40000
    assert (model.num_moe_experts, model.moe_router_topk, model.expert_model_parallel_size) == (256, 8, 8)
    assert model.moe_expert_capacity_factor is None
    assert model.bf16 and model.fp8 is None
    assert not cfg.optimizer.optimizer_cpu_offload
    assert not cfg.scheduler.override_opt_param_scheduler
    assert not cfg.scheduler.use_checkpoint_opt_param_scheduler
    assert cfg.checkpoint.ckpt_format == "torch_dcp" and not cfg.checkpoint.async_save
    assert cfg.checkpoint.save_optim and cfg.checkpoint.save_rng and cfg.checkpoint.save_rng_state_per_dp_rank


def test_qwen4_real_dialogues_pack_with_independent_positions_and_supervision():
    from qwen_sft.data.dialogue_training import DialogueInputs
    from qwen_sft.sft.action_text import CHAT_END_ID
    from qwen_sft.sft.conversation import IMAGE_TOKEN_ID

    with closing(DialogueInputs(load_run_settings(PRESET))) as inputs:
        samples = []
        for source, row in [(1, 0), (0, 498588), (0, 498589), (0, 498590), (0, 498598)]:
            data = json.loads(inputs.catalogs[source][row]["data"])
            selected = data.get("assistant_loss", [True for m in data["messages"] if m["role"] == "assistant"])
            sample = inputs.fetch(source, row)
            batch = sample.batch
            assert batch.lengths == inputs.measure(source, row)
            mask = batch.loss_mask.bool()
            assert batch.labels[~mask].eq(0).all()
            assert batch.labels[mask].ne(IMAGE_TOKEN_ID).all()
            assert batch.labels[mask].eq(CHAT_END_ID).sum().item() == sum(selected)
            samples.append(sample)
        pack, _ = inputs.collate(samples)

    assert pack.position_ids.shape == (3, 1, 40000)
    assert pack.input_ids.shape == (1, 40000)
    assert (pack.lengths.physical, pack.padding_tokens, len(pack.image_grid_thw)) == (39214, 786, 123)
    assert (pack.lengths.answer, pack.lengths.image) == (7076, 18062)
    offset = 0
    for sample in samples:
        end = offset + sample.batch.lengths.physical
        assert pack.position_ids[:, :, offset].eq(0).all()
        for field in ("input_ids", "labels", "loss_mask"):
            assert getattr(pack, field)[:, offset:end].equal(getattr(sample.batch, field))
        offset = end
    assert pack.loss_mask[:, offset:].eq(0).all()
