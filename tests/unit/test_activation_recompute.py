from types import SimpleNamespace

import pytest

from qwen_sft.megatron.recompute import enable_activation_recompute


def test_activation_recompute_keeps_bridge_config_intact():
    base = SimpleNamespace(
        pipeline_model_parallel_size=1, overlap_moe_expert_parallel_comm=False,
        recompute_granularity=None, recompute_method=None, recompute_num_layers=None,
    )
    language = SimpleNamespace(config=base)
    vision = SimpleNamespace(config=base)
    model = SimpleNamespace(config=base, language_model=SimpleNamespace(decoder=language),
                            vision_model=SimpleNamespace(decoder=vision))
    models = [model]

    assert enable_activation_recompute(models) is models
    assert model.config is base
    assert base.recompute_granularity is None
    for stack in (language, vision):
        assert stack.config is not base
        assert stack.config.recompute_granularity == "full"
        assert stack.config.recompute_method == "uniform"
        assert stack.config.recompute_num_layers == 1

    language.config.overlap_moe_expert_parallel_comm = True
    with pytest.raises(ValueError, match="without EP communication overlap"):
        enable_activation_recompute(models)


@pytest.mark.parametrize(("count", "granularity", "method", "layers"), [
    (0, None, None, None),
    (20, "full", "block", 20),
])
def test_decoder_recompute_can_be_reduced_while_vision_recompute_stays_enabled(count, granularity, method, layers):
    base = SimpleNamespace(pipeline_model_parallel_size=1, overlap_moe_expert_parallel_comm=False)
    language = SimpleNamespace(config=base)
    vision = SimpleNamespace(config=base)
    model = SimpleNamespace(language_model=SimpleNamespace(decoder=language),
                            vision_model=SimpleNamespace(decoder=vision))

    enable_activation_recompute([model], decoder_layers=count)

    assert language.config.recompute_granularity == granularity
    assert language.config.recompute_method == method
    assert language.config.recompute_num_layers == layers
    assert vision.config.recompute_granularity == "full"
    assert vision.config.recompute_method == "uniform"


def test_decoder_checkpoint_groups_leave_vision_checkpointing_per_layer():
    base = SimpleNamespace(pipeline_model_parallel_size=1, overlap_moe_expert_parallel_comm=False)
    language = SimpleNamespace(config=base)
    vision = SimpleNamespace(config=base)
    model = SimpleNamespace(language_model=SimpleNamespace(decoder=language),
                            vision_model=SimpleNamespace(decoder=vision))

    enable_activation_recompute([model], decoder_group_size=2)

    assert language.config.recompute_method == vision.config.recompute_method == "uniform"
    assert language.config.recompute_num_layers == 2
    assert vision.config.recompute_num_layers == 1
