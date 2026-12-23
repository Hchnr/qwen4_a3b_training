from types import SimpleNamespace

import pytest

from qwen4_train.megatron.recompute import enable_activation_recompute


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
