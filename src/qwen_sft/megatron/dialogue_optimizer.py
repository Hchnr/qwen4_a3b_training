"""Apply external dialogue AdamW and vision scheduling through Megatron's optimizer factory."""

from contextlib import contextmanager
from unittest.mock import patch


def configure_dialogue_optimizer(optimizer, scheduler, train):
    if optimizer.optimizer != "adam" or not optimizer.decoupled_weight_decay:
        raise ValueError("External dialogue requires Megatron AdamW")
    for name in ("adam_beta1", "adam_beta2", "adam_eps", "weight_decay"):
        if (value := getattr(train, name)) is not None:
            setattr(optimizer, name, value)
    if train.lr_decay_style is not None:
        scheduler.lr_decay_style = train.lr_decay_style
    if train.weight_decay is not None:
        scheduler.weight_decay_incr_style = "constant"
        scheduler.start_weight_decay = scheduler.end_weight_decay = train.weight_decay
    if train.vision_lr is not None:
        # Megatron's warmup start is shared by all groups; zero preserves the
        # same vision-to-language multiplier throughout warmup and decay.
        scheduler.lr_warmup_init = 0.0
        # The native scheduler override rewrites every non-decoupled group's
        # bounds to the language LR after load. Require the same schedule on
        # resume and preserve the distinct bounds in the optimizer checkpoint.
        scheduler.override_opt_param_scheduler = False
        scheduler.use_checkpoint_opt_param_scheduler = False


def _dialogue_overrides(model_chunks, config, overrides, *, vision_lr, weight_decay_all_params):
    from megatron.core.optimizer import get_standard_config_overrides
    from megatron.core.optimizer.optimizer_config import ParamKey, ParamPredicate
    from megatron.core.utils import unwrap_model

    result = dict(get_standard_config_overrides(config) if overrides is None else overrides)
    if weight_decay_all_params:
        # Remove native bias/normalization exclusions while preserving other
        # overrides. Unexpected mixed decay overrides must not be hidden.
        for key, override in tuple(result.items()):
            if "wd_mult" in override:
                if set(override) != {"wd_mult"}:
                    raise ValueError("External dialogue cannot override a mixed parameter decay rule")
                del result[key]
    if vision_lr is not None:
        if len(model_chunks) != 1:
            raise ValueError("Dialogue vision LR requires a single complete VL model stage")
        wrapper = model_chunks[0]
        model = unwrap_model(wrapper)
        vision = getattr(model, "vision_model", None)
        if vision is None:
            raise ValueError("The dialogue model does not contain a vision tower")
        vision_ids = {id(param) for param in vision.parameters() if param.requires_grad}
        all_ids = {id(param) for param in wrapper.parameters() if param.requires_grad}
        if not vision_ids or not vision_ids < all_ids:
            raise ValueError("Failed to identify separate vision and language optimizer parameter groups")
        if any("max_lr" in override or "min_lr" in override or "lr_mult" in override
               for override in result.values()):
            raise ValueError("Dialogue vision LR conflicts with an existing parameter LR override")
        key = ParamKey(predicate=ParamPredicate(
            name="qwen_sft_dialogue_vision", fn=lambda param: id(param) in vision_ids,
        ))
        result[key] = {"max_lr": vision_lr, "min_lr": vision_lr * (config.min_lr / config.lr)}
    return result


@contextmanager
def dialogue_optimizer_groups(train):
    from megatron.core.optimizer import USING_PYTORCH_OPTIMIZER
    from megatron.training import training

    factory = training.get_megatron_optimizer

    def get_optimizer(config, model_chunks, *, config_overrides=None, **kwargs):
        if USING_PYTORCH_OPTIMIZER or config.optimizer_cpu_offload:
            raise RuntimeError("External dialogue requires a fused GPU AdamW implementation")
        overrides = _dialogue_overrides(
            model_chunks, config, config_overrides, vision_lr=train.vision_lr,
            weight_decay_all_params=train.weight_decay_all_params,
        )
        optimizer = factory(config, model_chunks, config_overrides=overrides, **kwargs)
        groups = [group for group in optimizer.param_groups if group["params"]]
        if train.vision_lr is not None:
            endpoints = {(config.lr, config.min_lr), (train.vision_lr, train.vision_lr * (config.min_lr / config.lr))}
            if {(group["max_lr"], group["min_lr"]) for group in groups} != endpoints:
                raise RuntimeError("Native optimizer did not preserve dialogue vision/language LR groups")
        if train.weight_decay_all_params and any(group.get("wd_mult") != 1.0 for group in groups):
            raise RuntimeError("Native optimizer unexpectedly excluded parameters from dialogue weight decay")
        return optimizer

    with patch.object(training, "get_megatron_optimizer", get_optimizer):
        yield
