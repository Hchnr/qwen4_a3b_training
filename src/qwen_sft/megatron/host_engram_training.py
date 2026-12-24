"""Attach the host Engram owner to native DDP normalization and optimizer scheduling."""

from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import torch


def _scale_gradients(native, host_gradient, scaling):
    native(scaling)
    host_gradient.mul_(float(scaling))


def _include_host_optimizer(native, config, model_chunks, *args, **kwargs):
    from megatron.core.optimizer.optimizer import ChainedOptimizer
    from megatron.core.utils import unwrap_model

    from .host_engram_optimizer import HostEngramOptimizer

    wrapper, = model_chunks
    model = unwrap_model(wrapper)
    embedding, = (
        module for module in model.modules() if getattr(module, "_host_engram_owner", None) is not None
    )
    owner = embedding._host_engram_owner
    optimizer = native(config, model_chunks, *args, **kwargs)
    wrapper.scale_gradients = partial(_scale_gradients, wrapper.scale_gradients, owner.gradient)
    host_optimizer = HostEngramOptimizer(
        owner, config, ep_group=embedding.ep_group,
        reduction_device=torch.device("cuda", torch.cuda.current_device()),
    )
    children = optimizer.chained_optimizers if isinstance(optimizer, ChainedOptimizer) else [optimizer]
    return ChainedOptimizer([*children, host_optimizer])


@contextmanager
def host_engram_training():
    from megatron.core.optimizer import optimizer as optimizer_module
    from megatron.training import training

    from .host_engram_optimizer import clip_host_engram_gradients

    with (
        patch.object(training, "get_megatron_optimizer",
                     partial(_include_host_optimizer, training.get_megatron_optimizer)),
        patch.object(optimizer_module, "clip_grad_by_total_norm_fp32",
                     partial(clip_host_engram_gradients, optimizer_module.clip_grad_by_total_norm_fp32)),
    ):
        yield
