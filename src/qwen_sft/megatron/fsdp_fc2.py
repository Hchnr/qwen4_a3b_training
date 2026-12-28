"""Optional, narrowly scoped nested FSDP ownership for Qwen3.5 FFN down-projections."""
from contextlib import contextmanager
from unittest.mock import patch

import torch


def select_qwen35_fc2(model, positions):
    from megatron.core.extensions.transformer_engine import TERowParallelLinear

    layers = model.language_model.decoder.layers
    if len(layers) != 64:
        raise ValueError("Direct FC2 requires the full native 64-position decoder")
    result = []
    for position in positions:
        layer = layers[position]
        fc2 = layer.mlp.linear_fc2
        if (type(fc2) is not TERowParallelLinear or fc2.tp_size != 1 or fc2.use_bias
                or tuple(fc2.weight.shape) != (4096, 12288) or fc2.weight.dtype != torch.bfloat16
                or tuple(fc2.parameters()) != (fc2.weight,)):
            raise ValueError(f"Expected one bias-free native Qwen3.5 FC2 weight at position {position}")
        result.append((layer, fc2))
    return tuple(result)


@contextmanager
def shard_fc2_before_parent(native, pairs):
    """Insert a child owner before each parent selected by the native wrapper.

    The original wrapper remains responsible for wrapping and scheduling all
    native units. Fail if any requested parent is not visited exactly once.
    """
    original = native.fully_shard
    children = {parent: child for parent, child in pairs}
    if len(children) != len(pairs) or len(set(children.values())) != len(pairs):
        raise ValueError("Expected distinct FFN parents and FC2 children")
    seen = set()

    def shard(module, *args, **kwargs):
        child = children.get(module)
        if child is not None:
            if module in seen:
                raise RuntimeError("An FC2 parent was sharded twice")
            seen.add(module)
            original(child, *args, **kwargs)
        return original(module, *args, **kwargs)

    with patch.object(native, "fully_shard", shard):
        yield
    if seen != set(children):
        raise RuntimeError("The native wrapper did not visit every selected FC2 parent")
