"""Pass validated Action58 segment offsets to the native packed GDN path."""

from functools import partial

import torch

from .packing import action58_cpu_offsets

_NATIVE_TORCH_EQUAL = torch.equal


def _equal_with_identity(a, b):
    """Keep packed q/kv offset equality assert free of a device sync."""
    if a is b and a.dtype == torch.int32 and a.layout == torch.strided:
        return True
    return _NATIVE_TORCH_EQUAL(a, b)


def _enable_identity_equal():
    if torch.equal is not _equal_with_identity:
        torch.equal = _equal_with_identity


def _resolve_packed_offsets(native, cu_seqlens_padded, cu_seqlens_actual, total_seq_len, name, cp_size=1):
    if cu_seqlens_padded is None and cp_size == 1:
        if torch.compiler.is_compiling():
            return cu_seqlens_actual
        metadata = action58_cpu_offsets(cu_seqlens_actual)
        if metadata is not None and metadata.total_tokens == total_seq_len:
            return cu_seqlens_actual
    return native(cu_seqlens_padded, cu_seqlens_actual, total_seq_len, name, cp_size=cp_size)


def _fla_with_host_offsets(native, *args, cu_seqlens=None, **kwargs):
    if (
        kwargs.get("cu_seqlens_cpu") is None
        and kwargs.get("chunk_indices") is None
        and kwargs.get("cp_context") is None
    ):
        metadata = action58_cpu_offsets(cu_seqlens)
        if metadata is not None:
            kwargs["cu_seqlens_cpu"] = metadata.cpu
    return native(*args, cu_seqlens=cu_seqlens, **kwargs)


def enable_packed_gdn_metadata(models):
    """Reuse host-side segment metadata for the Qwen4 and dense Qwen3.5 GDN layers."""
    from megatron.bridge.models.qwen.qwen4_exp.modeling.model import Qwen4ExpGatedDeltaNet
    from megatron.core.ssm.gated_delta_net import GatedDeltaNet

    _enable_identity_equal()
    for model in models:
        for module in model.modules():
            if (
                type(module) not in (Qwen4ExpGatedDeltaNet, GatedDeltaNet)
                or module.config.context_parallel_size != 1
            ):
                continue
            module._resolve_cu_seqlens = partial(_resolve_packed_offsets, module._resolve_cu_seqlens)
            if module.gdn_backend == "fla":
                module.gated_delta_rule = partial(_fla_with_host_offsets, module.gated_delta_rule)
    return models
