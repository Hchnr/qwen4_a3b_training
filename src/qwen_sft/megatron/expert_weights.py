"""Reduce FSDP and optimizer parameter overhead without changing TE expert math.

Pack only after checkpoint initialization and expert placement, before FSDP and
optimizer construction. The Qwen4 FSDP2 entry rejects checkpoint saving/loading.
"""

from types import MethodType

import torch


def _packed_views(module):
    # Autograd combines the separate GEMM weight gradients into the ordinary
    # packed parameter. FSDP then accumulates and reduces one tensor per linear.
    return list(module.packed_weight.unbind(0))


@torch.no_grad()
def pack_expert_linear(module):
    if (
        module.single_grouped_weight
        or module.use_bias
        or not module.use_grouped_tensor
        or module.fuse_wgrad_accumulation
        or module.delay_wgrad_compute
    ):
        raise ValueError(
            "Packing requires bias-free BF16 grouped linear without fused/delayed wgrad"
        )
    if hasattr(module, "packed_weight"):
        raise ValueError("Expert linear is already packed")
    weights = [getattr(module, f"weight{i}") for i in range(module.num_gemms)]
    if not weights or any(
        not w.requires_grad or w.dtype != torch.bfloat16 or w.shape != weights[0].shape for w in weights
    ):
        raise ValueError("Packing requires trainable same-shaped BF16 expert weights")
    attrs = dict(vars(weights[0]))
    packed = torch.nn.Parameter(torch.stack(weights))
    for name, value in attrs.items():
        setattr(packed, name, value)
    if hasattr(packed, "partition_dim"):
        packed.partition_dim += 1  # The leading axis now indexes local experts.
    for original, view in zip(weights, packed.unbind(0), strict=True):
        torch._assert_async(
            (original == view).all(), "Packed expert parameter mismatch"
        )
    for i in range(module.num_gemms):
        delattr(module, f"weight{i}")
    module.register_parameter("packed_weight", packed)
    module._get_weight_tensors = MethodType(_packed_views, module)


def pack_expert_weights(layers):
    for layer in layers:
        for module in (layer.mlp.experts.linear_fc1, layer.mlp.experts.linear_fc2):
            pack_expert_linear(module)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    print(f"Packed expert parameters: {len(layers) * 2} linears", flush=True)
