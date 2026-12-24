"""Keep Engram's FP32 owner shard on the host and stage only requested rows."""

from functools import partial

import torch
from torch.nn import functional as F


class HostEngramOwner:
    """Own an FP32 master, a dense FP32 gradient, and the legacy BF16 save buffer."""

    def __init__(self, weight):
        if weight.ndim != 2 or weight.dtype != torch.bfloat16 or weight.is_meta:
            raise ValueError("Host Engram requires a materialized BF16 owner row shard")
        self.checkpoint_weight = weight.detach().cpu()
        self.master = torch.nn.Parameter(self.checkpoint_weight.float())
        self.gradient = torch.zeros_like(self.master)

    def lookup(self, row_ids):
        return _LookupHostRows.apply(row_ids, self.master, self)

    @torch.no_grad()
    def refresh_checkpoint_weight(self):
        self.checkpoint_weight.copy_(self.master)

    @torch.no_grad()
    def restore_checkpoint_weight(self, weight):
        if weight is not self.checkpoint_weight:
            self.checkpoint_weight.copy_(weight)
        self.master.copy_(self.checkpoint_weight)


class _LookupHostRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, row_ids, master, owner):
        requests = row_ids.flatten().cpu()
        owner_rows, inverse = requests.unique(sorted=True, return_inverse=True)
        compact_ids = inverse.reshape_as(row_ids).to(row_ids.device)
        weights = master.index_select(0, owner_rows).bfloat16().to(row_ids.device)
        ctx.save_for_backward(owner_rows, compact_ids)
        ctx.owner = owner
        return F.embedding(compact_ids, weights)

    @staticmethod
    def backward(ctx, grad_output):
        owner_rows, compact_ids = ctx.saved_tensors
        if owner_rows.numel():
            # Match the native BF16 reduction for repeated IDs in each microbatch
            # before accumulating into the dense FP32 owner gradient.
            compact_grad = torch.ops.aten.embedding_dense_backward(
                grad_output, compact_ids, owner_rows.numel(), -1, False,
            )
            ctx.owner.gradient.index_add_(0, owner_rows, compact_grad.cpu().float())
        return None, None, None


def _apply_with_host_weight(embedding, native_apply, operation, recurse=True):
    def preserve_weight(tensor):
        return tensor if tensor is embedding.weight else operation(tensor)

    return native_apply(preserve_weight, recurse=recurse)


def _refresh_for_sharded_state_dict(owner, native, *args, **kwargs):
    owner.refresh_checkpoint_weight()
    return native(*args, **kwargs)


def _refresh_model_weight(module, _prefix, _keep_vars):
    module._host_engram_owner.refresh_checkpoint_weight()


def _restore_model_weight(module, _incompatible_keys):
    owner = module._host_engram_owner
    owner.restore_checkpoint_weight(module.weight)
    module.weight = owner.checkpoint_weight


def enable_host_engram(models):
    """Move the trainable owner rows out of DDP while keeping the checkpoint key."""
    from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding

    model, = models
    embedding, = (module for module in model.modules() if isinstance(module, FrozenEPNgramEmbedding))
    if not embedding.weight.requires_grad or embedding.expt_dp_group.size() != 1:
        raise ValueError("Host Engram requires trainable rows and one independent owner per shard")
    owner = HostEngramOwner(embedding.weight)
    del embedding.weight
    # The legacy Megatron sharded_state_dict reads weight directly. A persistent
    # buffer preserves that key and shape without adding a host tensor to DDP.
    embedding.register_buffer("weight", owner.checkpoint_weight)
    embedding._host_engram_owner = owner
    embedding._apply = partial(_apply_with_host_weight, embedding, embedding._apply)
    embedding.sharded_state_dict = partial(_refresh_for_sharded_state_dict, owner, embedding.sharded_state_dict)
    embedding.register_state_dict_pre_hook(_refresh_model_weight)
    embedding.register_load_state_dict_post_hook(_restore_model_weight)
    return models
