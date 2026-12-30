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
        self._gradient_rows = []

    def lookup(self, row_ids):
        return _LookupHostRows.apply(row_ids, self.master, self)

    @torch.no_grad()
    def accumulate_row_gradients(self, rows, gradient):
        """Add the compact BF16 reduction of one microbatch to its FP32 owner rows."""
        if rows.numel():
            self.gradient.index_add_(0, rows, gradient.float())
            self._gradient_rows.append(rows)

    def _touched_rows(self):
        if not self._gradient_rows:
            return torch.empty(0, dtype=torch.int64, device="cpu")
        if len(self._gradient_rows) > 1:
            self._gradient_rows = [torch.cat(self._gradient_rows).unique(sorted=True)]
        return self._gradient_rows[0]

    def touched_gradient(self):
        return self.gradient.index_select(0, self._touched_rows())

    @torch.no_grad()
    def scale_gradients(self, scaling):
        if self._gradient_rows:
            rows = self._touched_rows()
            scaled = self.gradient.index_select(0, rows).mul_(float(scaling))
            self.gradient.index_copy_(0, rows, scaled)

    @torch.no_grad()
    def clear_gradients(self):
        if self._gradient_rows:
            self.gradient.index_fill_(0, self._touched_rows(), 0.0)
            self._gradient_rows.clear()

    @torch.no_grad()
    def refresh_checkpoint_weight(self):
        self.checkpoint_weight.copy_(self.master)

    @torch.no_grad()
    def restore_checkpoint_weight(self, weight):
        if weight is not self.checkpoint_weight:
            self.checkpoint_weight.copy_(weight)
        self.master.copy_(self.checkpoint_weight)


class FrozenHostEngramOwner:
    """Read BF16 CPU rows without an optimizer, master or gradient buffer."""

    def __init__(self, weight):
        if weight.device.type != 'cpu' or weight.dtype != torch.bfloat16 or weight.ndim != 2 or weight.requires_grad:
            raise ValueError('Frozen Host Engram requires frozen CPU BF16 owner rows')
        self.checkpoint_weight = weight.detach()

    @torch.no_grad()
    def lookup(self, row_ids):
        rows = row_ids.reshape(-1).to('cpu')
        values = self.checkpoint_weight.index_select(0, rows).to(row_ids.device)
        return values.reshape(*row_ids.shape, self.checkpoint_weight.shape[1])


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
            ctx.owner.accumulate_row_gradients(owner_rows, compact_grad.cpu())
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


def enable_host_engram(models, *, restore_master_from_model=True):
    """Move trainable owner rows out of distributed wrapping while keeping the checkpoint key."""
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
    if restore_master_from_model:
        embedding.register_load_state_dict_post_hook(_restore_model_weight)
    return models


def enable_frozen_host_engram(models):
    """Preserve frozen CPU owner rows outside FSDP without optimizer storage."""
    from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding

    model, = models
    embedding, = (module for module in model.modules() if isinstance(module, FrozenEPNgramEmbedding))
    if hasattr(embedding, '_host_engram_owner') or hasattr(embedding, '_frozen_host_engram_owner'):
        raise ValueError('Engram host ownership is already installed')
    if embedding.expt_dp_group.size() != 1:
        raise ValueError('Frozen Host Engram requires one independent owner per shard')
    owner = FrozenHostEngramOwner(embedding.weight)
    del embedding.weight
    embedding.register_buffer('weight', owner.checkpoint_weight)
    embedding._frozen_host_engram_owner = owner
    embedding._apply = partial(_apply_with_host_weight, embedding, embedding._apply)
    return models
