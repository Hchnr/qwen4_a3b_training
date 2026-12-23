"""Train Engram's existing expert-parallel row shards with the SFT loss."""

from copy import copy
from types import MethodType

import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_to_all_single
from torch.nn import functional as F


@torch.compiler.disable
def trainable_lookup(self, row_ids):
    """Fetch owner-local rows and return their gradients to those same owners."""
    rows = row_ids.reshape(-1)
    observe_rows = getattr(self, "_observe_training_rows", None)
    if self.ep_size == 1:
        if observe_rows is not None:
            observe_rows(rows)
        return F.embedding(row_ids, self.weight)

    # Hashing upstream produces valid global row IDs on the lookup device.
    owners = torch.div(rows, self.local_num_embeddings, rounding_mode="floor")
    order = owners.argsort(stable=True)
    requests = rows[order] - owners[order] * self.local_num_embeddings
    send_counts = torch.bincount(owners, minlength=self.ep_size)
    receive_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(receive_counts, send_counts, group=self.ep_group)
    send_splits, receive_splits = torch.stack((send_counts, receive_counts)).tolist()

    local_rows = requests.new_empty(sum(receive_splits))
    dist.all_to_all_single(local_rows, requests, receive_splits, send_splits, group=self.ep_group)
    if observe_rows is not None:
        observe_rows(local_rows)
    local_values = F.embedding(local_rows, self.weight)
    returned = all_to_all_single(
        local_values.new_empty((rows.numel(), self.embedding_dim)),
        local_values, send_splits, receive_splits, group=self.ep_group,
    )
    return torch.empty_like(returned).index_copy(0, order, returned).view(*row_ids.shape, self.embedding_dim)


def enable_full_sft(models):
    """Enable table gradients before DDP registers its parameter and gradient buffers."""
    from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding
    from megatron.bridge.models.qwen.qwen4_exp.modeling.per_layer_embedding import PerLayerEmbedding
    from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa import QSAIndexer

    model, = models
    embedding, = (module for module in model.modules() if isinstance(module, FrozenEPNgramEmbedding))
    embedding.weight.requires_grad_(True)
    embedding.forward = MethodType(trainable_lookup, embedding)
    ple, = (module for module in model.modules() if isinstance(module, PerLayerEmbedding))
    ple.config = copy(ple.config)
    ple.config.ple_freeze_ngram_embeddings = False

    # QSA creates hard token indices under no_grad. Action CE has no gradient into it.
    indexer_parameters = {
        id(parameter)
        for module in model.modules() if isinstance(module, QSAIndexer)
        for parameter in module.parameters()
    }
    frozen = {id(parameter) for parameter in model.parameters() if not parameter.requires_grad}
    if frozen != indexer_parameters:
        raise RuntimeError("Full Qwen4 SFT expects only the hard QSA indexers outside the Action CE graph")
    return models
