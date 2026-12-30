"""Train Engram's existing expert-parallel row shards with the SFT loss."""

from contextlib import contextmanager
from copy import copy
from types import MethodType
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_to_all_single
from torch.nn import functional as F


class _EmbeddingIntoMainGrad(torch.autograd.Function):
    """Accumulate the owner rows without a table-sized BF16 gradient."""

    @staticmethod
    def forward(ctx, row_ids, weight):
        ctx.save_for_backward(row_ids)
        ctx.weight = weight
        return F.embedding(row_ids, weight)

    @staticmethod
    def backward(ctx, grad_output):
        (row_ids,) = ctx.saved_tensors
        weight = ctx.weight
        if row_ids.numel():
            owner_rows, lookup_rows = row_ids.reshape(-1).unique(sorted=True, return_inverse=True)
            # Use the native reduction and BF16 rounding for repeated IDs before
            # adding to the optimizer's FP32 buffer, once per microbatch as in DDP.
            grad_rows = torch.ops.aten.embedding_dense_backward(
                grad_output, lookup_rows.reshape_as(row_ids), owner_rows.numel(), -1, False,
            )
            main_grad = weight.main_grad
            main_grad.index_add_(0, owner_rows, grad_rows.to(main_grad.dtype))
        weight.grad_added_to_main_grad = True
        return None, None


def _embed_owner_rows(embedding, row_ids):
    owner = getattr(embedding, "_host_engram_owner", None)
    if owner is not None:
        return owner.lookup(row_ids)
    frozen_owner = getattr(embedding, "_frozen_host_engram_owner", None)
    if frozen_owner is not None:
        return frozen_owner.lookup(row_ids)
    weight = embedding.weight
    # Match the pinned VocabParallelEmbedding contract for native DDP buffers.
    if (
        getattr(embedding, "_qwen_sft_fused_wgrad", False)
        and weight.requires_grad
        and torch.is_grad_enabled()
        and hasattr(weight, "main_grad")
        and hasattr(weight, "grad_added_to_main_grad")
        and not getattr(weight, "zero_out_wgrad", False)
        and not hasattr(weight, "__fsdp_param__")
    ):
        return _EmbeddingIntoMainGrad.apply(row_ids, weight)
    return F.embedding(row_ids, weight)


@torch.compiler.disable
def trainable_lookup(self, row_ids):
    """Fetch owner-local rows and return their gradients to those same owners."""
    rows = row_ids.reshape(-1)
    observe_rows = getattr(self, "_observe_training_rows", None)
    if self.ep_size == 1:
        if observe_rows is not None:
            observe_rows(rows)
        return _embed_owner_rows(self, row_ids)

    prefetched = getattr(self, "_qwen_sft_prefetched_lookup", None)
    if prefetched is None:
        plan = _prepare_lookup(self, rows, asynchronous=False)
    else:
        expected_ids, plan = prefetched
        if expected_ids is not row_ids:
            raise RuntimeError("Engram lookup IDs changed after count prefetch")
    requests, order, inverse, send_splits, receive_splits = plan.finish()

    # A deduplicating sender can request each owner-local row at most once.
    # Validate the already materialized counts before sizing either receive buffer.
    limit = self.local_num_embeddings if inverse is not None else None
    for peer, count in enumerate(receive_splits):
        if count < 0 or (limit is not None and count > limit):
            raise RuntimeError(
                f"Invalid Engram receive count from peer {peer}: {count} "
                f"(deduplicated row limit={limit})"
            )
    lookup_group = _lookup_group(self)
    local_rows = requests.new_empty(sum(receive_splits))
    dist.all_to_all_single(local_rows, requests, receive_splits, send_splits, group=lookup_group)
    if observe_rows is not None:
        observe_rows(local_rows)
    local_values = _embed_owner_rows(self, local_rows)
    returned = all_to_all_single(
        local_values.new_empty((requests.numel(), self.embedding_dim)),
        local_values, send_splits, receive_splits, group=lookup_group,
    )
    returned = torch.empty_like(returned).index_copy(0, order, returned)
    if inverse is not None:
        if getattr(self, "_qwen_sft_stable_dedup_backward", False):
            from .stable_engram_select import stable_engram_select

            returned = stable_engram_select(returned, inverse)
        else:
            returned = returned.index_select(0, inverse)
    return returned.view(*row_ids.shape, self.embedding_dim)


class _LookupPlan:
    def __init__(self, requests, order, inverse, send_counts, receive_counts, work):
        self.requests = requests
        self.order = order
        self.inverse = inverse
        self.counts = (send_counts, receive_counts)
        self.work = work
        self.splits = None

    def finish(self):
        if self.splits is None:
            if self.work is not None:
                self.work.wait()
                self.work = None
            self.splits = torch.stack(self.counts).tolist()
        return self.requests, self.order, self.inverse, *self.splits


def _lookup_group(embedding):
    """Keep checkpoint ownership on WORLD while allowing frozen lookups to isolate traffic."""
    group = getattr(embedding, '_qwen_sft_frozen_lookup_group', None)
    if group is None:
        return embedding.ep_group
    if (not getattr(embedding, '_qwen_sft_frozen_engram', False)
            or getattr(embedding, '_frozen_host_engram_owner', None) is None
            or embedding.weight.requires_grad):
        raise RuntimeError('dedicated Engram lookup group requires the frozen CPU owner')
    return group


def _prepare_lookup(embedding, rows, *, asynchronous):
    inverse = None
    if getattr(embedding, "_qwen_sft_deduplicate_requests", False):
        rows, inverse = rows.unique(sorted=True, return_inverse=True)
    # Hashing upstream produces valid global row IDs on the lookup device.
    owners = torch.div(rows, embedding.local_num_embeddings, rounding_mode="floor")
    order = owners.argsort(stable=True)
    requests = rows[order] - owners[order] * embedding.local_num_embeddings
    send_counts = torch.bincount(owners, minlength=embedding.ep_size)
    receive_counts = torch.empty_like(send_counts)
    work = dist.all_to_all_single(
        receive_counts, send_counts, group=_lookup_group(embedding), async_op=asynchronous,
    )
    return _LookupPlan(requests, order, inverse, send_counts, receive_counts, work)


def prefetch_engram_counts(models):
    """Start WORLD Engram counts before the vision encoder on fixed TP1/CP1 packs."""
    model, = models
    ple, = (
        layer.per_layer_embedding for layer in model.language_model.decoder.layers
        if layer.per_layer_embedding is not None
    )
    embedding = ple.ple_embedding.ngram_embedding
    prepare = ple.prepare
    pending_inputs = None

    def prepare_once(token_ids, cu_seqlens=None, cp_group=None):
        if pending_inputs is None:
            raise RuntimeError("VL forward did not start the Engram count prefetch")
        expected_ids, expected_boundaries = pending_inputs
        if token_ids is not expected_ids or cu_seqlens is not expected_boundaries:
            raise RuntimeError("Language input changed after Engram count prefetch")

    @torch.no_grad()
    def prefetch(_module, args, kwargs):
        nonlocal pending_inputs
        packed = kwargs["packed_seq_params"]
        if packed.qkv_format != "thd":
            raise ValueError("Engram count prefetch requires packed THD inputs")
        boundaries = packed.cu_seqlens_q_padded
        if boundaries is None:
            boundaries = packed.cu_seqlens_q
        token_ids = args[0] if args else kwargs["input_ids"]
        prepare(token_ids, boundaries)
        pending_inputs = (token_ids, boundaries)
        row_ids = ple._ngram_ids
        embedding._qwen_sft_prefetched_lookup = (
            row_ids, _prepare_lookup(embedding, row_ids.reshape(-1), asynchronous=True),
        )

    ple.prepare = torch.compiler.disable(prepare_once)
    model.register_forward_pre_hook(prefetch, with_kwargs=True)
    return models


@contextmanager
def world_engram_rows():
    """Place Engram rows independently of the MoE groups before allocating weights."""
    from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding
    from megatron.core import parallel_state

    construct = FrozenEPNgramEmbedding.__init__

    def construct_world(embedding, config, num_embeddings, embedding_dim, *, init_method, ep_group, expt_dp_group):
        owner_group = parallel_state.get_tensor_model_parallel_group()
        if dist.get_process_group_ranks(owner_group) != [dist.get_rank()]:
            raise ValueError("WORLD Engram requires a singleton tensor-parallel group for each optimizer owner")
        # Lookups and their gradients cross WORLD. Each owner needs only its
        # own rows and existing FSDP/checkpoint hooks use these same groups.
        construct(embedding, config, num_embeddings, embedding_dim, init_method=init_method,
                  ep_group=dist.group.WORLD, expt_dp_group=owner_group)
        embedding._qwen_sft_deduplicate_requests = True

    with patch.object(FrozenEPNgramEmbedding, "__init__", construct_world):
        yield


def enable_full_sft(models, *, fused_wgrad=False):
    """Enable table gradients before DDP registers its parameter and gradient buffers."""
    from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding
    from megatron.bridge.models.qwen.qwen4_exp.modeling.per_layer_embedding import PerLayerEmbedding
    from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa import QSAIndexer

    model, = models
    embedding, = (module for module in model.modules() if isinstance(module, FrozenEPNgramEmbedding))
    embedding.weight.requires_grad_(True)
    embedding.forward = MethodType(trainable_lookup, embedding)
    embedding._qwen_sft_fused_wgrad = fused_wgrad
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
