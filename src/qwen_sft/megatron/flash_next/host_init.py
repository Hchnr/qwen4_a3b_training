"""Construct WORLD Engram owner rows on CPU for streamed HF import.

This is an opt-in construction context, not part of the guarded recipe. It
only changes the Engram constructor's local config; all other model modules
retain the caller's original device policy. The table remains a BF16
Parameter until trainability and Host Engram hooks explicitly take ownership.
"""

from contextlib import contextmanager
from copy import copy
from unittest.mock import patch

import torch
import torch.distributed as dist


@contextmanager
def world_engram_cpu_initialization(*, defer_distributed_init=False):
    """Allocate the unique table's WORLD owner shard on CPU without filling it.

    All ranks must use the same WORLD partition. This is only for the explicit
    no-initialization import path: the caller must fill all rows from a
    validated checkpoint before forward or optimizer creation.
    """
    from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding
    from megatron.core import parallel_state

    if type(defer_distributed_init) is not bool:
        raise ValueError('defer_distributed_init must be boolean')
    if not defer_distributed_init and not dist.is_initialized():
        raise ValueError('WORLD CPU Engram construction requires an initialized process group')
    construct = FrozenEPNgramEmbedding.__init__

    def construct_cpu(embedding, config, num_embeddings, embedding_dim, *, init_method, ep_group, expt_dp_group):
        if not dist.is_initialized():
            raise ValueError('WORLD CPU Engram construction requires an initialized process group')
        if config.params_dtype != torch.bfloat16 or config.perform_initialization:
            raise ValueError('WORLD CPU Engram import requires uninitialized BF16 weights')
        owner_group = parallel_state.get_tensor_model_parallel_group()
        if dist.get_process_group_ranks(owner_group) != [dist.get_rank()]:
            raise ValueError('WORLD CPU Engram requires one singleton owner group per rank')
        owner_config = copy(config)
        owner_config.use_cpu_initialization = True
        construct(embedding, owner_config, num_embeddings, embedding_dim, init_method=init_method,
                  ep_group=dist.group.WORLD, expt_dp_group=owner_group)
        embedding._qwen_sft_deduplicate_requests = True

    with patch.object(FrozenEPNgramEmbedding, '__init__', construct_cpu):
        yield
