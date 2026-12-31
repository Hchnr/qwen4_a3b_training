"""Experimental stage-zero frozen Engram ownership for PP2, disabled by default.

This is a building block only. It does not construct a pipeline model, change
the PP1 recipe, admit a checkpoint, or implement resharded DCP recovery. All
WORLD ranks must create the stage and singleton groups in an agreed order;
only stage-zero members may enter the operations below. The caller must abort
the entire run on any error and discard partially initialized models.
"""
from contextlib import contextmanager
from copy import copy
from types import MethodType
from unittest.mock import patch

import torch
import torch.distributed as dist

from qwen_sft.megatron.ep_ngram import trainable_lookup
from qwen_sft.megatron.host_engram import enable_frozen_host_engram
from .ple_reader import PLEShardReader


def _validate_groups(stage_group, owner_group, stage_members):
    if not dist.is_initialized():
        raise ValueError('stage-zero Engram needs initialized distributed groups')
    if (type(stage_members) is not tuple or not stage_members
            or any(type(rank) is not int for rank in stage_members)
            or len(set(stage_members)) != len(stage_members)
            or tuple(sorted(stage_members)) != stage_members):
        raise ValueError('stage-zero membership must be a sorted unique tuple')
    rank, world = dist.get_rank(), dist.get_world_size()
    if (rank not in stage_members or min(stage_members) < 0 or max(stage_members) >= world
            or 2 * len(stage_members) != world or stage_group is None or owner_group is None
            or tuple(dist.get_process_group_ranks(stage_group)) != stage_members
            or tuple(dist.get_process_group_ranks(owner_group)) != (rank,)
            or dist.get_world_size(stage_group) != len(stage_members)):
        raise ValueError('stage-zero Engram group or owner membership differs')
    return rank


@contextmanager
def stage0_engram_cpu_initialization(stage_group, owner_group, *, stage_members=tuple(range(8))):
    """Construct the pinned real embedding with stage-local rows on the CPU.

    The caller provides already-created stage0 EP and singleton owner groups;
    non-stage ranks must neither enter this context nor construct this table.
    Exactly matching groups are required before allocating any owner rows.
    """
    from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding

    _validate_groups(stage_group, owner_group, stage_members)
    construct = FrozenEPNgramEmbedding.__init__

    def construct_stage(embedding, config, num_embeddings, embedding_dim, *, init_method, ep_group, expt_dp_group):
        rank = _validate_groups(stage_group, owner_group, stage_members)
        if (ep_group is not stage_group
                or tuple(dist.get_process_group_ranks(expt_dp_group)) != (rank,)
                or config.params_dtype != torch.bfloat16 or config.perform_initialization):
            raise ValueError('stage-zero Engram construction differs from its live groups or BF16 import mode')
        owner_config = copy(config)
        owner_config.use_cpu_initialization = True
        construct(embedding, owner_config, num_embeddings, embedding_dim, init_method=init_method,
                  ep_group=stage_group, expt_dp_group=owner_group)
        embedding._qwen_sft_deduplicate_requests = True

    with patch.object(FrozenEPNgramEmbedding, '__init__', construct_stage):
        yield


def _stage_vote(stage_group, error):
    backend = dist.get_backend(stage_group)
    if backend == 'gloo':
        device = torch.device('cpu')
    elif backend == 'nccl' and torch.cuda.is_available():
        device = torch.device('cuda', torch.cuda.current_device())
    else:
        raise RuntimeError('unsupported stage-zero Engram group backend') from error
    failed = torch.tensor(int(error is not None), dtype=torch.int32, device=device)
    dist.all_reduce(failed, op=dist.ReduceOp.SUM, group=stage_group)
    if failed.item():
        raise RuntimeError('stage-zero Engram initialization failed on a stage member') from error


def load_stage0_frozen_engram(model, reader, *, stage_group, owner_group,
                               stage_members=tuple(range(8)), chunk_rows=65_536):
    """Load HF owner rows and install the existing CPU-backed lookup path.

    Stage members vote before reading and after reading. The reader validates
    actual sharding group, rank and BF16 destination; if any read fails no rank
    may publish or train the partial model. This does not prove a stage-aware
    checkpoint import, PLE projection, pipeline backward, or training result.
    """
    from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding

    error = None
    embedding = None
    try:
        rank = _validate_groups(stage_group, owner_group, stage_members)
        if not isinstance(model, torch.nn.Module) or not isinstance(reader, PLEShardReader):
            raise ValueError('stage-zero model and PLE reader required')
        embeddings = [m for m in model.modules() if isinstance(m, FrozenEPNgramEmbedding)]
        if len(embeddings) != 1:
            raise ValueError('stage zero needs exactly one PLE embedding')
        embedding, = embeddings
        if (embedding.ep_group is not stage_group or embedding.sharding_group is not stage_group
                or tuple(dist.get_process_group_ranks(embedding.expt_dp_group)) != (rank,)
                or embedding.weight.device.type != 'cpu' or embedding.weight.dtype != torch.bfloat16
                or embedding.weight.requires_grad or embedding.weight.is_meta
                or embedding.ep_rank != dist.get_rank(stage_group)
                or embedding.ep_size != len(stage_members)
                or hasattr(embedding, '_host_engram_owner')
                or hasattr(embedding, '_frozen_host_engram_owner')):
            raise ValueError('stage-zero PLE owner geometry or state differs')
    except Exception as exc:
        error = exc
    _stage_vote(stage_group, error)
    error = None
    try:
        reader.read_for_ep_embedding(embedding, embedding.weight.detach(),
                                     expected_group_size=len(stage_members), chunk_rows=chunk_rows)
    except Exception as exc:
        error = exc
    _stage_vote(stage_group, error)
    error = None
    try:
        enable_frozen_host_engram([model])
        embedding.forward = MethodType(trainable_lookup, embedding)
        embedding._qwen_sft_frozen_engram = True
    except Exception as exc:
        error = exc
    _stage_vote(stage_group, error)
    return embedding
