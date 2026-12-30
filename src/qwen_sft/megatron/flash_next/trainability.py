"""Flash-Next's pre-wrap WORLD Engram trainability contract.

Not connected to the production recipe. Discard models after any failure.
"""

from copy import copy
from types import MethodType

import torch
import torch.distributed as dist

from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding
from megatron.bridge.models.qwen.qwen4_exp.modeling.per_layer_embedding import PerLayerEmbedding
from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa import QSAIndexer

from qwen_sft.megatron.ep_ngram import trainable_lookup


def _validate_flash_next_full_sft(models, fused_wgrad, expected_indexers, stable_engram_reduction, freeze_engram):
    if (type(fused_wgrad) is not bool or type(stable_engram_reduction) is not bool
            or type(freeze_engram) is not bool or (freeze_engram and stable_engram_reduction)
            or type(expected_indexers) is not int or expected_indexers < 2):
        raise ValueError('Flash-Next requires boolean gradient switches and at least two QSA indexers')
    if len(models) != 1 or not dist.is_initialized():
        raise ValueError('Flash-Next requires one unwrapped model and an initialized process group')
    model, = models
    embeddings = [m for m in model.modules() if isinstance(m, FrozenEPNgramEmbedding)]
    ples = [m for m in model.modules() if isinstance(m, PerLayerEmbedding)]
    if len(embeddings) != 1 or len(ples) != 1:
        raise ValueError('Flash-Next requires exactly one EP Engram and one PLE module')
    embedding, = embeddings
    ple, = ples
    if (getattr(embedding, '_qwen_sft_stable_dedup_backward', False)
            or (stable_engram_reduction and not getattr(embedding, '_qwen_sft_deduplicate_requests', False))):
        raise ValueError('stable Engram reduction requires fresh deduplicated WORLD rows')
    if getattr(getattr(ple, 'ple_embedding', None), 'ngram_embedding', None) is not embedding:
        raise ValueError('Flash-Next PLE must own the unique EP Engram')
    if (embedding.ep_group is not dist.group.WORLD or embedding.sharding_group is not dist.group.WORLD
            or embedding.ep_size != dist.get_world_size() or embedding.ep_rank != dist.get_rank()
            or dist.get_process_group_ranks(embedding.expt_dp_group) != [dist.get_rank()]):
        raise ValueError('Flash-Next Engram requires WORLD rows and a singleton owner group')
    weight = embedding.weight
    if (not isinstance(weight, torch.nn.Parameter) or not weight.is_leaf
            or weight.dtype != torch.bfloat16 or tuple(weight.shape) !=
            (embedding.local_num_embeddings, embedding.embedding_dim)):
        raise ValueError('Flash-Next Engram requires an unwrapped BF16 owner parameter')
    if (getattr(embedding, '_qwen_sft_flash_next_enabled', False)
            or hasattr(embedding, '_host_engram_owner') or hasattr(embedding, '_frozen_host_engram_owner')
            or hasattr(weight, '__fsdp_param__')):
        raise RuntimeError('Flash-Next Engram must be enabled exactly once before FSDP or host ownership')

    indexers = [m for m in model.modules() if isinstance(m, QSAIndexer)]
    if len(indexers) != expected_indexers:
        raise ValueError(f'expected {expected_indexers} Flash-Next QSA indexers, found {len(indexers)}')
    try:
        decoder = model.mtp.decoder
        mtp_indexer = decoder.layers[0].self_attention.indexer
    except (AttributeError, IndexError, TypeError) as exc:
        raise ValueError('Flash-Next requires the MTP QSA indexer') from exc
    if (not decoder.qsa_auxiliary or not isinstance(mtp_indexer, QSAIndexer)
            or not any(m is mtp_indexer for m in indexers)):
        raise ValueError('Flash-Next MTP must contain an active QSA auxiliary indexer')
    for indexer in indexers:
        params = list(indexer.parameters())
        if not params or any(not p.requires_grad for p in params):
            raise ValueError('all Flash-Next QSA indexers must have trainable parameters')
    frozen = [name for name, p in model.named_parameters() if p is not weight and not p.requires_grad]
    if frozen:
        raise ValueError(f'Flash-Next full SFT contains frozen parameters: {frozen[:8]}')

    # Check every condition before modifying the model; failed validation must
    # not leave partially installed lookup or config state.
    config = copy(ple.config)
    config.ple_freeze_ngram_embeddings = freeze_engram
    return embedding, ple, config


def enable_flash_next_full_sft(models, *, fused_wgrad=False, expected_indexers=13,
                               stable_engram_reduction=False, freeze_engram=False):
    """Validate and enable the unique WORLD-sharded Engram before wrapping.

    Every rank in WORLD must call this hook. Validation errors are synchronized
    before any rank modifies the model. ``expected_indexers`` includes the MTP
    indexer and defaults to the 180B architecture; small structural proxies
    must pass their explicit count. This does not prove gradient reachability or
    optimizer ownership. Constructor failures need separate coordination.
    """
    if not dist.is_initialized():
        raise ValueError('Flash-Next requires an initialized process group')
    error, validated = None, None
    try:
        validated = _validate_flash_next_full_sft(models, fused_wgrad, expected_indexers,
                                                  stable_engram_reduction, freeze_engram)
    except Exception as exc:
        error = exc
    backend = dist.get_backend()
    if backend not in ('gloo', 'nccl'):
        raise RuntimeError(f'unsupported Flash-Next trainability preflight backend {backend}')
    device = torch.device('cuda', torch.cuda.current_device()) if backend == 'nccl' else torch.device('cpu')
    preflight = torch.tensor([int(error is not None), int(stable_engram_reduction is True), int(freeze_engram is True)],
                             dtype=torch.int32, device=device)
    dist.all_reduce(preflight, op=dist.ReduceOp.SUM)
    failures, stable_ranks, frozen_ranks = preflight.tolist()
    if failures:
        if error is not None:
            raise error
        raise RuntimeError('Flash-Next trainability preflight failed on another rank')
    if stable_ranks not in (0, dist.get_world_size()):
        raise RuntimeError('Flash-Next stable Engram reduction differs across WORLD ranks')
    if frozen_ranks not in (0, dist.get_world_size()):
        raise RuntimeError('Flash-Next frozen Engram mode differs across WORLD ranks')
    embedding, ple, config = validated
    weight = embedding.weight
    weight.requires_grad_(not freeze_engram)
    embedding.forward = MethodType(trainable_lookup, embedding)
    embedding._qwen_sft_fused_wgrad = fused_wgrad
    if stable_engram_reduction:
        from qwen_sft.megatron.stable_engram_select import set_stable_engram_reduction

        set_stable_engram_reduction(embedding, True)
    ple.config = config
    embedding._qwen_sft_flash_next_enabled = True
    embedding._qwen_sft_frozen_engram = freeze_engram
    return models
