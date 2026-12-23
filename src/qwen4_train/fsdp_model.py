"""Load the pinned HF Qwen4 model directly into PyTorch FSDP2 shards."""

import re
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed import DeviceMesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor, Shard

from qwen4_train.assets import inspect_weights, verify_model_assets


_PLE_WEIGHT = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
_PLE_MODULE = _PLE_WEIGHT.removesuffix(".weight")
_PLE_SHARD = re.compile(re.escape(_PLE_WEIGHT.removesuffix("weight")) + r"shard_(\d+)\.weight\Z")
_PLE_BUCKETS = 8
_LAST_BLOCK = "model.language_model.layers.39."
_FINAL_MIXER = "model.language_model.hyper_connection_mixer."


class _BucketedEmbedding(torch.nn.Module):
    """Bound transient FSDP all-gather storage for the frozen PLE table."""

    def __init__(self, embedding, bucket_count=_PLE_BUCKETS):
        super().__init__()
        self.num_embeddings = embedding.num_embeddings
        self.embedding_dim = embedding.embedding_dim
        if not 1 <= bucket_count <= self.num_embeddings:
            raise ValueError("Each PLE bucket must own at least one row")
        self.boundaries = tuple(index * self.num_embeddings // bucket_count for index in range(bucket_count + 1))
        self.buckets = torch.nn.ModuleList([
            torch.nn.Embedding(stop - start, self.embedding_dim, device=embedding.weight.device,
                               dtype=embedding.weight.dtype).requires_grad_(False)
            for start, stop in zip(self.boundaries, self.boundaries[1:])
        ])

    @property
    def weight(self):
        # The official PLE forward reads weight.device before invoking the embedding.
        return self.buckets[0].weight

    def forward(self, indices):
        output = None
        # FSDP collectives must run in the same order even if a rank has no indices in a bucket.
        for start, stop, bucket in zip(self.boundaries, self.boundaries[1:], self.buckets):
            rows = bucket((indices - start).clamp(0, stop - start - 1))
            selected = ((indices >= start) & (indices < stop)).unsqueeze(-1)
            if output is None:
                output = torch.zeros_like(rows)
            output = torch.where(selected, rows, output)
        return output


def _load_meta_model(hf_path):
    from transformers import AutoConfig, Qwen4MoeForConditionalGeneration

    config = AutoConfig.from_pretrained(hf_path, local_files_only=True, trust_remote_code=False)
    text = config.text_config
    if (config.architectures != ["Qwen4MoeForConditionalGeneration"] or config.model_type != "qwen4_moe"
            or text.num_hidden_layers != 40 or text.vocab_size != 248_320
            or text.num_experts != 256 or text.num_experts_per_tok != 8 or tuple(text.ple_layer_ids) != (2,)
            or config.tie_word_embeddings or text.tie_word_embeddings or not config.vision_config):
        raise ValueError("Expected the pinned Qwen4-35B-A3B vision-language architecture")
    text.num_mtp_layers = 0
    with torch.device("meta"):
        model = Qwen4MoeForConditionalGeneration._from_config(
            config, dtype=torch.bfloat16, attn_implementation="eager", experts_implementation="grouped_mm",
        )
    if model.lm_head.weight is model.model.language_model.embed_tokens.weight:
        raise ValueError("The benchmark requires the original untied Qwen4 output head")
    for name, parameter in model.named_parameters():
        trainable = (name.startswith(_LAST_BLOCK) and "indexer" not in name.split(".")) or name.startswith(_FINAL_MIXER)
        parameter.requires_grad_(trainable)
        if trainable:
            # The optimizer owns FP32 shards while FSDP materializes BF16 compute weights.
            parameter.data = parameter.detach().float()
    return model


def _checkpoint_layout(model, weights):
    table = {}
    remaining = {}
    for name, record in weights.items():
        if name.startswith("mtp."):
            continue
        match = _PLE_SHARD.fullmatch(name)
        if match:
            table[int(match[1])] = (name, record)
        else:
            remaining[name] = record
    if len(weights) != 1466 or len(remaining) != 1307 or set(table) != set(range(128)):
        raise ValueError("Unexpected Qwen4 checkpoint key set or PLE shard inventory")
    state = model.state_dict()
    if set(state) != set(remaining) | {_PLE_WEIGHT}:
        raise ValueError("Qwen4 checkpoint keys do not match the full model")
    parameters = dict(model.named_parameters())
    for name, record in remaining.items():
        dtype = "BF16" if name in parameters else "I64"
        if record.shape != state[name].shape or record.dtype != dtype:
            raise ValueError(f"Qwen4 checkpoint shape or dtype differs: {name}")
    rows, columns = state[_PLE_WEIGHT].shape
    table = [table[index] for index in range(len(table))]
    if (sum(record.shape[0] for _, record in table) != rows or any(
            len(record.shape) != 2 or record.shape[0] < 1 or record.shape[1] != columns or record.dtype != "BF16"
            for _, record in table)):
        raise ValueError("Qwen4 PLE shards do not reconstruct the original embedding table")
    return remaining, table


def _materialize_rotary(model, device):
    visual = model.model.visual.rotary_emb
    text = model.model.language_model.rotary_emb
    if (visual.rope_type, text.rope_type) != ("axial", "default"):
        raise ValueError("Unexpected Qwen4 rotary embedding types")
    for module, compute in ((visual, visual.compute_axial_rope_parameters), (text, text.compute_default_rope_parameters)):
        with torch.device(device):
            frequencies, module.attention_scaling = compute(module.config)
        module.inv_freq = frequencies
        module.original_inv_freq = frequencies.clone()


def _local_rows(tensor, mesh):
    if not isinstance(tensor, DTensor) or tensor.placements != (Shard(0),) or tensor.device_mesh != mesh:
        raise RuntimeError("Expected a row-sharded PyTorch FSDP2 parameter")
    local = tensor.to_local()
    rows = tensor.shape[0]
    shard_rows = (rows + mesh.size() - 1) // mesh.size()
    start = min(rows, shard_rows * mesh.get_local_rank())
    stop = min(rows, start + shard_rows)
    if local.shape != (stop - start, *tensor.shape[1:]):
        raise RuntimeError("FSDP2 local parameter shape disagrees with the checkpoint slice")
    return local, start, stop


@torch.no_grad()
def _load_local_weights(model, hf_path, remaining, table, mesh, ple_starts):
    from safetensors import safe_open

    buffers = dict(model.named_buffers())
    with ExitStack() as stack:
        readers = {}

        def slice_rows(name, record, start, stop):
            if record.shard not in readers:
                readers[record.shard] = stack.enter_context(safe_open(hf_path / record.shard, framework="pt"))
            return readers[record.shard].get_slice(name)[start:stop]

        for name, parameter in model.named_parameters():
            local, start, stop = _local_rows(parameter, mesh)
            if name not in ple_starts:
                if start < stop:
                    local.copy_(slice_rows(name, remaining[name], start, stop))
                continue

            start, stop = start + ple_starts[name], stop + ple_starts[name]
            offset = copied = 0
            for key, record in table:
                end = offset + record.shape[0]
                first, last = max(start, offset), min(stop, end)
                if first < last:
                    local[first - start:last - start].copy_(slice_rows(key, record, first - offset, last - offset))
                    copied += last - first
                offset = end
            if copied != local.shape[0]:
                raise RuntimeError("Qwen4 PLE loading did not cover every locally owned row")

        for name, buffer in buffers.items():
            if name in remaining:
                buffer.copy_(slice_rows(name, remaining[name], 0, buffer.shape[0]))


def load_fsdp_qwen4(hf_path: Path, *, device: torch.device, reshard_after_forward: bool = True) -> torch.nn.Module:
    """Build the full official HF model on the eight-rank FSDP2 mesh.

    The caller computes a rank-local summed loss divided by the global supervised
    token count. Trainable FSDP groups reduce gradients by sum and keep their
    optimizer weights in FP32. Frozen groups materialize BF16 weights only when
    needed. ``reshard_after_forward`` controls the trainable decoder block.
    """
    if not dist.is_initialized() or dist.get_world_size() != 8 or device.type != "cuda":
        raise ValueError("This Qwen4 FSDP2 benchmark requires eight initialized CUDA ranks")
    hf_path = Path(hf_path).resolve(strict=True)
    verify_model_assets(hf_path)
    model = _load_meta_model(hf_path)
    remaining, table = _checkpoint_layout(model, inspect_weights(hf_path))

    mesh = DeviceMesh.from_group(dist.group.WORLD, "cuda")
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False)

    def shard(module, reshard=True):
        fully_shard(module, mesh=mesh, reshard_after_forward=reshard, mp_policy=policy)
        module.set_gradient_divide_factor(1.0)
        module.set_force_sum_reduction_for_comms(True)

    text = model.model.language_model
    ple = text.layers[1].ple.ple_embedding
    ple.ngram_embedding = _BucketedEmbedding(ple.ngram_embedding)
    ple_starts = {}
    for index, bucket in enumerate(ple.ngram_embedding.buckets):
        shard(bucket)
        ple_starts[f"{_PLE_MODULE}.buckets.{index}.weight"] = ple.ngram_embedding.boundaries[index]
    for index, layer in enumerate(text.layers):
        shard(layer, reshard_after_forward if index == 39 else True)
    shard(text.embed_tokens)
    shard(text.hyper_connection_mixer)
    shard(model.model.visual)
    shard(model.lm_head)
    shard(model)
    model.to_empty(device=device)
    _materialize_rotary(model, device)
    _load_local_weights(model, hf_path, remaining, table, mesh, ple_starts)
    dist.barrier()
    return model
