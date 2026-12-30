"""Bounded input primitive for one pinned BF16 packed expert mapping.

The optional experimental bridge below is not wired into the default import
or the production CLI. The upstream loop caches complete grouped HF tensors;
production remains guarded until the new loop is tested end to end.
"""

from safetensors import safe_open
import torch
from megatron.bridge.conversion.param_mapping import AutoMapping, FusedExpertMapping, FusedGatedExpertMapping
from megatron.bridge.utils.common import extract_expert_number_from_param

from .streamed_bridge import StreamedPLEQwen4Bridge

_VOCAB_NAMES = {'model.language_model.embed_tokens.weight', 'lm_head.weight'}


def read_grouped_expert(root, records, mapping, *, max_expert_bytes):
    """Read only the mapped expert from a packed safetensors tensor.

    The real native mapping accepts a two-dimensional expert tensor directly;
    it selects a global index only for a three-dimensional full HF tensor.
    The caller is responsible for WORLD error synchronization, task inventory,
    source snapshot identity, model ownership and final parameter copy.
    """
    if type(mapping) not in (FusedExpertMapping, FusedGatedExpertMapping):
        raise ValueError('unsupported grouped expert mapping')
    if mapping.permute_dims is not None:
        raise ValueError('grouped expert permutation is unsupported')
    name = mapping.hf_param
    if not isinstance(name, str) or name not in records:
        raise ValueError('grouped expert source key is missing')
    record = records[name]
    if record.dtype != 'BF16' or len(record.shape) != 3 or record.shape[0] < 1:
        raise ValueError('grouped expert source must be a rank-three BF16 tensor')
    if type(max_expert_bytes) is not int or max_expert_bytes < 1:
        raise ValueError('expert byte budget must be a positive integer')
    if record.size // record.shape[0] > max_expert_bytes:
        raise ValueError('single grouped expert exceeds byte budget')
    expert = extract_expert_number_from_param(mapping.megatron_param)
    if not 0 <= expert < record.shape[0]:
        raise ValueError('mapped expert index is outside the source')
    with safe_open(str(root / record.shard), framework='pt', device='cpu') as stream:
        result = stream.get_slice(name)[expert:expert + 1].squeeze(0)
    if result.dtype != torch.bfloat16 or tuple(result.shape) != record.shape[1:]:
        raise ValueError('grouped expert source slice has an unexpected layout')
    return result


@torch.no_grad()
def copy_vocab_weight(root, records, task, *, max_chunk_bytes):
    """Copy a TP1/PP1 BF16 vocabulary mapping by rows, with native zero padding."""
    mapping, target = task.mapping, task.param_weight
    name = getattr(mapping, 'hf_param', None)
    suffix = ('embedding.word_embeddings.weight' if name == 'model.language_model.embed_tokens.weight'
              else 'output_layer.weight')
    if (type(mapping) is not AutoMapping or name not in _VOCAB_NAMES or name not in records
            or mapping.permute_dims is not None or mapping.tp_size != 1 or mapping.pp_size != 1
            or task.export_hook is not None or not task.global_param_name.endswith(suffix)
            or task.megatron_module is None or not isinstance(target, torch.Tensor)
            or not isinstance(target, torch.nn.Parameter) or target.is_meta or target.ndim != 2
            or target.dtype != torch.bfloat16):
        raise ValueError('unsupported bounded vocabulary mapping')
    record = records[name]
    if (record.dtype != 'BF16' or len(record.shape) != 2 or target.shape[0] < record.shape[0]
            or target.shape[1] != record.shape[1]):
        raise ValueError('bounded vocabulary source or target geometry differs')
    row_bytes = record.shape[1] * 2
    if type(max_chunk_bytes) is not int or max_chunk_bytes < row_bytes:
        raise ValueError('bounded vocabulary byte budget is smaller than one row')
    rows_per_chunk = max_chunk_bytes // row_bytes
    with safe_open(str(root / record.shard), framework='pt', device='cpu') as stream:
        source = stream.get_slice(name)
        for start in range(0, record.shape[0], rows_per_chunk):
            end = min(start + rows_per_chunk, record.shape[0])
            target[start:end].copy_(source[start:end])
    target[record.shape[0]:].zero_()


class BoundedExpertStreamedPLEQwen4Bridge(StreamedPLEQwen4Bridge):
    """Experimental TP1/PP1 BF16 import with one packed expert at a time.

    Use only through checked task discovery. This narrow loop deliberately
    rejects FP8, mismatched parameters and unsupported topology; it does not
    alter the default Bridge or authorize production training.
    """

    def __init__(self, *args, max_expert_bytes, **kwargs):
        super().__init__(*args, **kwargs)
        if type(max_expert_bytes) is not int or max_expert_bytes < 1:
            raise ValueError('max_expert_bytes must be positive')
        self.max_expert_bytes = max_expert_bytes

    @torch.no_grad()
    def load_weights_hf_to_megatron(self, hf_pretrained, megatron_model, allowed_mismatched_params=None):
        from pathlib import Path
        from megatron.bridge.conversion.model_bridge import _get_mapping_shape, _slice_gtp_weight
        from megatron.core import parallel_state
        from qwen_sft.assets import inspect_weights

        error = None
        try:
            if self._ple_import_used or allowed_mismatched_params:
                raise ValueError('bounded import is single-use and forbids mismatched parameters')
            self._ple_import_used = True
            if (parallel_state.get_tensor_model_parallel_world_size() != 1
                    or parallel_state.get_pipeline_model_parallel_world_size() != 1):
                raise ValueError('bounded import only supports TP1/PP1')
            if getattr(self, 'export_weight_dtype', 'bf16') != 'bf16':
                raise ValueError('bounded import only supports BF16')
            if Path(hf_pretrained.model_name_or_path).resolve(strict=True) != self.reader.root:
                raise ValueError('HF source differs from bounded reader')
            chunks = megatron_model if isinstance(megatron_model, list) else [megatron_model]
            if len(chunks) != 1 or sum(m is self.embedding for m in chunks[0].modules()) != 1:
                raise ValueError('bounded import needs one model and its PLE owner')
            self._require_materialized_model(chunks)
            records = inspect_weights(self.reader.root)
            if any(record.dtype not in ('BF16', 'I64') for record in records.values()):
                raise ValueError('bounded import source must contain only BF16/I64')
        except Exception as exc:
            error = exc
        self._synchronize_preflight(error)
        tasks = self.build_conversion_tasks(hf_pretrained, chunks)
        self._ple_import_active = True
        try:
            for task in tasks:
                error = None
                hf = converted = None
                try:
                    if task.megatron_module is not None:
                        name = getattr(task.mapping, 'hf_param', None)
                        if isinstance(name, str) and name in _VOCAB_NAMES:
                            copy_vocab_weight(self.reader.root, records, task, max_chunk_bytes=8 * 1024 * 1024)
                        else:
                            if getattr(task.mapping, 'is_grouped_export', False):
                                hf = read_grouped_expert(self.reader.root, records, task.mapping,
                                                         max_expert_bytes=self.max_expert_bytes)
                            else:
                                hf = self._load_hf_weights(task.mapping.hf_param, hf_pretrained.state)
                            converted = self._convert_loaded_hf_weight(task, hf)
                            if converted is not None:
                                target = task.param_weight
                                if target is None or tuple(converted.shape) != tuple(_get_mapping_shape(target)):
                                    raise ValueError(f'bounded import shape mismatch: {task.param_name}')
                                target.copy_(_slice_gtp_weight(converted, target))
                except Exception as exc:
                    error = exc
                finally:
                    del hf, converted
                self._synchronize_preflight(error)
            error = None if self._ple_load_count == 1 else ValueError('bounded import requires one PLE task')
            self._synchronize_preflight(error)
        finally:
            self._ple_import_active = False
        return chunks
