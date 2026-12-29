"""Project Bridge for bounded PLE owner-row loading.

The caller constructs a model with the correct EP group and then invokes this
bridge directly with the same local HF pretrained wrapper. AutoBridge's
``_model_bridge`` is a property that creates a new bridge, so patching one
instance and calling ``AutoBridge.load_hf_weights`` would silently miss it.
This adapter does not construct the model, allocate destination storage, write
checkpoints, or remove the production training guard.
"""

from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_bridge import (
    PLENGramEmbeddingMapping, Qwen4ExpBridge,
)

from .bridge import extend_mtp_registry
from .ple_reader import PLEShardReader


class StreamedPLEQwen4Bridge(Qwen4ExpBridge):
    """Load only live EP owner rows through the pinned conversion-task loop.

    Source assets and revision must be verified by the caller before use.
    ``destination`` is caller-owned contiguous CPU BF16 storage of one owner.
    A bridge instance is single-use, including after failure. Never publish a
    model if this import or its subsequent validation failed.

    In distributed imports every WORLD rank must enter the import, including
    failure/retry paths, with a Gloo or NCCL default process group; NCCL callers
    must first select their local CUDA device. Preflight coordinates exceptions
    raised inside the import entry point, not construction or arbitrary later
    tasks.
    """

    def __init__(self, reader, embedding, destination, *, expected_group_size,
                 chunk_rows=65_536, mtp_root=None):
        if not isinstance(reader, PLEShardReader):
            raise TypeError('reader must be a PLEShardReader')
        if type(expected_group_size) is not int or expected_group_size < 1:
            raise ValueError('expected_group_size must be a positive integer')
        if type(chunk_rows) is not int or chunk_rows < 1:
            raise ValueError('chunk_rows must be a positive integer')
        self.reader, self.embedding, self.destination = reader, embedding, destination
        self.expected_group_size, self.chunk_rows, self.mtp_root = expected_group_size, chunk_rows, mtp_root
        self._ple_import_active = False
        self._ple_import_used = False
        self._ple_load_count = 0

    def mapping_registry(self):
        base = super().mapping_registry()
        return extend_mtp_registry(base, root=self.mtp_root) if self.mtp_root is not None else base

    def _expected_shards(self):
        return {f'shard_{i}': f'{self.reader.prefix}{i}.weight' for i in range(self.reader.num_shards)}

    def _load_hf_weights(self, hf_param, hf_state_dict):
        if isinstance(hf_param, dict) and any(str(k).startswith('shard_') for k in hf_param):
            if not self._ple_import_active:
                raise RuntimeError('PLE owner loading is only supported during the checked import')
            error = None
            rows = None
            try:
                if hf_param != self._expected_shards():
                    raise ValueError('PLE conversion task names do not match the reader snapshot')
                if self._ple_load_count:
                    raise RuntimeError('PLE owner rows requested more than once')
                self._ple_load_count += 1
                # Avoid the pinned lazy mapping's shard_0 and shard_last
                # payload probes on owners that do not own those rows.
                rows = self.reader.read_for_ep_embedding(
                    self.embedding, self.destination, expected_group_size=self.expected_group_size,
                    chunk_rows=self.chunk_rows)
            except Exception as exc:
                error = exc
            group = getattr(self.embedding, 'sharding_group', None)
            if dist.is_initialized() and group is not None:
                backend = dist.get_backend(group)
                if backend not in ('gloo', 'nccl'):
                    raise RuntimeError(f'unsupported PLE import group backend {backend}') from error
                device = torch.device('cuda', torch.cuda.current_device()) if backend == 'nccl' else torch.device('cpu')
                failed = torch.tensor(int(error is not None), dtype=torch.int32, device=device)
                dist.all_reduce(failed, op=dist.ReduceOp.SUM, group=group)
                if failed.item():
                    detail = f': {error}' if error is not None else ''
                    raise RuntimeError(f'PLE owner load failed on at least one rank{detail}') from error
            elif error is not None:
                raise error
            return rows
        return super()._load_hf_weights(hf_param, hf_state_dict)

    def _convert_loaded_hf_weight(self, task, hf_weights):
        if isinstance(hf_weights, dict) and 'local_rows' in hf_weights:
            if (not isinstance(task.mapping, PLENGramEmbeddingMapping)
                    or task.megatron_module is not self.embedding
                    or task.param_weight is not self.embedding.weight
                    or isinstance(task.param_weight, DTensor)
                    or task.param_weight.device.type not in ('cpu', 'cuda')
                    or task.param_weight.dtype != torch.bfloat16
                    or set(hf_weights) != {'local_rows'}
                    or hf_weights['local_rows'] is not self.destination
                    or self.destination.device.type != 'cpu'
                    or self.destination.dtype != task.param_weight.dtype
                    or self.destination.shape != task.param_weight.shape):
                raise ValueError('PLE conversion task does not own the verified destination embedding')
            # The upstream mapping calls rows.to(target.device) and would
            # allocate a second full owner tensor on the GPU. Its local_rows
            # transformation is otherwise only that device/dtype conversion.
            # The pinned conversion loop validates the shape and copy_ writes
            # this BF16 CPU source directly into the existing target parameter.
            return self.destination
        return super()._convert_loaded_hf_weight(task, hf_weights)

    @staticmethod
    def _require_materialized_model(chunks):
        # copy_ into a meta tensor succeeds without allocating storage. Reject
        # the whole import before any conversion task can silently lose data.
        first_meta = None
        for index, chunk in enumerate(chunks):
            for kind, tensors in (('parameter', chunk.named_parameters()),
                                  ('buffer', chunk.named_buffers())):
                for name, tensor in tensors:
                    if tensor.is_meta:
                        first_meta = f'chunk {index} {kind} {name}'
                        break
                if first_meta is not None:
                    break
            if first_meta is not None:
                break
        if first_meta is not None:
            raise RuntimeError(f'Flash-Next import requires materialized parameters and buffers: {first_meta}')

    @staticmethod
    def _synchronize_preflight(error):
        failed = error is not None
        if dist.is_initialized():
            # Conversion tasks may contain world-wide collectives. All ranks
            # must therefore reach the same decision before tasks begin.
            backend = dist.get_backend()
            if backend not in ('gloo', 'nccl'):
                raise RuntimeError(f'unsupported import preflight backend {backend}')
            device = torch.device('cuda', torch.cuda.current_device()) if backend == 'nccl' else torch.device('cpu')
            failed_count = torch.tensor(int(failed), dtype=torch.int32, device=device)
            dist.all_reduce(failed_count, op=dist.ReduceOp.SUM)
            failed = bool(failed_count.item())
        if failed:
            if error is not None:
                raise error
            raise RuntimeError('Flash-Next import preflight failed on another rank')

    def load_weights_hf_to_megatron(self, hf_pretrained, megatron_model, allowed_mismatched_params=None):
        error = None
        try:
            if self._ple_import_used:
                raise RuntimeError('streamed PLE bridge instances are single-use')
            self._ple_import_used = True
            if allowed_mismatched_params:
                raise ValueError('streamed PLE import does not permit mismatched parameters')
            source = getattr(hf_pretrained, 'model_name_or_path', None)
            if source is None or Path(source).resolve(strict=True) != self.reader.root:
                raise ValueError('HF source differs from the verified PLE snapshot')
            chunks = megatron_model if isinstance(megatron_model, list) else [megatron_model]
            if sum(module is self.embedding for chunk in chunks
                   for _, module in chunk.named_modules(remove_duplicate=False)) != 1:
                raise ValueError('exactly one verified PLE embedding must belong to the target model')
            self._require_materialized_model(chunks)
        except Exception as exc:
            error = exc
        self._synchronize_preflight(error)
        self._ple_import_active = True
        try:
            result = super().load_weights_hf_to_megatron(hf_pretrained, megatron_model)
            if self._ple_load_count != 1:
                raise RuntimeError('exactly one streamed PLE conversion task is required')
            return result
        finally:
            self._ple_import_active = False
