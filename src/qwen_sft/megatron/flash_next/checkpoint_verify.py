"""Independently compare restored Megatron weights with local HF tensor bytes.

Embedding/head are checked by rows and grouped experts by EP-sized batches.
Other native reverse mappings are guarded by a source-tensor size gate. This
is an audit helper, not authorization to train or a production 180B verifier.
"""

import resource
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from megatron.bridge.conversion.model_bridge import _gather_gtp_weight
from megatron.bridge.conversion.param_mapping import AutoMapping
from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_bridge import PLENGramEmbeddingMapping
from megatron.bridge.utils.common import extract_expert_number_from_param

from qwen_sft.assets import inspect_weights
from .streamed_bridge import StreamedPLEQwen4Bridge


def _same_bytes(left, right):
    return (left.dtype == right.dtype and left.shape == right.shape and
            torch.equal(left.contiguous().reshape(-1).view(torch.uint8),
                        right.contiguous().reshape(-1).view(torch.uint8)))


def _compare_tensor(root, name, record, actual, chunk_rows):
    expected_dtype = {'BF16': torch.bfloat16, 'I64': torch.int64}.get(record.dtype)
    if expected_dtype is None or actual.dtype != expected_dtype or tuple(actual.shape) != record.shape:
        raise ValueError(f'HF tensor dtype/shape mismatch: {name}')
    with safe_open(str(root / record.shard), framework='pt', device='cpu') as stream:
        view = stream.get_slice(name)
        if not record.shape:
            if not _same_bytes(stream.get_tensor(name), actual.cpu()):
                raise ValueError(f'HF tensor bytes mismatch: {name}')
            return
        for start in range(0, record.shape[0], chunk_rows):
            end = min(start + chunk_rows, record.shape[0])
            if not _same_bytes(view[start:end], actual[start:end].cpu()):
                raise ValueError(f'HF tensor bytes mismatch: {name}, rows {start}:{end}')


def _compare_expert(root, name, record, expert, index, chunk_rows):
    if record.dtype != 'BF16' or len(record.shape) != 3 or not 0 <= index < record.shape[0]:
        raise ValueError(f'unsupported grouped expert source: {name}')
    if expert.dtype != torch.bfloat16 or tuple(expert.shape) != record.shape[1:]:
        raise ValueError(f'grouped expert shape/dtype mismatch: {name} expert {index}')
    with safe_open(str(root / record.shard), framework='pt', device='cpu') as stream:
        view = stream.get_slice(name)
        for start in range(0, record.shape[1], chunk_rows):
            end = min(start + chunk_rows, record.shape[1])
            if not _same_bytes(view[index:index + 1, start:end], expert[start:end].cpu().unsqueeze(0)):
                raise ValueError(f'grouped expert bytes mismatch: {name} expert {index} rows {start}:{end}')


@torch.no_grad()
def verify_restored_weights(bridge, hf_pretrained, models, *, expected_world_size,
                            chunk_rows=1024, max_export_tensor_bytes=64 * 1024 * 1024):
    """Compare all source keys; every rank must participate in the same order.

    Call on a model loaded in a fresh process *before* FSDP/host conversion.
    Only BF16 and I64 source tensors are accepted. Per-rank errors are collected
    after draining the export, so a mismatch does not strand other ranks in
    subsequent mapping collectives. Upstream collective failures still require
    a job timeout/abort. The returned audit never grants training permission.
    """
    error = None
    try:
        if not isinstance(bridge, StreamedPLEQwen4Bridge) or bridge.mtp_root != 'mtp':
            raise ValueError('verification requires the Flash-Next Bridge and MTP registry')
        if not dist.is_initialized() or dist.get_world_size() != expected_world_size:
            raise ValueError('verification WORLD differs from expected')
        if type(chunk_rows) is not int or chunk_rows < 1 or type(max_export_tensor_bytes) is not int or max_export_tensor_bytes < 1:
            raise ValueError('verification chunk and export limit must be positive integers')
        if len(models) != 1:
            raise ValueError('verification requires one unwrapped model')
        bridge._require_materialized_model(models)
        emb = bridge.embedding
        if (emb.sharding_group is not dist.group.WORLD or emb.ep_group is not dist.group.WORLD
                or emb.ep_rank != dist.get_rank() or emb.ep_size != expected_world_size
                or emb.weight.device.type != 'cpu' or bridge.destination is not emb.weight
                or emb.weight.dtype != torch.bfloat16):
            raise ValueError('verification requires a WORLD-sharded CPU owner')
        if sum(module is emb for module in models[0].modules()) != 1:
            raise ValueError('verification owner is absent or duplicated')
        records = inspect_weights(bridge.reader.root)
        if Path(hf_pretrained.model_name_or_path).resolve(strict=True) != bridge.reader.root:
            raise ValueError('HF source path differs from the PLE source')
        source = hf_pretrained.state.source
        if set(source.get_all_keys()) != set(records):
            raise ValueError('HF source inventory differs from safetensors')
        if any(record.dtype not in ('BF16', 'I64') for record in records.values()):
            raise ValueError('unsupported source tensor dtype')
        ple_names = {f'{bridge.reader.prefix}{i}.weight' for i in range(bridge.reader.num_shards)}
        start, end = bridge.reader.owner_range(dist.get_rank(), expected_world_size)
        if tuple(emb.weight.shape) != (end - start, bridge.reader.width):
            raise ValueError('PLE owner geometry differs from source')
    except Exception as exc:
        error = exc
    bridge._synchronize_preflight(error)

    tasks = bridge.build_conversion_tasks(hf_pretrained, models)
    ple_tasks = [task for task in tasks if isinstance(task.mapping, PLENGramEmbeddingMapping)]
    grouped_tasks = [task for task in tasks if getattr(task.mapping, 'is_grouped_export', False)]
    direct_hf = {'model.language_model.embed_tokens.weight', 'lm_head.weight'}
    def is_direct(task):
        name = getattr(task.mapping, 'hf_param', None)
        return isinstance(name, str) and name in direct_hf

    direct_tasks = [task for task in tasks if is_direct(task)]
    other_tasks = [task for task in tasks if not isinstance(task.mapping, PLENGramEmbeddingMapping)
                   and not getattr(task.mapping, 'is_grouped_export', False)
                   and not is_direct(task)]
    mapped = {key for task in tasks for key in task.required_hf_param_names}
    task_reports = [None] * expected_world_size
    dist.all_gather_object(task_reports, (mapped, len(ple_tasks)))
    error = None
    if set().union(*(x[0] for x in task_reports)) != set(records) or any(x[1] != 1 for x in task_reports):
        error = ValueError('conversion tasks do not cover the exact source inventory and one PLE mapping')
    try:
        grouped_names = {key for task in grouped_tasks for key in task.required_hf_param_names}
        if not grouped_names or not grouped_names <= records.keys() - ple_names:
            raise ValueError('invalid grouped expert mapping inventory')
        if {task.mapping.hf_param for task in direct_tasks} != direct_hf or len(direct_tasks) != 2:
            raise ValueError('expected independent embedding and head mappings')
        for task in direct_tasks:
            weight, mapping = task.param_weight, task.mapping
            expected_suffix = ('embedding.word_embeddings.weight' if mapping.hf_param.endswith('embed_tokens.weight')
                               else 'output_layer.weight')
            shape = records[mapping.hf_param].shape
            if (type(mapping) is not AutoMapping or mapping.permute_dims is not None
                    or mapping.tp_size != 1 or mapping.pp_size != 1 or task.export_hook is not None
                    or not task.global_param_name.endswith(expected_suffix)
                    or task.megatron_module is None or not isinstance(weight, torch.Tensor)
                    or weight.dtype != torch.bfloat16 or weight.ndim != 2 or len(shape) != 2
                    or weight.shape[0] < shape[0] or weight.shape[1] != shape[1]
                    or records[mapping.hf_param].dtype != 'BF16'):
                raise ValueError(f'unsupported direct embedding/head mapping: {mapping.hf_param}')
        oversized = [name for name, record in records.items()
                     if name not in ple_names and name not in grouped_names and name not in direct_hf
                     and record.size > max_export_tensor_bytes]
        if oversized:
            raise ValueError(f'native reverse mapping exceeds export limit: {oversized[:4]}')
        num_experts = models[0].config.num_moe_experts
        for task in grouped_tasks:
            if task.export_hook is not None or task.mapping.ep_size < 1 or num_experts % task.mapping.ep_size:
                raise ValueError('unsupported grouped expert export hook or EP geometry')
            for name in task.required_hf_param_names:
                record = records[name]
                if len(record.shape) != 3 or record.shape[0] != num_experts:
                    raise ValueError(f'invalid grouped expert source geometry: {name}')
                # Mapping may gather EP-sized expert batches and concatenate gated
                # halves. This conservative bound is not an allocator peak limit.
                if record.size // num_experts * task.mapping.ep_size * 8 > max_export_tensor_bytes:
                    raise ValueError(f'grouped expert conversion exceeds export limit: {name}')
    except Exception as exc:
        error = exc
    bridge._synchronize_preflight(error)

    errors, seen = [], set()
    try:
        position = start
        for chunk in bridge.reader.iter_range(start, end, chunk_rows=chunk_rows):
            if chunk.global_start != position:
                raise ValueError('PLE owner chunks do not cover the owner range in order')
            actual = emb.weight[chunk.local_start:chunk.local_start + chunk.values.shape[0]]
            if not _same_bytes(chunk.values, actual):
                errors.append(f'PLE bytes mismatch at global row {chunk.global_start}')
            position += chunk.values.shape[0]
        if position != end:
            raise ValueError('PLE owner chunks do not cover the full owner range')
    except Exception as exc:
        errors.append(f'PLE read failed: {exc}')

    for task in direct_tasks:
        name = task.mapping.hf_param
        try:
            _compare_tensor(bridge.reader.root, name, records[name],
                            task.param_weight[:records[name].shape[0]], chunk_rows)
            seen.add(name)
        except Exception as exc:
            errors.append(str(exc))

    grouped_seen = {}
    for task in grouped_tasks:
        local_expert = extract_expert_number_from_param(task.param_name) % (num_experts // task.mapping.ep_size)
        converted = task.mapping.megatron_to_hf(_gather_gtp_weight(task.param_weight), task.megatron_module)
        for name, value in converted.items():
            try:
                if name not in grouped_names:
                    raise ValueError(f'unexpected grouped export: {name}')
                ep_size = task.mapping.ep_size
                if ep_size == 1:
                    slices = [(local_expert, value)]
                elif value.ndim > 0 and value.shape[0] == ep_size:
                    slices = [(local_expert + i * (num_experts // ep_size), value[i]) for i in range(ep_size)]
                else:
                    raise ValueError(f'grouped export did not gather every EP expert: {name}')
                for expert_index, expert in slices:
                    indices = grouped_seen.setdefault(name, set())
                    if expert_index in indices:
                        raise ValueError(f'duplicate grouped expert: {name} expert {expert_index}')
                    indices.add(expert_index)
                    expected_shape = records[name].shape[1:]
                    if (getattr(task.mapping, 'transpose_on_export', False)
                            and tuple(expert.shape) != expected_shape
                            and tuple(expert.transpose(-1, -2).shape) == expected_shape):
                        expert = expert.transpose(-1, -2)
                    _compare_expert(bridge.reader.root, name, records[name], expert, expert_index, chunk_rows)
            except Exception as exc:
                errors.append(str(exc))
        del converted
    for name in grouped_names:
        if grouped_seen.get(name, set()) != set(range(num_experts)):
            errors.append(f'grouped expert inventory incomplete: {name}')
        else:
            seen.add(name)

    for result in bridge.stream_weights_megatron_to_hf(
            models, hf_pretrained, cpu=True, show_progress=False,
            conversion_tasks=other_tasks, with_megatron_names=True):
        name, tensor, source_names = result
        try:
            if not source_names or name in seen or name not in records or name in ple_names:
                raise ValueError(f'unexpected, duplicate, or sourceless export: {name}')
            seen.add(name)
            _compare_tensor(bridge.reader.root, name, records[name], tensor, chunk_rows)
        except Exception as exc:
            errors.append(str(exc))
    missing = set(records) - ple_names - seen
    if missing:
        errors.append(f'missing exported HF keys: {sorted(missing)[:8]} (count {len(missing)})')
    reports = [None] * expected_world_size
    dist.all_gather_object(reports, {'rank': dist.get_rank(), 'errors': errors, 'seen': len(seen),
                                    'ple_range': [start, end],
                                    'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                    'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
                                    'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0})
    if any(item['errors'] for item in reports):
        raise ValueError(f'restored checkpoint verification failed: {reports}')
    return {'source_keys': len(records), 'ple_keys': len(ple_names), 'mtp_keys': sum(k.startswith('mtp.') for k in records),
            'max_export_tensor_bytes': max_export_tensor_bytes, 'rank_reports': reports,
            'training_use': 'FORBIDDEN'}
