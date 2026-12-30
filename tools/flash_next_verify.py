#!/usr/bin/env python3
"""Independently restore an UNVERIFIED Flash-Next checkpoint and audit HF bytes.

This creates a separate read-only audit report. It does not modify the staged
checkpoint, mark it verified for training, or relax the production guard.
"""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import tempfile

from flash_next_import import _visible_gpu_uuid


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-config', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args(argv)

    import torch
    import torch.distributed as dist
    from megatron.bridge import AutoBridge
    from megatron.bridge.conversion.checkpoint import load_model_config, resolve_checkpoint_path
    from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding
    from megatron.core import dist_checkpointing, parallel_state, tensor_parallel
    from megatron.core.process_groups_config import ProcessGroupCollection
    from qwen_sft.assets import inspect_weights, sha256_file, verify_model_assets
    from qwen_sft.config import load_run_settings
    from qwen_sft.megatron.flash_next.checkpoint_metadata import audit_torch_dist_storage
    from qwen_sft.megatron.flash_next.checkpoint_verify import verify_restored_weights
    from qwen_sft.megatron.flash_next.conversion_preflight import (
        MIN_GPU_FREE, MIN_GPU_TOTAL, host_memory_preflight, validate_group_locality,
        validate_launch_environment, validate_node_inventory,
    )
    from qwen_sft.megatron.flash_next.host_init import world_engram_cpu_initialization
    from qwen_sft.megatron.flash_next.model_config import FlashNextVLModelConfig, register_flash_next_config_targets
    from qwen_sft.megatron.flash_next.ple_reader import PLEShardReader
    from qwen_sft.megatron.flash_next.streamed_bridge import StreamedPLEQwen4Bridge
    from qwen_sft.megatron.flash_next.topology import validate_flash_next_import_topology
    from qwen_sft.megatron.recipe import _validate_flash_next_architecture
    from qwen_sft.train import _run_snapshot, _verify_megatron

    launch = validate_launch_environment(os.environ)
    settings = load_run_settings(args.run_config)
    settings.validate()
    if not settings.model.is_flash_next or not settings.model.freeze_ngram_embeddings:
        raise ValueError('verification requires pinned Flash-Next with frozen Engram')
    _verify_megatron()
    snapshot = _run_snapshot(settings, 16)
    source = Path(settings.model.hf_path).resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    if args.report.is_symlink():
        raise ValueError('verification report cannot be a symbolic link')
    report_path = args.report.resolve(strict=False)
    if (checkpoint == source or checkpoint.is_relative_to(source)
            or report_path.exists() or not report_path.parent.is_dir() or report_path.is_relative_to(checkpoint)
            or report_path.is_relative_to(source)):
        raise ValueError('verification report must be new and outside checkpoint and source')
    status = json.loads((checkpoint / 'flash_next_conversion_state.json').read_text())
    if status.get('status') != 'UNVERIFIED' or status.get('training_use') != 'FORBIDDEN':
        raise ValueError('verification requires an explicitly UNVERIFIED staging checkpoint')
    hashes = verify_model_assets(source, settings.model.hf_revision)
    records = inspect_weights(source)
    if (len(records) != 1658 or sum(k.startswith('mtp.') for k in records) != 31
            or sum(r.dtype == 'BF16' for r in records.values()) != 1655
            or sum(r.dtype == 'I64' for r in records.values()) != 3):
        raise ValueError('pinned source inventory differs from Flash-Next')
    node_memory = host_memory_preflight()
    rank, local_rank = launch['rank'], launch['local_rank']
    if torch.cuda.device_count() != 8:
        raise ValueError('verification requires eight visible GPUs per node')
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    props = torch.cuda.get_device_properties(local_rank)
    free_bytes, total_bytes = torch.cuda.mem_get_info(local_rank)
    if ('H100' not in props.name or total_bytes < MIN_GPU_TOTAL or free_bytes < MIN_GPU_FREE
            or not torch.cuda.is_bf16_supported()):
        raise ValueError('verification requires an H100 with BF16 and at least 70 GiB free')
    local = {'rank': rank, 'local_rank': local_rank, 'hostname': socket.gethostname(),
             'gpu_uuid': _visible_gpu_uuid(torch, local_rank, props), 'host_memory': node_memory,
             'gpu_free_bytes': free_bytes, 'gpu_total_bytes': total_bytes,
             'source': str(source), 'checkpoint': str(checkpoint), 'report': str(report_path),
             'asset_hashes': hashes, 'code_snapshot': snapshot, 'verifier_sha256': sha256_file(Path(__file__))}
    dist.init_process_group('nccl', timeout=timedelta(minutes=30), device_id=device)
    try:
        reports = [None] * 16
        dist.all_gather_object(reports, local)
        validate_node_inventory(reports)
        for key in ('source', 'checkpoint', 'report', 'asset_hashes', 'code_snapshot', 'verifier_sha256'):
            if any(item[key] != reports[0][key] for item in reports):
                raise ValueError(f'verification inputs differ across ranks: {key}')
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1,
                                                 context_parallel_size=1, expert_model_parallel_size=8,
                                                 expert_tensor_parallel_size=1)
        tensor_parallel.model_parallel_cuda_manual_seed(settings.data.seed)
        pg = ProcessGroupCollection.use_mpu_process_groups()
        group_error = None
        try:
            validate_group_locality(validate_flash_next_import_topology(pg), reports)
        except Exception as exc:
            group_error = f'{type(exc).__name__}: {exc}'
        group_errors = [None] * 16
        dist.all_gather_object(group_errors, group_error)
        if any(group_errors):
            raise ValueError(f'verification process group preflight failed: {group_errors}')
        checkpoint_path = resolve_checkpoint_path(checkpoint)
        metadata_result = [None]
        if rank == 0:
            try:
                metadata_result[0] = {'audit': audit_torch_dist_storage(checkpoint_path)}
            except Exception as exc:
                metadata_result[0] = {'error': f'{type(exc).__name__}: {exc}'}
        dist.broadcast_object_list(metadata_result, src=0)
        if 'error' in metadata_result[0]:
            raise ValueError(f'checkpoint metadata audit failed: {metadata_result[0]["error"]}')
        register_flash_next_config_targets()
        config, _ = load_model_config(checkpoint)
        if (type(config) is not FlashNextVLModelConfig or config.init_model_with_meta_device
                or config.qsa_query_chunk != settings.train.qsa_query_chunk
                or config.transformer.params_dtype != torch.bfloat16
                or config.transformer.expert_model_parallel_size != 8):
            raise ValueError('checkpoint model configuration differs from the requested pinned layout')
        auto = AutoBridge.from_hf_pretrained(source, text_only=False, local_files_only=True, trust_remote_code=True)
        source_config = auto.get_model_config()
        _validate_flash_next_architecture(source_config)
        for key in ('num_layers', 'hidden_size', 'num_attention_heads', 'num_query_groups', 'kv_channels',
                    'num_moe_experts', 'moe_router_topk', 'moe_ffn_hidden_size',
                    'moe_shared_expert_intermediate_size', 'mhc_num_residual_streams',
                    'mhc_gated_residual_rank', 'qsa_indexer_n_heads', 'qsa_indexer_kv_heads',
                    'qsa_indexer_head_dim', 'qsa_indexer_budget', 'qsa_indexer_compress_ratio'):
            if getattr(config.transformer, key) != getattr(source_config.transformer, key):
                raise ValueError(f'checkpoint architecture differs from pinned source: {key}')
        if config.vocab_size != source_config.vocab_size or config.vision_config != source_config.vision_config:
            raise ValueError('checkpoint vision or vocabulary configuration differs from pinned source')
        with world_engram_cpu_initialization():
            model = config.get_builder_cls()(config).build_model(pg)
        common = dist_checkpointing.load_common_state_dict(str(checkpoint_path))
        metadata = dict(dist_checkpointing.load_content_metadata(preloaded_state_dict=common) or {})
        metadata['dp_cp_group'] = parallel_state.get_data_parallel_group(with_context_parallel=True)
        loaded = dist_checkpointing.load({'model': model.sharded_state_dict(metadata=metadata)}, str(checkpoint_path))
        model.load_state_dict(loaded['model'], strict=True)
        del loaded
        embedding, = (m for m in model.modules() if isinstance(m, FrozenEPNgramEmbedding))
        reader = PLEShardReader(source)
        bridge = StreamedPLEQwen4Bridge(reader, embedding, embedding.weight, expected_group_size=16, mtp_root='mtp')
        audit = verify_restored_weights(bridge, auto.hf_pretrained, [model], expected_world_size=16,
                                        max_export_tensor_bytes=512 * 1024 * 1024)
        if audit['source_keys'] != 1658 or audit['mtp_keys'] != 31 or audit['ple_keys'] != 128:
            raise ValueError('verified HF inventory differs from the pinned source')
        postflight = [None] * 16
        try:
            error = (None if _run_snapshot(settings, 16) == snapshot
                     and sha256_file(Path(__file__)) == local['verifier_sha256'] else 'source or packages changed')
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        dist.all_gather_object(postflight, error)
        if any(postflight):
            raise RuntimeError(f'verification source postflight failed: {postflight}')
        result = [None]
        if rank == 0:
            temp_name = None
            try:
                output = {'status': 'CONTENT_AUDIT_PASSED', 'training_use': 'FORBIDDEN',
                          'source': str(source), 'checkpoint': str(checkpoint),
                          'metadata_audit': metadata_result[0]['audit'], 'weight_audit': audit,
                          'resource_preflight': reports}
                with tempfile.NamedTemporaryFile(mode='w', dir=report_path.parent, prefix='.flash-next-audit-',
                                                 delete=False) as stream:
                    temp_name = stream.name
                    json.dump(output, stream, indent=2)
                    stream.write('\n')
                    stream.flush()
                    os.fsync(stream.fileno())
                os.link(temp_name, report_path)
                directory_fd = os.open(report_path.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            except Exception as exc:
                result[0] = f'{type(exc).__name__}: {exc}'
            finally:
                if temp_name is not None:
                    Path(temp_name).unlink(missing_ok=True)
        dist.broadcast_object_list(result, src=0)
        if result[0] is not None:
            raise RuntimeError(f'could not publish independent audit report: {result[0]}')
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
