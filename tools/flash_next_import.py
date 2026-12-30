#!/usr/bin/env python3
"""Stage a pinned Flash-Next HF import as explicitly UNVERIFIED torch_dist.

Only fresh, isolated staging is supported. This is not a training entry
point; the production recipe continues to reject the staged checkpoint.
"""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import shutil
import socket
import uuid


def _preflight_local(run_config, output):
    """Check immutable inputs and node headroom before model construction."""
    from qwen_sft.assets import inspect_weights, sha256_file, verify_model_assets
    from qwen_sft.config import load_run_settings
    from qwen_sft.megatron.flash_next.conversion_preflight import host_memory_preflight, validate_launch_environment
    from qwen_sft.train import _run_snapshot, _verify_megatron

    launch = validate_launch_environment(os.environ)
    settings = load_run_settings(run_config)
    settings.validate()
    if not settings.model.is_flash_next or not settings.model.freeze_ngram_embeddings:
        raise ValueError('unverified staging requires pinned Flash-Next with frozen Engram')
    checkout = _verify_megatron()
    code_snapshot = _run_snapshot(settings, 16)
    source = Path(settings.model.hf_path).resolve(strict=True)
    if Path(output).is_symlink():
        raise ValueError('staging destination cannot be a symbolic link')
    destination = Path(output).resolve(strict=False)
    if destination.exists() or not destination.parent.is_dir() or destination == source or destination.is_relative_to(source):
        raise ValueError('staging destination must be new, outside the source, with an existing parent')
    hashes = verify_model_assets(source, settings.model.hf_revision)
    records = inspect_weights(source)
    if len(records) != 1658 or sum(name.startswith('mtp.') for name in records) != 31:
        raise ValueError('pinned HF inventory differs from the expected 1658 keys and 31 MTP keys')
    if sum(record.dtype == 'BF16' for record in records.values()) != 1655 or sum(record.dtype == 'I64' for record in records.values()) != 3:
        raise ValueError('pinned HF inventory must contain 1655 BF16 and 3 I64 tensors')
    source_bytes = sum(record.size for record in records.values())
    required_disk = (source_bytes * 11 + 9) // 10
    if shutil.disk_usage(destination.parent).free < required_disk:
        raise ValueError('insufficient available staging filesystem capacity')
    return settings, {'launch': launch, 'hostname': socket.gethostname(), 'source': str(source),
                      'destination': str(destination), 'source_bytes': source_bytes,
                      'required_disk_bytes': required_disk, 'asset_hashes': hashes,
                      'settings_fingerprint': settings.fingerprint, 'host_memory': host_memory_preflight(),
                      'megatron_checkout': str(checkout), 'code_snapshot': code_snapshot,
                      'cli_sha256': sha256_file(Path(__file__))}


def _visible_gpu_uuid(torch, local_rank, properties):
    uuid = getattr(properties, 'uuid', None)
    if uuid:
        return str(uuid)
    # Pinned PyTorch exposes this mapping for CUDA_VISIBLE_DEVICES, including
    # reordered visible ordinals. Fail closed if NVML cannot identify it.
    uuids = torch.cuda._raw_device_uuid_nvml()
    if not uuids:
        raise RuntimeError('NVML GPU UUID inventory is unavailable')
    return str(uuids[torch.cuda._get_nvml_device_index(local_rank)])


def _reserve_destination(dist, output):
    """Atomically reserve a sibling name; never overwrite an existing output."""
    path = Path(output).resolve(strict=False)
    reservation = path.parent / ('.' + path.name + '.flash-next-reservation')
    result = [None, None]
    if dist.get_rank() == 0:
        created = False
        try:
            if path.exists():
                raise FileExistsError(f'staging destination already exists: {path}')
            with reservation.open('x') as stream:
                created = True
                token = uuid.uuid4().hex
                json.dump({'output': str(path), 'status': 'IN_PROGRESS', 'token': token}, stream)
                stream.write('\n')
                stream.flush()
                os.fsync(stream.fileno())
            result[1] = token
        except Exception as exc:
            if created:
                reservation.unlink(missing_ok=True)
            result[0] = f'{type(exc).__name__}: {exc}'
    dist.broadcast_object_list(result, src=0)
    if result[0] is not None:
        raise RuntimeError(f'could not reserve staging destination: {result[0]}')
    return reservation, result[1]


def _release_reservation(reservation, token):
    """Delete only the reservation created by this process."""
    try:
        state = json.loads(reservation.read_text())
    except FileNotFoundError:
        return
    if state.get('token') != token:
        raise RuntimeError(f'staging reservation changed ownership: {reservation}')
    reservation.unlink()


def _run_after_prerequisites(settings, local_report, output):
    """Stage an explicitly UNVERIFIED checkpoint after prerequisites pass.

    WORLD must be launched under torchrun; failures inside upstream collectives
    still require the configured timeout/job abort. No training permission is
    granted by a successful return.
    """
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state, tensor_parallel
    from megatron.core.process_groups_config import ProcessGroupCollection

    from qwen_sft.megatron.flash_next.conversion_preflight import (
        MIN_GPU_FREE, MIN_GPU_TOTAL, validate_group_locality, validate_node_inventory,
    )
    from qwen_sft.megatron.flash_next.checkpoint_stage import stage_unverified_checkpoint
    from qwen_sft.megatron.flash_next.hf_conversion import import_pinned_flash_next_model
    from qwen_sft.megatron.flash_next.topology import validate_flash_next_import_topology
    from qwen_sft.assets import sha256_file
    from qwen_sft.train import _run_snapshot

    local_rank = int(os.environ['LOCAL_RANK'])
    if torch.cuda.device_count() != 8:
        raise ValueError('conversion requires exactly eight visible GPUs per node')
    torch.cuda.set_device(local_rank)
    properties = torch.cuda.get_device_properties(local_rank)
    free_bytes, total_bytes = torch.cuda.mem_get_info(local_rank)
    if ('H100' not in properties.name or total_bytes < MIN_GPU_TOTAL or free_bytes < MIN_GPU_FREE
            or not torch.cuda.is_bf16_supported()):
        raise ValueError('conversion requires an H100 with BF16 and at least 70 GiB free')
    local_report.update(rank=int(os.environ['RANK']), local_rank=local_rank,
                        gpu_uuid=_visible_gpu_uuid(torch, local_rank, properties),
                        gpu_name=properties.name, gpu_free_bytes=free_bytes, gpu_total_bytes=total_bytes)
    dist.init_process_group('nccl', timeout=timedelta(minutes=30), device_id=torch.device('cuda', local_rank))
    reservation = reservation_token = None
    try:
        reports = [None] * dist.get_world_size()
        dist.all_gather_object(reports, local_report)
        validate_node_inventory(reports)
        for field in ('source', 'destination', 'source_bytes', 'settings_fingerprint', 'asset_hashes', 'code_snapshot', 'cli_sha256'):
            if any(report[field] != reports[0][field] for report in reports):
                raise ValueError(f'conversion preflight differs across ranks: {field}')
        reservation, reservation_token = _reserve_destination(dist, output)
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1,
                                                 context_parallel_size=1, expert_model_parallel_size=8,
                                                 expert_tensor_parallel_size=1)
        tensor_parallel.model_parallel_cuda_manual_seed(settings.data.seed)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        local_error = None
        try:
            memberships = validate_flash_next_import_topology(groups)
            validate_group_locality(memberships, reports)
        except Exception as exc:
            local_error = f'{type(exc).__name__}: {exc}'
        group_errors = [None] * dist.get_world_size()
        dist.all_gather_object(group_errors, local_error)
        if any(group_errors):
            raise RuntimeError(f'conversion process group preflight failed: {group_errors}')
        models, report = import_pinned_flash_next_model(settings, groups, initial_checkpoint=output)
        report['resource_preflight'] = reports
        minimum_free = (report['source_tensor_bytes'] * 11 + 9) // 10
        staged = stage_unverified_checkpoint(models, output, report, minimum_free_bytes=minimum_free)
        try:
            code_error = (None if _run_snapshot(settings, 16) == local_report['code_snapshot']
                          and sha256_file(Path(__file__)) == local_report['cli_sha256'] else 'source or packages changed')
        except Exception as exc:
            code_error = f'{type(exc).__name__}: {exc}'
        postflight = [None] * dist.get_world_size()
        dist.all_gather_object(postflight, code_error)
        if any(postflight):
            raise RuntimeError(f'conversion postflight failed: {postflight}; staged output remains UNVERIFIED')
        if dist.get_rank() == 0:
            print(json.dumps({'status': 'UNVERIFIED', 'checkpoint': str(staged), 'report': report}, indent=2))
    finally:
        try:
            if reservation is not None and dist.is_initialized() and dist.get_rank() == 0:
                _release_reservation(reservation, reservation_token)
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-config', type=Path, required=True, help='Pinned Flash-Next run config')
    parser.add_argument('--output', type=Path, required=True, help='New checkpoint staging directory')
    parser.add_argument('--stage-unverified', action='store_true',
                        help='Explicitly stage an unverified checkpoint; it cannot be used for training')
    args = parser.parse_args(argv)
    if not args.stage_unverified:
        parser.error('conversion requires --stage-unverified; training remains blocked')
    settings, local_report = _preflight_local(args.run_config, args.output)
    _run_after_prerequisites(settings, local_report, args.output)


if __name__ == '__main__':
    main()
