"""Write imported weights to an explicitly unverified torch_dist checkpoint.

This does not certify an import, implement HF export/parity, or enable the
production recipe. A tracker inside this directory must not be taken as proof
that the checkpoint is valid for training.
"""

import json
import os
from pathlib import Path
import shutil

import torch.distributed as dist


STATE_NAME = 'flash_next_conversion_state.json'


def _rank_zero_stage(action):
    result = [None]
    if dist.get_rank() == 0:
        try:
            action()
        except Exception as exc:
            result[0] = f'{type(exc).__name__}: {exc}'
    dist.broadcast_object_list(result, src=0)
    if result[0] is not None:
        raise RuntimeError(f'Flash-Next checkpoint staging failed: {result[0]}')


def stage_unverified_checkpoint(models, destination, report, *, minimum_free_bytes):
    """Save once to a new directory, retaining an explicit unverified state.

    Every WORLD rank must participate with the same destination and report.
    Any failure leaves the owned directory for inspection and never overwrites
    an existing path. Free-space checks cannot account for every filesystem
    quota or asynchronous filesystem failure.
    """
    from megatron.bridge.conversion.checkpoint import save_megatron_model

    if not dist.is_initialized():
        raise ValueError('checkpoint staging requires an initialized WORLD')
    local_error = None
    try:
        if len(models) != 1 or not isinstance(report, dict) or report.get('status') != 'IMPORTED_UNPUBLISHED':
            raise ValueError('checkpoint staging requires one freshly imported unpublished model')
        if type(minimum_free_bytes) is not int or minimum_free_bytes < 1:
            raise ValueError('minimum free checkpoint bytes must be a positive integer')
        root = Path(destination).resolve(strict=False)
        if root.exists() or not root.parent.is_dir():
            raise ValueError('checkpoint staging needs a new path with an existing parent')
        source = Path(report['hf_source']).resolve(strict=True)
        if root == source or root.is_relative_to(source):
            raise ValueError('checkpoint staging must be outside the source snapshot')
        if shutil.disk_usage(root.parent).free < minimum_free_bytes:
            raise ValueError('insufficient available filesystem capacity for checkpoint staging')
    except Exception as exc:
        local_error = f'{type(exc).__name__}: {exc}'
    reports = [None] * dist.get_world_size()
    dist.all_gather_object(reports, (local_error, str(destination), report, minimum_free_bytes))
    if any(item[0] is not None for item in reports):
        raise RuntimeError(f'Flash-Next staging preflight failed: {[item[0] for item in reports if item[0]]}')
    if any(item[1:] != reports[0][1:] for item in reports):
        raise RuntimeError('Flash-Next staging arguments differ across WORLD ranks')

    def prepare():
        root.mkdir(exist_ok=False)
        (root / STATE_NAME).write_text(json.dumps({
            'status': 'IN_PROGRESS', 'training_use': 'FORBIDDEN', 'import': report,
        }, indent=2) + '\n')

    _rank_zero_stage(prepare)
    save_megatron_model(models, root, hf_tokenizer_path=None, low_memory_save=False)

    def finish():
        temporary = root / (STATE_NAME + '.tmp')
        with temporary.open('x') as stream:
            json.dump({'status': 'UNVERIFIED', 'training_use': 'FORBIDDEN', 'import': report}, stream, indent=2)
            stream.write('\n')
        os.replace(temporary, root / STATE_NAME)

    _rank_zero_stage(finish)
    dist.barrier()
    return root
