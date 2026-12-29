#!/usr/bin/env python3
"""Guarded entry point for staging a pinned Flash-Next HF import.

The executable remains disabled until the required production prerequisites
are independently verified. In particular, a saved torch_dist tracker alone
is not evidence of a correct conversion or permission to train.
"""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path


def require_conversion_prerequisites():
    """Fail before GPU allocation until production import gates exist."""
    raise RuntimeError(
        'Flash-Next 180B conversion is disabled: verified 16-rank import/save/reload, '
        'complete 1658-key HF round-trip, and production memory gates are not yet available'
    )


def _run_after_prerequisites(run_config, output):
    """Stage an explicitly UNVERIFIED checkpoint after prerequisites pass.

    This internal path is not reachable through the CLI while the prerequisite
    gate is closed. WORLD must be launched under torchrun; failures inside
    upstream collectives still require the configured timeout/job abort.
    """
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state, tensor_parallel
    from megatron.core.process_groups_config import ProcessGroupCollection

    from qwen_sft.config import load_run_settings
    from qwen_sft.megatron.flash_next.checkpoint_stage import stage_unverified_checkpoint
    from qwen_sft.megatron.flash_next.hf_conversion import import_pinned_flash_next_model

    settings = load_run_settings(run_config)
    settings.validate()
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    dist.init_process_group('nccl', timeout=timedelta(minutes=30), device_id=torch.device('cuda', local_rank))
    try:
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1,
                                                 context_parallel_size=1, expert_model_parallel_size=8,
                                                 expert_tensor_parallel_size=1)
        tensor_parallel.model_parallel_cuda_manual_seed(settings.data.seed)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        models, report = import_pinned_flash_next_model(settings, groups, initial_checkpoint=output)
        minimum_free = (report['source_tensor_bytes'] * 11 + 9) // 10
        staged = stage_unverified_checkpoint(models, output, report, minimum_free_bytes=minimum_free)
        if dist.get_rank() == 0:
            print(json.dumps({'status': 'UNVERIFIED', 'checkpoint': str(staged), 'report': report}, indent=2))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-config', type=Path, required=True, help='Pinned Flash-Next run config')
    parser.add_argument('--output', type=Path, required=True, help='New checkpoint staging directory')
    args = parser.parse_args(argv)
    require_conversion_prerequisites()
    _run_after_prerequisites(args.run_config, args.output)


if __name__ == '__main__':
    main()
