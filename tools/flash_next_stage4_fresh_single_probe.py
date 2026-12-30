"""One-rank real Action58 fresh-update audit; no model training or raw output.

Must run under the companion resource supervisor. Simulated DP16 uses rank 0
and a real fixed Action58 provider. Episode metadata is strictly read-only;
no sample, private identity, digest, tensor, or raw error is reported.
"""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import json
import os
import sys
from unittest.mock import patch

_PHASE = 'startup'
_CHECKS = {'source_binding_passed': False, 'source_capture_passed': False}
_SAFE_ERRORS = frozenset({'ValueError', 'RuntimeError', 'MemoryError', 'ModuleNotFoundError', 'OSError',
                          'TimeoutError', 'AssertionError', 'TypeError', 'OtherError'})
_PHASES = frozenset({'startup', 'imports', 'configuration', 'source_provider', 'source_binding',
                     'source_capture', 'three_pack_partition', 'rebuild_baseline', 'rebuild_candidate',
                     'loss_comparison', 'runtime_cleanup'})


class NoValidPartition(ValueError):
    pass


def _mark(phase):
    global _PHASE
    if phase not in _PHASES:
        raise ValueError('unknown safe phase')
    _PHASE = phase


def partition_three(records):
    samples = [sample for pack in records for sample in pack.samples]
    for i in range(1, len(samples) - 1):
        for j in range(i + 1, len(samples)):
            groups = (samples[:i], samples[i:j], samples[j:])
            if all(1 <= len(g) <= 3 and sum(s.trace['sequence_length'] for s in g) <= 2048
                   and sum(s.trace['vision_tokens'] for s in g) <= 730 for g in groups):
                return groups
    raise NoValidPartition('no three-pack local split')


def _run():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU-only mode required')
    _mark('imports')
    import torch
    from qwen_sft.config import load_run_settings
    from qwen_sft.data import action58, windows
    from qwen_sft.data.action58 import LoaderRuntime, build_action58_loader
    from qwen_sft.data.schedule import EpisodeSharder
    from qwen_sft.megatron.flash_next.update_batch import batch_loss_counts
    from tools.flash_next_stage4_fresh_plan import capture_fresh_action58_update, validate_project_action58_binding
    from tools.flash_next_stage4_real_data_audit import _readonly_metadata, check_occurrence, check_pack

    torch.set_num_threads(1)
    _mark('configuration')
    settings = load_run_settings('configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_ga4_diagnostic.toml')
    if (settings.data.physical_workers or settings.data.prefetch_limit or settings.data.mode != 'fixed'
            or settings.sft.sequence_length != 2048 or not settings.sft.fixed_length_padding
            or not settings.sft.packing or settings.gradient_accumulation(16) != 4):
        raise ValueError('source configuration differs')
    runtime = LoaderRuntime()
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(action58.dist, 'is_initialized', return_value=True))
            stack.enter_context(patch.object(action58.dist, 'get_rank', return_value=0))
            stack.enter_context(patch.object(action58.dist, 'get_world_size', return_value=16))
            stack.enter_context(patch.object(action58.dist, 'all_gather_object',
                side_effect=lambda out, value, group=None: out.__setitem__(slice(None), [value] * 16)))
            stack.enter_context(patch.object(windows, 'load_episode_metadata', side_effect=_readonly_metadata))
            _mark('source_provider')
            loader = build_action58_loader(settings, runtime)
            _mark('source_binding')
            validate_project_action58_binding(loader, runtime, settings)
            _CHECKS['source_binding_passed'] = True
            _mark('source_capture')
            captured = capture_fresh_action58_update(loader, precompute_mrope=settings.data.precompute_mrope)
            _CHECKS['source_capture_passed'] = True
            records = captured.records
            if len(records) != 4:
                raise ValueError('source update incomplete')
            sharders = {key: EpisodeSharder(sharder.blocks, seed=loader.schedule.seed,
                                           total_streams=16 * loader._workers[key])
                        for key, sharder in loader._sharders.items()}
            def rebuild(groups):
                result = [0] * 15
                for group in groups:
                    batches = [check_occurrence({'origin_rank': sample.rank, 'sample': sample.to_record()},
                                                loader, sharders).batch for sample in group]
                    packed = check_pack(batches, 2048, precompute_mrope=settings.data.precompute_mrope)
                    count = batch_loss_counts(packed)
                    for index, value in enumerate((count.ce, count.mtp, *count.qsa)):
                        result[index] += value
                return result
            _mark('rebuild_baseline')
            baseline_counts = rebuild([record.samples for record in records])
            _mark('three_pack_partition')
            try:
                alternate = partition_three(records)
            except NoValidPartition:
                alternate = None
            candidate_counts = None
            if alternate is not None:
                _mark('rebuild_candidate')
                candidate_counts = rebuild(alternate)
                _mark('loss_comparison')
                if baseline_counts != candidate_counts:
                    raise ValueError('loss denominators differ')
            return {'status': 'PASS', 'source_packs': 4,
                    'candidate_packs': 3 if alternate is not None else 0,
                    'single_rank_three_pack_feasible': alternate is not None,
                    'source_rank_count': 1, 'no_truncation_verified': True,
                    'real_refetch_and_pack_verified': True,
                    'loss_counts_match': True if alternate is not None else None,
                    'gpu_used': False, 'model_weights_loaded': False, 'mfu': None}
    finally:
        try:
            runtime.close()
        except Exception:
            _mark('runtime_cleanup')
            raise


def main():
    fd = int(os.environ['FRESH_PROBE_RESULT_FD'])
    try:
        with open(os.devnull, 'w') as quiet, redirect_stdout(quiet), redirect_stderr(quiet):
            result = _run()
    except BaseException as exc:
        phase = _PHASE if _PHASE in _PHASES else 'startup'
        error_type = type(exc).__name__ if type(exc).__name__ in _SAFE_ERRORS else 'OtherError'
        result = {'status': 'INCOMPLETE', 'phase': phase, 'error_code': phase + '_failed',
                  'error_type': error_type, **_CHECKS,
                  'gpu_used': False, 'model_weights_loaded': False, 'mfu': None}
    os.write(fd, (json.dumps(result, sort_keys=True, allow_nan=False) + '\n').encode())
    os.close(fd)
    return 0 if result['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
