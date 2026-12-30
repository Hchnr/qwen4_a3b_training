"""One-process, eight-rank fresh Action58 node audit. No raw output or training."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import json
import os
import time
from unittest.mock import patch

_SAFE_ERRORS = {'ValueError', 'RuntimeError', 'MemoryError', 'ModuleNotFoundError', 'OSError',
                'TimeoutError', 'AssertionError', 'TypeError', 'FreshPlanIssue', 'MilpPlanUnknown'}
_PHASE = 'startup'


def _send(fd, event):
    stamped = {**event, 'stamp_ns': time.monotonic_ns()}
    os.write(fd, (json.dumps(stamped, sort_keys=True, allow_nan=False) + '\n').encode())


def _run(fd):
    global _PHASE
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU only')
    _PHASE = 'imports'
    import torch
    from qwen_sft.config import load_run_settings
    from qwen_sft.data import action58, windows
    from qwen_sft.data.action58 import LoaderRuntime, build_action58_loader
    from qwen_sft.data.schedule import EpisodeSharder
    from qwen_sft.megatron.flash_next.update_batch import batch_loss_counts
    from tools.flash_next_stage4_fresh_plan import (audit_fresh_node, read_fresh_research_packs,
                                                    rebuild_node_without_private_transport)
    from tools.flash_next_stage4_real_data_audit import _readonly_metadata, check_occurrence, check_pack

    torch.set_num_threads(1)
    _PHASE = 'configuration'
    settings = load_run_settings('configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_ga4_diagnostic.toml')
    runtime = LoaderRuntime()
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(action58.dist, 'is_initialized', return_value=True))
            stack.enter_context(patch.object(action58.dist, 'get_rank', return_value=0))
            stack.enter_context(patch.object(action58.dist, 'get_world_size', return_value=16))
            stack.enter_context(patch.object(action58.dist, 'all_gather_object',
                side_effect=lambda out, value, group=None: out.__setitem__(slice(None), [value] * 16)))
            stack.enter_context(patch.object(windows, 'load_episode_metadata', side_effect=_readonly_metadata))
            _PHASE = 'source_provider'
            base = build_action58_loader(settings, runtime)
            def progress(event, rank, elapsed_ns, peak_rss):
                global _PHASE
                _PHASE = event
                payload = {'event': event}
                if rank is not None:
                    payload['source_rank'] = rank
                if elapsed_ns is not None:
                    payload['elapsed_ns'] = elapsed_ns
                if peak_rss is not None:
                    payload['peak_process_rss_bytes'] = peak_rss
                _send(fd, payload)
            _PHASE = 'preparation'
            plan, metrics = rebuild_node_without_private_transport(base, runtime=runtime, settings=settings,
                precompute_mrope=settings.data.precompute_mrope, max_prepare_seconds=1200,
                max_capture_seconds=180, max_rss_bytes=8 << 30, on_progress=progress, milp_fallback=True)
            _PHASE = 'validate_started'
            _send(fd, {'event': 'validate_started'})
            audit_fresh_node(plan)
            sharders = {key: EpisodeSharder(sharder.blocks, seed=base.schedule.seed,
                                           total_streams=16 * base._workers[key])
                        for key, sharder in base._sharders.items()}
            counts_by_variant = {}
            for variant in ('A', 'A_prime', 'B'):
                counts = [0] * 15
                for rank in range(8):
                    for pack in read_fresh_research_packs(plan, variant=variant, rank=rank):
                        batches = [check_occurrence({'origin_rank': sample.rank, 'sample': sample.to_record()},
                                                    base, sharders).batch for sample in pack]
                        packed = check_pack(batches, 2048, precompute_mrope=settings.data.precompute_mrope)
                        c = batch_loss_counts(packed)
                        for index, value in enumerate((c.ce, c.mtp, *c.qsa)):
                            counts[index] += value
                counts_by_variant[variant] = counts
            if counts_by_variant['A'] != counts_by_variant['A_prime'] or counts_by_variant['A'] != counts_by_variant['B']:
                raise ValueError('node loss denominators differ')
            _PHASE = 'validate_done'
            _send(fd, {'event': 'validate_done'})
            return {'status': 'PASS', 'source_rank_count': 8, 'source_packs': 32,
                    'aprime_packs': 32, 'b_packs': 24, 'complete_occurrence_coverage': True,
                    'rank_order_preserved': True, 'actual_tensor_hashes_verified': True,
                    'no_truncation_verified': True, 'loss_counts_match': True,
                    'fetch_cache_enabled': bool(settings.data.fetch_cache),
                    'preparation_elapsed_ns': metrics.total_elapsed_ns,
                    'gpu_used': False, 'model_weights_loaded': False, 'mfu': None}
    finally:
        try:
            runtime.close()
        except Exception:
            _PHASE = 'runtime_cleanup'
            raise


def main():
    fd = int(os.environ['FRESH_NODE_RESULT_FD'])
    _send(fd, {'event': 'startup'})
    try:
        with open(os.devnull, 'w') as quiet, redirect_stdout(quiet), redirect_stderr(quiet):
            result = _run(fd)
    except BaseException as exc:
        error_type = type(exc).__name__ if type(exc).__name__ in _SAFE_ERRORS else 'OtherError'
        allowed = {'startup', 'imports', 'configuration', 'source_provider', 'preparation', 'source_started',
                   'source_done', 'plan_started', 'milp_started', 'milp_done', 'plan_done', 'validate_started', 'validate_done', 'runtime_cleanup'}
        phase = _PHASE if _PHASE in allowed else 'startup'
        safe_codes = {'capture_envelope', 'capture_identity', 'source_envelope', 'source_identity',
            'sample_geometry', 'source_geometry', 'target_geometry', 'target_coverage', 'target_order',
            'plan_envelope', 'geometry_infeasible', 'search_exhausted', 'search_timeout', 'search_configuration',
            'resource_budget', 'source_timeout', 'source_capture', 'event_delivery', 'preparation_internal',
            'solver_unavailable', 'candidate_budget', 'solver_timeout_or_unproven', 'solver_failure',
            'invalid_solution', 'solver_configuration', 'solver_child_uninterruptible', 'solver_version_mismatch'}
        code = getattr(exc, 'code', None)
        code = code if type(code) is str and code in safe_codes else 'not_available'
        result = {'status': 'INCOMPLETE', 'phase': phase, 'error_code': phase + '_failed',
                  'error_type': error_type, 'plan_code': code,
                  'gpu_used': False, 'model_weights_loaded': False, 'mfu': None}
    _send(fd, {'event': 'result', 'result': result})
    os.close(fd)
    return 0 if result['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
