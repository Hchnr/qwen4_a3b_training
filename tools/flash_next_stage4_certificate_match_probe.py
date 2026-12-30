"""CPU-only actual Action58 capture against a pinned historical LP certificate."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import json
import os
import time
from unittest.mock import patch

_CERTIFICATE_VALID = False


def _send(fd, event):
    os.write(fd, (json.dumps({**event, 'stamp_ns':time.monotonic_ns()}, sort_keys=True) + '\n').encode())


def _run(fd):
    global _CERTIFICATE_VALID
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU only')
    import torch
    from qwen_sft.config import load_run_settings
    from qwen_sft.data import action58, windows
    from qwen_sft.data.action58 import LoaderRuntime, build_action58_loader
    from tools.flash_next_stage4_real_data_audit import _readonly_metadata
    from tools.flash_next_stage4_certificate_match import (load_private_certificate, capture_node_for_match,
                                                            compare_captures)
    certificate = load_private_certificate()
    _CERTIFICATE_VALID = True
    torch.set_num_threads(1)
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
            base = build_action58_loader(settings, runtime)
            def progress(event, rank, elapsed_ns, peak_rss):
                payload = {'event':event}
                if rank is not None: payload['source_rank'] = rank
                if elapsed_ns is not None: payload['elapsed_ns'] = elapsed_ns
                if peak_rss is not None: payload['peak_process_rss_bytes'] = peak_rss
                _send(fd, payload)
            captures, _ = capture_node_for_match(base, runtime=runtime, settings=settings, on_progress=progress,
                max_prepare_seconds=1200, max_capture_seconds=180, max_rss_bytes=8 << 30)
            _send(fd, {'event':'match_started'})
            result = compare_captures(captures, certificate)
            if result not in ('matched', 'not_matched'):
                raise ValueError('invalid comparison')
            _send(fd, {'event':'match_done'})
            return {'match':result, 'independent_certificate_valid':True}
    finally:
        runtime.close()


def main():
    fd = int(os.environ['FRESH_MATCH_RESULT_FD'])
    _send(fd, {'event':'startup'})
    try:
        with open(os.devnull,'w') as quiet, redirect_stdout(quiet), redirect_stderr(quiet):
            result = _run(fd)
    except BaseException:
        result = {'match':'unknown', 'independent_certificate_valid':_CERTIFICATE_VALID}
    _send(fd, {'event':'result', 'result':result})
    os.close(fd)
    return 0 if result['match'] in ('matched','not_matched') else 1


if __name__ == '__main__':
    raise SystemExit(main())
