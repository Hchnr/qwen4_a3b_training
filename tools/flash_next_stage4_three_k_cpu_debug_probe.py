"""One node-1 leader capture/solver diagnostic; no model or GPU."""
from contextlib import ExitStack,redirect_stderr,redirect_stdout
import os
from pathlib import Path
from unittest.mock import patch
from tools.flash_next_stage4_certificate_match_probe import _send


def run(fd):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU-only required')
    import torch
    from qwen_sft.config import load_run_settings
    from qwen_sft.data import action58,windows
    from qwen_sft.data.action58 import LoaderRuntime,build_action58_loader
    from tools.flash_next_stage4_certificate_match import capture_node_for_match
    from tools.flash_next_stage4_real_data_audit import _readonly_metadata
    from tools.flash_next_stage4_three_k_fresh_solver import make_fresh_binding
    from tools.flash_next_stage4_three_k_loader import source_settings_for_3k_variant
    torch.set_num_threads(1)
    settings=source_settings_for_3k_variant(load_run_settings(
        'configs/run/flash_next_16gpu_3k_frozen_engram_bucketed_ga2_research.toml'),'B')
    runtime=LoaderRuntime()
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(action58.dist,'is_initialized',return_value=True))
            stack.enter_context(patch.object(action58.dist,'get_rank',return_value=8))
            stack.enter_context(patch.object(action58.dist,'get_world_size',return_value=16))
            stack.enter_context(patch.object(action58.dist,'all_gather_object',
                side_effect=lambda out,value,group=None:out.__setitem__(slice(None),[value]*16)))
            stack.enter_context(patch.object(windows,'load_episode_metadata',side_effect=_readonly_metadata))
            base=build_action58_loader(settings,runtime)
            def progress(event,rank,elapsed_ns,peak_rss):
                payload={'event':event}
                if rank is not None:payload['source_rank']=rank-8
                if elapsed_ns is not None:payload['elapsed_ns']=elapsed_ns
                if peak_rss is not None:payload['peak_process_rss_bytes']=peak_rss
                _send(fd,payload)
            captures,_=capture_node_for_match(base,runtime=runtime,settings=settings,on_progress=progress,
                max_prepare_seconds=1200,max_capture_seconds=180,max_rss_bytes=8<<30,rank_offset=8,
                rss_mode='incremental')
            _send(fd,{'event':'match_started'})
            make_fresh_binding(captures,node=1,timeout=30)
            _send(fd,{'event':'match_done'})
            return {'match':'matched','independent_certificate_valid':True}
    finally:runtime.close()


def main():
    from tools import flash_next_stage4_safe_diagnostics as diagnostics
    diagnostics.FILES=diagnostics.FILES | {'flash_next_stage4_certificate_match.py',
        'flash_next_stage4_three_k_fresh_solver.py','flash_next_stage4_three_k_cpu_debug_probe.py'}
    fd=int(os.environ['FRESH_MATCH_RESULT_FD']);_send(fd,{'event':'startup'})
    error=None
    try:
        with open(os.devnull,'w') as quiet,redirect_stdout(quiet),redirect_stderr(quiet):result=run(fd)
    except BaseException as exc:
        error=exc;result={'match':'unknown','independent_certificate_valid':False}
    if error is not None:
        with (Path(os.environ['TMPDIR'])/'safe-error.jsonl').open('x') as out,redirect_stderr(out):
            diagnostics.emit('rank',error)
    _send(fd,{'event':'result','result':result});os.close(fd)
    return 0 if result['match']=='matched' else 1


if __name__=='__main__':raise SystemExit(main())
