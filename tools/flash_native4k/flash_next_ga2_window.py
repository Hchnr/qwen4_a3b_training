"""Strict mode and provisional coordinator-window checks for GA2 diagnostics."""
import json
from pathlib import Path
import re


def check_mode(steps, environ, session):
    if type(steps) is not int or steps not in (12,60):
        raise ValueError('GA2 diagnostic horizon must be 12 or 60')
    if not isinstance(session,str) or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{15,127}',session) is None:
        raise ValueError('GA2 requires a run-unique safe session')
    window=environ.get('QWEN_FLASH_MFU_WINDOW')
    runtime_session=environ.get('QWEN_FLASH_MFU_SESSION')
    if steps==12:
        if window is not None or runtime_session is not None:
            raise ValueError('12-step diagnostic must not enable an MFU window')
        return None
    if window!='10:59' or runtime_session!=session:
        raise ValueError('60-step diagnostic requires matching session and MFU window 10:59')
    return window


def check_candidate(path, session):
    p=Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError('missing provisional MFU timing candidate')
    row=json.loads(p.read_text())
    expected={'status':'PROVISIONAL_REQUIRES_ZERO_LAUNCHER_EXIT_AND_16_RANK_TRACES',
              'timing_scope':'coordinator_monotonic_encloses_all_ranks_and_updates',
              'first_iteration':10,'last_iteration':59,'world_size':16,
              'completed_updates_per_rank':50,'session':session}
    if not isinstance(row,dict) or any(row.get(k)!=v for k,v in expected.items()):
        raise ValueError('provisional MFU candidate identity or iteration window differs')
    start,end=row.get('coordinator_start_ns'),row.get('coordinator_end_ns')
    if type(start) is not int or type(end) is not int or start<0 or end<=start:
        raise ValueError('invalid provisional coordinator times')
    return row
