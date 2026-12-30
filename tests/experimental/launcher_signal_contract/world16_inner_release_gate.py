"""Separately report inner-supervisor evidence; outer subreaper owns cleanup."""
import json
from pathlib import Path


def assess_inner_echild(base, node):
    marker = base/'inner-intent.json'
    if not marker.exists(): return 'NOT_STARTED'
    if marker.is_symlink() or not marker.is_file(): return 'UNKNOWN'
    try:
        intent = json.loads(marker.read_text())
        if intent.get('node') != node or type(intent.get('pid')) is not int or intent['pid'] <= 1:
            return 'UNKNOWN'
        inner = Path('/tmp/flash-ga4-omp16-c90104')
        result = inner/f'launcher-supervisor-result-node{node}.json'
        ready = inner/f'launcher-trace-ready-node{node}.json'
        if any(p.is_symlink() or not p.is_file() for p in (result, ready)): return 'UNKNOWN'
        r, t = json.loads(result.read_text()), json.loads(ready.read_text())
        if t.get('supervisor_pid') != intent['pid']: return 'UNKNOWN'
        if (r.get('tree_empty_echild') is True and r.get('locks_retained_until_echild') is True
                and r.get('acquired_lock_count') == 16): return 'PROVEN'
        return 'NOT_PROVEN'
    except (OSError, ValueError, TypeError):
        return 'UNKNOWN'
