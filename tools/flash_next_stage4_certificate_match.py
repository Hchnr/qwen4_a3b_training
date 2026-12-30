"""Private historical LP certificate and fresh Action58 geometry matching.

This research-only helper never logs or serializes actual occurrences, geometry,
source identities or sample hashes. A match applies the historical lower bound
only to the captured update and stated capacities, not to other recipes/steps.
"""
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import threading
import time

from tools.flash_next_stage4_fresh_plan import (FreshSourceCapture, NodePreparationMetrics, _dims,
    _process_peak_rss_bytes, _validated_source, capture_fresh_action58_update, validate_project_action58_binding)
from tools.flash_next_stage4_lp_certificate_verify import verify_certificate

CERT_DIR = Path('/tmp/flash-ga3-lp-private-_bh0o8tf')
_EXPECTED = {
    'certificate.json': '73c84ac7d0d0cbdbecdf7e1dba407de79d854e150603ac4e340b72b3349efd96',
    'patterns.json': 'bacda3157aedd6e0e7414a26b4c79c0356d97401e20398cd1d3e68aa24348268',
    'verify.py': '7039fd8004f1b87b80ae6f621b1580ac395c2b02af681c35dfdea974849e0794',
}


@dataclass(frozen=True, repr=False)
class PrivateCertificate:
    types: tuple

    def __repr__(self):
        return '<private verified historical geometry certificate>'

    def __reduce__(self):
        raise RuntimeError('private certificate cannot be serialized')

    __getstate__ = __reduce__


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def load_private_certificate(root=CERT_DIR):
    """Authenticate fixed private files and rerun standalone exact certificate."""
    root = Path(root)
    if not root.is_absolute() or root.parent != Path('/tmp'):
        raise ValueError('private certificate rejected')
    try:
        directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            info = os.fstat(directory)
            if (info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700
                    or set(os.listdir(directory)) != set(_EXPECTED)):
                raise ValueError('certificate directory mismatch')
            values = {}
            for name, expected in _EXPECTED.items():
                fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=directory)
                try:
                    before = os.fstat(fd)
                    if (not stat.S_ISREG(before.st_mode) or before.st_uid != os.geteuid()
                            or stat.S_IMODE(before.st_mode) != 0o600 or before.st_size > 1 << 20):
                        raise ValueError('certificate file properties differ')
                    with os.fdopen(fd, 'rb') as stream:
                        fd = None
                        content = stream.read((1 << 20) + 1)
                        after = os.fstat(stream.fileno())
                    named = os.stat(name, dir_fd=directory, follow_symlinks=False)
                    if (_identity(before) != _identity(after) or _identity(before) != _identity(named)
                            or hashlib.sha256(content).hexdigest() != expected):
                        raise ValueError('certificate file differs')
                    values[name] = content
                finally:
                    if fd is not None:
                        os.close(fd)
        finally:
            os.close(directory)
        # The script copied into the certificate directory is the independently
        # reviewed pure-Python verifier; bind this module's implementation to it.
        verifier = Path(__file__).with_name('flash_next_stage4_lp_certificate_verify.py')
        if hashlib.sha256(verifier.read_bytes()).hexdigest() != _EXPECTED['verify.py']:
            raise ValueError('verifier source differs')
        certificate = json.loads(values['certificate.json'])
        patterns = json.loads(values['patterns.json'])
        verdict = verify_certificate(certificate, patterns)
        if (verdict.get('status') != 'PASS' or verdict.get('occurrence_count') != 63
                or verdict.get('geometry_type_count') != 23 or verdict.get('pattern_count') != 953
                or verdict.get('bound_numerator') != 2499999975
                or verdict.get('bound_denominator') != 100000000
                or verdict.get('proved_at_least_bins') != 25):
            raise ValueError('certificate result differs')
        return PrivateCertificate(tuple(tuple(row) for row in certificate['types']))
    except Exception:
        raise ValueError('private certificate rejected') from None


def compare_captures(captures, certificate):
    """Compare complete actual geometry occurrence multisets, without output."""
    if (type(certificate) is not PrivateCertificate or type(captures) not in (tuple, list)
            or len(captures) != 8 or any(type(item) is not FreshSourceCapture for item in captures)):
        raise ValueError('capture comparison rejected')
    ordered = sorted(captures, key=lambda item: item.rank)
    if ([item.rank for item in ordered] != list(range(8)) or any(len(item.records) != 4 for item in ordered)
            or any(item.source_fingerprints != ordered[0].source_fingerprints for item in ordered)):
        raise ValueError('capture comparison rejected')
    _, samples = _validated_source(tuple(pack for item in ordered for pack in item.records), 0, 1)
    actual = Counter(_dims(sample) for sample in samples.values())
    expected = Counter({(length, vision): count for length, vision, count in certificate.types})
    return 'matched' if actual == expected else 'not_matched'


def _current_process_rss_bytes():
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):
            parts=line.split()
            if len(parts)==3 and parts[2]=='kB':return int(parts[1])*1024
    raise RuntimeError('current process RSS unavailable')


class _IncrementalRssGuard:
    """Sample resident growth over capture start; node monitor remains required."""
    def __init__(self):
        self.baseline=_current_process_rss_bytes();self.peak=0;self.error=False
        self._lock=threading.Lock();self._stop=threading.Event()
        self._thread=threading.Thread(target=self._run,name='private-capture-rss',daemon=True)
        self._thread.start()

    def _sample(self):
        try:value=max(0,_current_process_rss_bytes()-self.baseline)
        except Exception:
            with self._lock:self.error=True
            return
        with self._lock:self.peak=max(self.peak,value)

    def _run(self):
        while not self._stop.wait(.1):self._sample()

    def value(self):
        self._sample()
        with self._lock:
            if self.error:raise RuntimeError('capture RSS sampling unavailable')
            return self.peak

    def close(self):
        self._stop.set();self._thread.join(timeout=2)
        if self._thread.is_alive():raise RuntimeError('capture RSS sampler did not stop')


def capture_node_for_match(base_loader, *, runtime, settings, on_progress,
                           max_prepare_seconds=1200, max_capture_seconds=180, max_rss_bytes=8 << 30,
                           rank_offset=0, rss_mode='absolute'):
    """Capture eight actual source ranks sequentially, without planning or saving."""
    from qwen_sft.data.loader import TransactionalLoader
    if (type(base_loader) is not TransactionalLoader or base_loader.dp_rank not in (0,rank_offset) or base_loader.dp_size != 16
            or base_loader.grad_accumulation != 4 or base_loader.schedule.mode != 'fixed'
            or base_loader.physical_workers or base_loader.prefetch_limit or base_loader.iteration != 0
            or base_loader.pending or base_loader._started or base_loader._closed
            or base_loader.pack_token_budget != 2048 or not callable(on_progress)
            or type(rank_offset) is not int or rank_offset not in (0,8)
            or type(max_rss_bytes) is not int or max_rss_bytes <= 0 or rss_mode not in ('absolute','incremental')
            or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0
                   for x in (max_prepare_seconds, max_capture_seconds))
            or max_capture_seconds > max_prepare_seconds):
        raise ValueError('source capture rejected')
    validate_project_action58_binding(base_loader, runtime, settings)
    captures, elapsed, rss = [], [], []
    rss_guard=_IncrementalRssGuard() if rss_mode=='incremental' else None
    started = time.monotonic_ns()
    deadline = started + int(max_prepare_seconds * 1e9)
    def check_budget():
        now, peak = time.monotonic_ns(), rss_guard.value() if rss_guard else _process_peak_rss_bytes()
        if now >= deadline or peak > max_rss_bytes:
            raise RuntimeError('source capture budget exceeded')
        return now, peak
    try:
        for rank in range(rank_offset,rank_offset+8):
            capture_started, _ = check_budget()
            on_progress('source_started', rank, None, None)
            peer = TransactionalLoader(base_loader.schedule,
                {key: sharder.blocks for key, sharder in base_loader._sharders.items()}, base_loader.fetch,
                dp_rank=rank, dp_size=16, grad_accumulation=4, fingerprints=base_loader._fingerprints,
                execution=base_loader._execution['settings'], logical_workers=base_loader._workers,
                max_candidate_skips=base_loader.max_candidate_skips, physical_workers=0, prefetch_limit=0,
                samples_per_microbatch=base_loader.samples_per_microbatch,
                pack_token_budget=base_loader.pack_token_budget, collate=base_loader.collate)
            captures.append(capture_fresh_action58_update(peer, precompute_mrope=settings.data.precompute_mrope))
            finished, peak = check_budget()
            if finished - capture_started > max_capture_seconds * 1e9:
                raise RuntimeError('source capture time exceeded')
            elapsed.append(finished - capture_started); rss.append(peak)
            on_progress('source_done', rank, elapsed[-1], peak)
        finished, _ = check_budget()
        return tuple(captures), NodePreparationMetrics(tuple(elapsed), tuple(rss), finished - started)
    except Exception:
        raise RuntimeError('source capture rejected') from None
    finally:
        if rss_guard is not None:rss_guard.close()
