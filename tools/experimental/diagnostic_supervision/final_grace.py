"""Unwired, fail-closed local supervisor experiment; no signaling code.

A structurally valid marker is trusted only from an internal same-user writer;
this interface cannot cryptographically attest a WORLD collective. The caller
must verify local rank identities against a trusted registry or live /proc tree.
"""
import hashlib
import json
import math
import os
import re
import stat
from pathlib import Path

MAX_MARKER_BYTES = 65536
ELIGIBLE_NAMES = frozenset(('gpu', 'progress'))


def _no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key')
        result[key] = value
    return result


def read_marker(path):
    """Read a small, stable regular file; reject symlinks and nonregular files."""
    fd = os.open(os.fspath(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= MAX_MARKER_BYTES:
            raise ValueError('invalid marker file type or size')
        parts, remaining = [], MAX_MARKER_BYTES + 1
        while remaining:
            data = os.read(fd, remaining)
            if not data:
                break
            parts.append(data)
            remaining -= len(data)
        raw = b''.join(parts)
        after = os.fstat(fd)
        fingerprint = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
        if fingerprint(before) != fingerprint(after) or len(raw) != before.st_size:
            raise ValueError('marker changed while reading')
        return (json.loads(raw, object_pairs_hook=_no_duplicate_keys),
                (hashlib.sha256(raw).hexdigest(), fingerprint(after)))
    finally:
        os.close(fd)


def validate_marker(value, *, run_id, stop_step, hostname, rank_identity_verified):
    if not callable(rank_identity_verified):
        raise ValueError('rank identity verification is required')
    if not isinstance(value, dict):
        raise ValueError('marker must be a JSON object')
    if (type(value.get('version')) is not int or value['version'] != 2
            or value.get('phase') != 'ALL_RANKS_FINAL_LATCHED'
            or type(value.get('run_id')) is not str or value['run_id'] != run_id
            or type(value.get('stop_step')) is not int or value['stop_step'] != stop_step
            or type(value.get('world_size')) is not int or value['world_size'] != 16
            or type(value.get('local_world_size')) is not int or value['local_world_size'] != 8):
        raise ValueError('marker header mismatch')
    reports = value.get('reports')
    if not isinstance(reports, list) or len(reports) != 16:
        raise ValueError('marker requires exactly 16 reports')
    by_rank = {}
    for index, row in enumerate(reports):
        if not isinstance(row, dict):
            raise ValueError('malformed rank report')
        r, local, host = row.get('rank'), row.get('local_rank'), row.get('host')
        if (type(r) is not int or not 0 <= r < 16 or r != index or r in by_rank
                or type(local) is not int or local != r % 8
                or type(row.get('run_id')) is not str or row['run_id'] != run_id
                or not isinstance(host, str) or not host
                or type(row.get('pid')) is not int or row['pid'] <= 1
                or type(row.get('starttime')) is not int or row['starttime'] <= 0
                or type(row.get('iteration')) is not int or row['iteration'] != stop_step
                or 'error' not in row or row['error'] is not None
                or row.get('committed') is not True or row.get('skipped') is not False
                or row.get('latch_armed') is not True):
            raise ValueError('rank report mismatch')
        by_rank[r] = row
    if set(by_rank) != set(range(16)):
        raise ValueError('missing rank report')
    hosts0 = {by_rank[r]['host'] for r in range(8)}
    hosts1 = {by_rank[r]['host'] for r in range(8, 16)}
    if len(hosts0) != 1 or len(hosts1) != 1 or hosts0 == hosts1 or hostname not in hosts0 | hosts1:
        raise ValueError('invalid two-node rank geometry')
    for host in hosts0 | hosts1:
        ids = [(x['pid'], x['starttime']) for x in by_rank.values() if x['host'] == host]
        if len(set(ids)) != 8 or len({pid for pid, _ in ids}) != 8:
            raise ValueError('duplicate local process identity')
    for row in by_rank.values():
        if row['host'] == hostname and rank_identity_verified(row) is not True:
            raise ValueError('local rank identity not verified')
    return True


def registered_rank_verifier(registry, *, root_identity):
    """Bind to a separately captured trusted registry, never to marker contents.

    Registry values are (pid, starttime, local_rank, hostname, root_identity).
    The caller must itself establish ancestry, liveness and stable PID/starttime
    before recording each entry; this function does not read /proc or do so.
    """
    if not isinstance(registry, dict) or not registry:
        raise ValueError('a preverified local rank registry is required')
    snapshot = dict(registry)
    if (not isinstance(root_identity, tuple) or len(root_identity) != 2
            or any(type(x) is not int or x <= 0 for x in root_identity)):
        raise ValueError('root PID and starttime are required')
    def verify(report):
        expected = (report['pid'], report['starttime'], report['local_rank'], report['host'], root_identity)
        return snapshot.get(report['rank']) == expected
    return verify


class ExitGraceSupervisor:
    """Pure state machine around existing Supervisor object; never sends signals."""
    def __init__(self, guard, *, marker, run_id, stop_step, hostname,
                 grace_seconds, rank_identity_verified, peer_verified, peer_digest, reader=read_marker):
        if not isinstance(run_id, str) or re.fullmatch(r'[0-9a-f]{32}', run_id) is None:
            raise ValueError('run_id must be 32 lowercase hexadecimal characters')
        if type(stop_step) is not int or stop_step <= 0:
            raise ValueError('invalid stop step')
        if (type(grace_seconds) not in (int, float) or not math.isfinite(grace_seconds)
                or not 0 < grace_seconds <= 300):
            raise ValueError('grace must be finite and between 0 and 300 seconds')
        if (not callable(rank_identity_verified) or not callable(reader)
                or not callable(peer_verified) or not callable(peer_digest)):
            raise ValueError('rank identity, authenticated peer verifier and marker reader required')
        if sorted(w.identity.name for w in guard.watches) != ['gpu', 'memory', 'progress']:
            raise ValueError('requires exactly memory, gpu and progress watches')
        self.guard, self.marker = guard, Path(marker)
        self.run_id, self.stop_step, self.hostname = run_id, stop_step, hostname
        self.grace_ns = int(grace_seconds * 1e9)
        self.rank_identity_verified, self.reader = rank_identity_verified, reader
        self.peer_verified = peer_verified
        self.peer_digest = peer_digest
        self.deadline, self.accepted_digest = None, None
        self.last_now = None

    def _failures(self, now):
        """Observe every watch; never let a GPU anomaly mask a memory failure."""
        failures = []
        try:
            self.guard.abort_file.stat()
        except FileNotFoundError:
            pass
        except OSError as exc:
            failures.append(('memory', f'local abort status unreadable: {exc}', False))
        else:
            failures.append(('memory', 'memory guard reported local abort', False))
        for watch in self.guard.watches:
            name = watch.identity.name
            if not self.guard.alive(watch.identity):
                failures.append((name, f'{name} exited or identity changed', False))
                continue
            previous, changed = self.guard.last[name]
            try:
                size = watch.path.stat().st_size
            except FileNotFoundError:
                size = 0
            except OSError as exc:
                failures.append((name, f'{name} sample stat failed: {exc}', False))
                continue
            if size < previous:
                failures.append((name, f'{name} sample file shrank', False))
                continue
            if size > previous:
                changed = now
            self.guard.last[name] = (size, changed)
            if now - changed >= self.guard.stale_ns:
                failures.append((name, f'{name} samples stale', name in ELIGIBLE_NAMES))
        return failures

    def check(self, now):
        if type(now) is not int or now < 0 or (self.last_now is not None and now < self.last_now):
            return 'supervisor monotonic clock invalid'
        self.last_now = now
        try:
            failures = self._failures(now)
        except Exception as exc:
            return f'supervisor check failed: {type(exc).__name__}: {exc}'
        for _, reason, eligible in failures:
            if not eligible:
                return reason
        if self.deadline is not None and now >= self.deadline:
            return 'end-stage grace deadline exceeded'
        peer_digest = self.peer_digest()
        if self.deadline is None and peer_digest is None:
            return failures[0][1] if failures else None
        try:
            marker, digest = self.reader(self.marker)
            # On initial admission verify live or previously registered rank
            # identities. Once admitted, ranks may legitimately exit: retain the
            # bound evidence, but fail closed if marker bytes change.
            if self.accepted_digest is None:
                if peer_digest != digest[0] or self.peer_verified(digest[0]) is not True:
                    raise ValueError('peer did not verify the identical final marker')
                validate_marker(marker, run_id=self.run_id, stop_step=self.stop_step,
                                hostname=self.hostname, rank_identity_verified=self.rank_identity_verified)
                self.accepted_digest = digest
                self.deadline = now + self.grace_ns
            elif digest != self.accepted_digest:
                return 'end-stage marker changed during grace'
        except Exception:
            return failures[0][1] if failures else 'end-stage marker unavailable during grace'
        return None
