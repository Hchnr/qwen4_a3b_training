"""Offline, read-only inspection of six private plan steps against supplied sources.

This is not a training loader. It reads no samples from datasets, creates no
TokenBatch, has no optimizer/commit or checkpoint semantics and cannot resume.
The caller receives sensitive records and must never log or publish them.
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import stat

if __package__:
    from .flash_next_stage4_private_plan import audit_plans, build, read_inputs
else:
    from flash_next_stage4_private_plan import audit_plans, build, read_inputs


def _read_private_directory(directory):
    directory = Path(directory)
    if not directory.is_absolute() or directory.parent != Path('/tmp'):
        raise ValueError('private plan must be an immediate child of /tmp')
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    directory_fd = os.open(directory, flags)
    try:
        info = os.fstat(directory_fd)
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
            raise ValueError('private directory ownership or mode mismatch')
        names = {'node0.json', 'node1.json', 'summary.json'}
        if set(os.listdir(directory_fd)) != names:
            raise ValueError('private directory inventory mismatch')
        content = {}
        for name in sorted(names):
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=directory_fd)
            try:
                file_info = os.fstat(fd)
                if (not stat.S_ISREG(file_info.st_mode) or file_info.st_uid != os.geteuid()
                        or stat.S_IMODE(file_info.st_mode) != 0o600 or file_info.st_size > 16 << 20):
                    raise ValueError('private file ownership, mode, or size mismatch')
                with os.fdopen(fd, 'r', encoding='utf-8') as stream:
                    fd = None
                    content[name] = json.load(stream)
            finally:
                if fd is not None:
                    os.close(fd)
        return {node: content[f'node{node}.json'] for node in (0, 1)}, content['summary.json']
    finally:
        os.close(directory_fd)


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


def _digest(stream):
    stream.seek(0)
    digest = hashlib.sha256()
    while True:
        block = stream.read(1 << 20)
        if not block:
            return digest.hexdigest()
        digest.update(block)


def _rebuild_against_archive(trace_root, archive_path, expected_digest):
    if not isinstance(expected_digest, str) or not re.fullmatch('[0-9a-f]{64}', expected_digest):
        raise ValueError('archive digest required')
    archive_path = Path(archive_path)
    fd = os.open(archive_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    with os.fdopen(fd, 'rb') as stream:
        initial = os.fstat(stream.fileno())
        if not stat.S_ISREG(initial.st_mode) or _identity(initial) != _identity(os.stat(archive_path, follow_symlinks=False)):
            raise ValueError('archive identity invalid')
        if not hmac.compare_digest(_digest(stream), expected_digest):
            raise ValueError('archive digest mismatch')
        stream.seek(0)
        grouped, templates, matched = read_inputs(trace_root, archive_path, archive_fileobj=stream)
        if (_identity(initial) != _identity(os.fstat(stream.fileno()))
                or _identity(initial) != _identity(os.stat(archive_path, follow_symlinks=False))
                or not hmac.compare_digest(_digest(stream), expected_digest)
                or _identity(initial) != _identity(os.fstat(stream.fileno()))
                or _identity(initial) != _identity(os.stat(archive_path, follow_symlinks=False))):
            raise ValueError('archive changed while reading')
    return build(grouped, templates, matched)


class PrivateReplayReader:
    """Single-threaded metadata-only inspection; no trainer protocol.

    Source inputs and Python code must be trusted and stable during validation.
    Caller-provided digests are consistency constraints, not independent trust.
    """

    def __init__(self, directory, *, trace_root, redacted_archive, archive_sha256, rank, variant):
        if type(rank) is not int or not 0 <= rank < 16 or variant not in ('A', 'A_prime', 'B', 'C'):
            raise ValueError('invalid replay rank or variant')
        try:
            documents, summary = _read_private_directory(directory)
            audit_plans(documents, summary)
            expected, expected_summary = _rebuild_against_archive(trace_root, redacted_archive, archive_sha256)
            if documents != expected or summary != expected_summary:
                raise ValueError('private plan differs from authoritative rebuild')
        except Exception:
            raise ValueError('private replay source or plan validation failed') from None
        self._groups = copy.deepcopy(documents[rank // 8]['steps'])
        self._rank, self._variant, self._next_step, self._closed = rank, variant, 10, False

    def read_step(self, step):
        """Return a private deep copy of the next rank's metadata-only packs."""
        if self._closed:
            raise RuntimeError('private replay reader is closed')
        if type(step) is not int or step != self._next_step or step > 15:
            raise ValueError('private replay requires consecutive steps 10 through 15')
        group = self._groups[step - 10]
        if self._variant == 'A':
            source = [row for row in group['source_packs'] if row['origin_rank'] == self._rank]
            source.sort(key=lambda row: row['pack_slot'])
            packs = [[{'origin_rank': row['origin_rank'], 'pack_slot': row['pack_slot'],
                       'sample_slot': ordinal, 'sample': sample}
                      for ordinal, sample in enumerate(row['fingerprint_fields']['samples'])]
                     for row in source]
        else:
            packs = group['variants'][self._variant][self._rank % 8]['packs']
        result = {'step': step, 'target_rank': self._rank, 'variant': self._variant,
                  'training_authorized': False, 'packs': copy.deepcopy(packs)}
        self._next_step += 1
        return result

    def close(self):
        self._groups = ()
        self._closed = True

    def _unsupported(self, *args, **kwargs):
        raise RuntimeError('private replay is offline only and cannot train, commit, checkpoint, or resume')

    __iter__ = __next__ = __getstate__ = __reduce__ = _unsupported
    save_state = restore_state = state_dict = load_state_dict = commit_update = _unsupported
