#!/usr/bin/env python3
"""Diagnostic-only local HF source cache; NEVER an authorization to train.

The caller supplies a trusted manifest SHA-256 out of band. The existing import
proof does not contain HF payload digests: building a source manifest is a new
full-source observation, not a proof validation. No production replay is wired
here; every rank must still independently compare its live model to source bytes.
"""
import argparse
import ctypes
import errno
import fcntl
import struct
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile

CHUNK = 4 * 1024 * 1024


def digest_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        before = os.fstat(f.fileno())
        while data := f.read(CHUNK):
            h.update(data)
        after = os.fstat(f.fileno())
    now = path.lstat()
    def ident(s): return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_mode)
    if not stat.S_ISREG(now.st_mode) or ident(before) != ident(after) or ident(after) != ident(now):
        raise ValueError(f'file changed while hashing: {path}')
    return h.hexdigest(), now.st_size


def inventory(root):
    """Reject links and special files, including symlinked parent directories."""
    items = []
    for current, dirs, files in os.walk(root, followlinks=False):
        for name in sorted(dirs + files):
            p = Path(current) / name
            mode = p.lstat().st_mode
            if stat.S_ISDIR(mode):
                continue
            if not stat.S_ISREG(mode):
                raise ValueError(f'non-regular source entry: {p}')
            items.append(p.relative_to(root).as_posix())
    return sorted(items)


def read_json(path):
    with open(path, 'rb') as f:
        return json.load(f)


def manifest_source(source, proof, expected_proof_sha):
    source = Path(source).resolve(strict=True)
    proof = Path(proof).resolve(strict=True)
    actual, _ = digest_file(proof)
    if actual != expected_proof_sha:
        raise ValueError('proof digest mismatch')
    p = read_json(proof)
    if p.get('kind') != 'INTEGRITY_BINDING_REQUIRES_FRESH_REPLAY' or p.get('source') != str(source):
        raise ValueError('proof identity mismatch')
    names = inventory(source)
    files = []
    for name in names:
        sha, size = digest_file(source / name)
        files.append({'path': name, 'size': size, 'sha256': sha})
    if inventory(source) != names:
        raise ValueError('source inventory changed')
    return {'schema': 1, 'kind': 'DIAGNOSTIC_HF_SOURCE_OBSERVATION_NOT_TRAINING_AUTHORIZATION',
            'logical_source': str(source), 'proof_sha256': actual, 'files': files}


def load_manifest(path, expected_sha):
    path = Path(path)
    actual, _ = digest_file(path)
    if actual != expected_sha:
        raise ValueError('manifest digest mismatch')
    m = read_json(path)
    if m.get('schema') != 1 or m.get('kind') != 'DIAGNOSTIC_HF_SOURCE_OBSERVATION_NOT_TRAINING_AUTHORIZATION':
        raise ValueError('unexpected manifest schema')
    files = m.get('files')
    if not isinstance(files, list) or not files:
        raise ValueError('empty manifest')
    paths = []
    for e in files:
        name = e.get('path')
        if (not isinstance(name, str) or not name or name.startswith('/') or
            any(p in ('', '.', '..') for p in name.split('/')) or
            type(e.get('size')) is not int or e['size'] < 0 or
            not isinstance(e.get('sha256'), str) or len(e['sha256']) != 64 or
            any(c not in '0123456789abcdef' for c in e['sha256'])):
            raise ValueError('invalid manifest entry')
        paths.append(name)
    if paths != sorted(set(paths)):
        raise ValueError('duplicate or unsorted manifest path')
    return m


def verify_tree(root, manifest):
    root = Path(root).resolve(strict=True)
    entries = manifest['files']
    if inventory(root) != [e['path'] for e in entries]:
        raise ValueError('cache inventory mismatch')
    for e in entries:
        sha, size = digest_file(root / e['path'])
        if size != e['size'] or sha != e['sha256']:
            raise ValueError(f'cache bytes mismatch: {e["path"]}')
    return {'status': 'BYTE_MATCH_AT_VERIFICATION_TIME_ONLY',
            'training_use': 'FORBIDDEN_WITHOUT_FULL_REPLAY_AND_IMMUTABILITY',
            'logical_source': manifest['logical_source'], 'files': len(entries)}


def rename_noreplace(source, destination):
    """Atomically publish on Linux; never overwrite even an empty directory."""
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        renameat2 = libc.renameat2
    except AttributeError as exc:
        raise OSError(errno.ENOSYS, 'renameat2 unavailable; refusing publication') from exc
    renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    renameat2.restype = ctypes.c_int
    if renameat2(-100, os.fsencode(source), -100, os.fsencode(destination), 1) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(destination))


def populate(source, destination, manifest):
    source = Path(source).resolve(strict=True)
    destination = Path(destination).absolute()
    parent = destination.parent.resolve(strict=True)
    destination = parent / destination.name
    if str(source) != manifest['logical_source']:
        raise ValueError('logical source mismatch')
    if destination.exists() or destination.is_symlink() or destination.is_relative_to(source):
        raise ValueError('destination exists or is inside source')
    if inventory(source) != [e['path'] for e in manifest['files']]:
        raise ValueError('source inventory differs from manifest')
    temp = Path(tempfile.mkdtemp(prefix='.flash-cache-incomplete-', dir=parent))
    try:
        for e in manifest['files']:
            src = source / e['path']
            out = temp / e['path']
            out.parent.mkdir(parents=True, exist_ok=True)
            with src.open('rb') as f, out.open('xb') as g:
                before = os.fstat(f.fileno())
                h = hashlib.sha256(); count = 0
                while data := f.read(CHUNK):
                    h.update(data); count += len(data); g.write(data)
                g.flush(); os.fsync(g.fileno())
                after = os.fstat(f.fileno())
            now = src.lstat()
            ident = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_mode)
            if (not stat.S_ISREG(now.st_mode) or ident(before) != ident(after) or ident(after) != ident(now)
                    or count != e['size'] or h.hexdigest() != e['sha256']):
                raise ValueError(f'source changed or bytes mismatch: {e["path"]}')
            out.chmod(0o444)
        verify_tree(temp, manifest)
        rename_noreplace(temp, destination)
        parent_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
        try: os.fsync(parent_fd)
        finally: os.close(parent_fd)
    finally:
        shutil.rmtree(temp, ignore_errors=True)
    return verify_tree(destination, manifest)


def immutable_local_view(cache):
    """Fail closed unless a read-only mount and immutable inodes are observed.

    This is an admission check, not a defence against a privileged adversary
    who can remount, alter block storage or remove immutable flags later.
    """
    cache = Path(cache).resolve(strict=True)
    records = []
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        fields = line.split()
        if len(fields) < 10 or '-' not in fields:
            raise ValueError('invalid mountinfo')
        # Kernel mountinfo escapes spaces, tab, newline and backslash as octal.
        import re
        path = re.sub(r'\\([0-7]{3})', lambda m: chr(int(m.group(1), 8)), fields[4])
        records.append((Path(path), set(fields[5].split(','))))
    ancestors = [(p, opts) for p, opts in records if cache == p or cache.is_relative_to(p)]
    if not ancestors:
        raise ValueError('cache mount not found')
    mount, opts = max(ancestors, key=lambda item: len(item[0].parts))
    if 'ro' not in opts or 'rw' in opts:
        raise ValueError('cache mount is not read-only')
    if any(p != cache and p.is_relative_to(cache) for p, _ in records):
        raise ValueError('nested cache mount is forbidden')
    root_dev = cache.stat().st_dev
    paths = [cache]
    for current, dirs, files in os.walk(cache, followlinks=False):
        paths.extend(Path(current) / n for n in dirs + files)
    for path in paths:
        st = path.lstat()
        if st.st_dev != root_dev or not (stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode)):
            raise ValueError('cache has non-regular inode or different device')
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | (os.O_DIRECTORY if stat.S_ISDIR(st.st_mode) else 0))
            try:
                opened = os.fstat(fd)
                if (opened.st_dev, opened.st_ino) != (st.st_dev, st.st_ino):
                    raise ValueError('inode changed during immutable check')
                flags = struct.unpack('I', fcntl.ioctl(fd, 0x80086601, struct.pack('I', 0)))[0]
            finally:
                os.close(fd)
        except (OSError, ValueError) as exc:
            raise ValueError(f'cannot verify cache immutable inode: {path}') from exc
        if not flags & 0x10:
            raise ValueError(f'cache inode lacks immutable flag: {path}')
    return {'mount': str(mount), 'device': root_dev, 'inodes': len(paths)}


def bind_diagnostic_identity(*, cache, manifest_path, manifest_sha256, proof_path, proof_sha256, logical_source):
    """Bind a verified physical view to its logical HF identity; no replay hook.

    The current proof must separately pass the existing complete validation;
    SHA equality here only binds the caller's independently trusted bytes.
    """
    m = load_manifest(manifest_path, manifest_sha256)
    proof_path = Path(proof_path).resolve(strict=True)
    actual, _ = digest_file(proof_path)
    proof = read_json(proof_path)
    source = str(Path(logical_source).resolve(strict=True))
    if (actual != proof_sha256 or m.get('proof_sha256') != proof_sha256
            or m.get('logical_source') != source or proof.get('source') != source
            or proof.get('kind') != 'INTEGRITY_BINDING_REQUIRES_FRESH_REPLAY'):
        raise ValueError('proof, logical source and manifest identity mismatch')
    before = immutable_local_view(cache)
    verify_tree(cache, m)
    after = immutable_local_view(cache)
    if before != after:
        raise ValueError('immutable cache view changed during verification')
    return {'logical_source': source, 'physical_source': str(Path(cache).resolve(strict=True)),
            'manifest_sha256': manifest_sha256, 'proof_sha256': proof_sha256,
            'view': after, 'training_use': 'FORBIDDEN_UNTIL_FULL_REPLAY_AND_PRODUCTION_BINDING'}


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='command', required=True)
    make = sub.add_parser('manifest'); make.add_argument('--source', required=True); make.add_argument('--proof', required=True); make.add_argument('--proof-sha256', required=True); make.add_argument('--output', required=True)
    for command in ('populate', 'verify'):
        x = sub.add_parser(command); x.add_argument('--manifest', required=True); x.add_argument('--manifest-sha256', required=True); x.add_argument('--cache', required=True)
        if command == 'populate': x.add_argument('--source', required=True)
    a = p.parse_args()
    if a.command == 'manifest':
        result = manifest_source(a.source, a.proof, a.proof_sha256)
        with open(a.output, 'x') as f:
            json.dump(result, f, sort_keys=True, separators=(',', ':')); f.write('\n'); f.flush(); os.fsync(f.fileno())
        print(json.dumps({'manifest_sha256': digest_file(Path(a.output))[0], 'training_use': 'FORBIDDEN'}))
    else:
        m = load_manifest(a.manifest, a.manifest_sha256)
        print(json.dumps(populate(a.source, a.cache, m) if a.command == 'populate' else verify_tree(a.cache, m), sort_keys=True))

if __name__ == '__main__': main()
