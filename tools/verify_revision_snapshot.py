"""Verify an exported source snapshot byte-for-byte against a local Git commit."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tarfile


def digest(stream):
    h = hashlib.sha256()
    while block := stream.read(1024 * 1024):
        h.update(block)
    return h.hexdigest()


def verify(snapshot, repository, revision):
    root = Path(snapshot).resolve(strict=True)
    repository = Path(repository).resolve(strict=True)
    commit = subprocess.check_output(['git', '-C', str(repository), 'rev-parse', '--verify', revision+'^{commit}'], text=True).strip()
    if not commit.startswith(revision) or not 7 <= len(revision) <= 40 or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError('revision must be a hexadecimal prefix of the resolved commit')
    process = subprocess.Popen(['git', '-C', str(repository), 'archive', '--format=tar', commit], stdout=subprocess.PIPE)
    expected = set()
    try:
        with tarfile.open(fileobj=process.stdout, mode='r|') as archive:
            for entry in archive:
                name = PurePosixPath(entry.name)
                if name.is_absolute() or '..' in name.parts:
                    raise ValueError('unsafe archived path')
                if entry.isdir():
                    continue
                if not (entry.isfile() or entry.issym()):
                    raise ValueError('unsupported archived file type')
                expected.add(str(name))
                destination = root.joinpath(*name.parts)
                if any(parent.is_symlink() for parent in (destination.parent, *destination.parent.parents) if parent != root.parent):
                    raise ValueError(f'symlink parent in snapshot: {name}')
                if entry.issym():
                    if not destination.is_symlink() or os.readlink(destination) != entry.linkname:
                        raise ValueError(f'symlink mismatch: {name}')
                else:
                    if destination.is_symlink() or not destination.is_file():
                        raise ValueError(f'missing regular file: {name}')
                    if bool(destination.stat().st_mode & 0o111) != bool(entry.mode & 0o111):
                        raise ValueError(f'executable mode mismatch: {name}')
                    with destination.open('rb') as actual, archive.extractfile(entry) as original:
                        if digest(actual) != digest(original):
                            raise ValueError(f'file content mismatch: {name}')
        if process.wait() != 0:
            raise ValueError('git archive failed')
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    actual = {str(path.relative_to(root).as_posix()) for path in root.rglob('*') if path.is_file() or path.is_symlink()}
    if actual != expected:
        raise ValueError(f'snapshot inventory mismatch: extra={sorted(actual-expected)[:5]}, missing={sorted(expected-actual)[:5]}')
    return {'status': 'PASS', 'commit': commit, 'files': len(expected), 'snapshot': str(root)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('snapshot', type=Path); p.add_argument('repository', type=Path); p.add_argument('revision')
    args = p.parse_args()
    print(json.dumps(verify(args.snapshot, args.repository, args.revision)), flush=True)


if __name__ == '__main__':
    main()
