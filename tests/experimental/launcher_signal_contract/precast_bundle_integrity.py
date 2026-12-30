"""Verify a caller-pinned node-local test bundle without following symlinks."""
import hashlib
from pathlib import Path
import re


def verify(bundle, expected_manifest_sha):
    bundle=Path(bundle)
    if not re.fullmatch(r'[0-9a-f]{64}', expected_manifest_sha):
        raise ValueError('invalid pinned bundle manifest SHA')
    if not bundle.is_absolute() or bundle.resolve(strict=True)!=bundle or not bundle.is_relative_to('/tmp'):
        raise ValueError('canonical node-local bundle required')
    manifest=bundle/'bundle.sha256'
    if manifest.is_symlink() or not manifest.is_file():raise ValueError('manifest missing')
    raw=manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected_manifest_sha:raise ValueError('bundle manifest changed')
    seen=set()
    for line in raw.decode('utf-8').splitlines():
        value,sep,name=line.partition('  ');rel=Path(name)
        if (not sep or not re.fullmatch(r'[0-9a-f]{64}',value) or not name
                or rel.is_absolute() or '..' in rel.parts or name in seen):
            raise ValueError('invalid bundle entry')
        path=bundle/rel
        if path.is_symlink() or path.resolve(strict=True)!=path or not path.is_file():
            raise ValueError('invalid bundle source: '+name)
        h=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
        if h.hexdigest()!=value:raise ValueError('bundle file changed: '+name)
        seen.add(name)
    if not seen:raise ValueError('empty bundle manifest')
