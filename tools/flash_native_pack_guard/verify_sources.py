"""Reject source drift before the isolated WORLD2 native-packing probe."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import subprocess

PROBE_SHA = '9168f3710768b012cbd794d501599f599b9e4581a6efd9adc084e13c9bf34361'
SCOPE_OBSERVER_SHA = '7d5f57cddf2cc2f60972bdfbf795dbc5a5275f20b58f8c3e7a12dc06ba13778f'
CONFIG_PATH = Path('/share-mixed/project/eai_pwm/models/Qwen3.8-Flash-Next--de4b8e4/config.json')
CONFIG_SHA = '889658f2508e8c61d409b02e70e0d78d8d4452ec65aaafbe129805d213d2e74b'
MCORE = Path('/tmp/qwen4-kickoff-megatron')
MCORE_REVISION = '5c5da125f91bad5503894347972bfd876f38e60d'
CRITICAL_FILES = {
    'megatron/core/distributed/finalize_model_grads.py': 'bed6e8bfde238af8fbd9056ac995dc5e82e27eeeb6848440e145b95b082a14b5',
    'megatron/bridge/models/qwen/qwen4_exp/modeling/qsa.py': 'b99ef4b07bc97232bbd4dd2cd5bcd99fb8b62c29f1227a3076f4f2c2ef406fab',
}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def regular_file(root, relative):
    rel = Path(relative)
    if rel.is_absolute() or '..' in rel.parts or not rel.parts:
        raise ValueError('unsafe source path')
    current = root
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError('source symlink is forbidden')
    if not current.is_file() or not current.resolve().is_relative_to(root):
        raise ValueError('source is not a regular file inside bundle')
    return current


def verify_bundle(root, expected):
    root = Path(root).resolve(strict=True)
    if re.fullmatch('[0-9a-f]{64}', expected or '') is None:
        raise ValueError('a pinned source manifest SHA256 is required')
    manifest = regular_file(root, 'source.sha256')
    if digest(manifest) != expected:
        raise ValueError('source manifest SHA mismatch')
    entries = {}
    for line in manifest.read_text().splitlines():
        wanted, sep, relative = line.partition('  ')
        if (not sep or re.fullmatch('[0-9a-f]{64}', wanted) is None
                or relative in entries or digest(regular_file(root, relative)) != wanted):
            raise ValueError('invalid or mismatching source entry')
        entries[relative] = wanted
    if entries.get('probe.py') != PROBE_SHA:
        raise ValueError('unexpected native packing probe')
    if entries.get('flash_rng_scope_observer.py') != SCOPE_OBSERVER_SHA:
        raise ValueError('unexpected RNG scope observer')
    # Refuse unmanifested sources everywhere, including top-level helpers.
    actual_src=set()
    for path in root.rglob('*'):
        if path.is_symlink():raise ValueError('snapshot symlink is forbidden')
        if path.is_file() and path.relative_to(root)!=Path('source.sha256'):
            actual_src.add(str(path.relative_to(root)))
    if actual_src != set(entries):raise ValueError('snapshot tree differs from source manifest')
    return {'manifest_sha256': expected, 'entries': len(entries), 'probe_sha256': PROBE_SHA}


def verify_runtime():
    if digest(CONFIG_PATH) != CONFIG_SHA:
        raise ValueError('model config SHA mismatch')
    def git(*args):
        return subprocess.run(['git', '-C', str(MCORE), *args], check=True, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15).stdout.strip()
    if git('rev-parse', 'HEAD') != MCORE_REVISION or git('status', '--porcelain=v1'):
        raise ValueError('Megatron checkout revision or cleanliness mismatch')
    for relative, wanted in CRITICAL_FILES.items():
        if digest(MCORE/relative) != wanted:
            raise ValueError('Megatron critical source mismatch')
    return {'model_config_sha256': CONFIG_SHA, 'megatron_revision': MCORE_REVISION,
            'critical_sources': CRITICAL_FILES}
