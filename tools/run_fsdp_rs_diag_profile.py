#!/usr/bin/env python3
"""Strict preflight for the d16014b two-rank FSDP diagnostic profile.

Run on the selected GPU node, only after coordinating its node-wide lock. The
wrapped driver checks the lock, existing processes and the unique output path.
--verify-only performs no GPU work. This profile is not an MFU benchmark.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

BASE = Path('/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe')
SNAPSHOT = BASE / 'snapshot-fsdp-rs-diag-d16014b'
DRIVER = BASE / 'recovered-run_profile_flashqla_rank06.sh'
ENTRY = BASE / 'profile_entry_rank06_after_warmup.py'
DRIVER_HASH = '6d42f5a3b56ec45995374ae8745494e9af67231d958d6b5874da039919940bb6'
ENTRY_HASH = 'ba0e36f80aee248d83dc768b88340f95d091c35031f798066dab4fb355888452'
CONFIG = 'qwen35_bf16_16128_g32_flashqla_core24_lrope_visionstack_headag_attn8_profile8'
PYTHON = BASE / 'runtime-recovery-1741/venv/bin/python'
MEGATRON = Path('/tmp/qwen4-kickoff-megatron')
CAUSAL = BASE / 'causalconv-v170-torch212-sm90/site'
FLASHQLA = BASE / 'flashqla-source'
MANIFEST = Path(__file__).with_name('fsdp_rs_diag_d16014b_manifest.json')
EXTRA_FILES = {'SOURCE_COMMIT', 'DIAG_CHECKSUMS'}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify_snapshot(snapshot, manifest):
    doc = json.loads(manifest.read_text())
    if doc.get('source_commit') != 'd16014b' or not doc.get('files'):
        raise ValueError('invalid source manifest')
    if (snapshot / 'SOURCE_COMMIT').read_text().strip() != doc['source_commit']:
        raise ValueError('snapshot source commit mismatch')
    expected = doc['files']
    found = set()
    for path in snapshot.rglob('*'):
        rel = path.relative_to(snapshot).as_posix()
        if path.is_symlink():
            raise ValueError(f'snapshot symlink forbidden: {rel}')
        if path.is_file():
            if rel in EXTRA_FILES:
                continue
            found.add(rel)
            if rel not in expected or digest(path) != expected[rel]:
                raise ValueError(f'snapshot unexpected or changed file: {rel}')
    if found != expected.keys():
        raise ValueError(f'snapshot missing files: {sorted(expected.keys() - found)}')


def verify_driver(driver, entry):
    if digest(driver) != DRIVER_HASH or digest(entry) != ENTRY_HASH:
        raise ValueError('pinned FlashQLA driver or profile entry changed')


def verify_paths(python, megatron, causal, flashqla):
    required = [python, megatron / 'megatron', causal / 'causal_conv1d/__init__.py',
                causal / 'causal_conv1d_cuda.cpython-312-x86_64-linux-gnu.so',
                flashqla / 'flash_qla/__init__.py']
    missing = [str(p) for p in required if not p.exists()]
    if missing or not os.access(python, os.X_OK):
        raise ValueError(f'pinned runtime path missing or python not executable: {missing}')


def verify_python(python, snapshot, megatron, causal, flashqla):
    paths = [causal, flashqla, megatron, snapshot / 'src']
    env = os.environ.copy()
    env['PYTHONPATH'] = ':'.join(map(str, paths))
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['CUDA_VISIBLE_DEVICES'] = ''  # Import checks only, never touch a GPU.
    check = '''
import importlib.util, pathlib, sys
from qwen_sft.config import load_run_settings
expected = [pathlib.Path(p).resolve() for p in sys.argv[2:]]
for name, root in zip(('causal_conv1d', 'flash_qla', 'megatron', 'qwen_sft', 'causal_conv1d_cuda'), expected + [expected[0]]):
    spec = importlib.util.find_spec(name)
    if spec is None:
        raise RuntimeError(f'{name} is missing')
    origins = ([pathlib.Path(spec.origin).resolve()] if spec.origin is not None else
               [pathlib.Path(p).resolve() for p in (spec.submodule_search_locations or [])])
    if not origins or any(not p.is_relative_to(root) for p in origins):
        raise RuntimeError(f'{name} resolves outside pinned path: {origins}')
import transformer_engine.pytorch as te
assert hasattr(te, 'DType') and hasattr(te.DType, 'kFloat8E4M3')
assert callable(getattr(te, 'GatedDeltaNetAttention', None))
import megatron.bridge
from megatron.core.extensions.transformer_engine import TEGatedDeltaNetAttention
assert callable(TEGatedDeltaNetAttention)
s = load_run_settings(sys.argv[1])
assert s.train.fp8 is None and s.train.precision == 'bf16' and not s.train.optimizer_cpu_offload
assert s.parallel.torch_fsdp2 and s.model.is_qwen35 and s.parallel.pp == 1
assert s.train.gdn_flashqla and s.train.train_iters == 8
print('actual TE DType/GDN and Megatron Bridge imports; pinned FlashQLA location and BF16 PP1 settings: PASS', flush=True)
'''
    subprocess.run([str(python), '-c', check, str(snapshot / 'configs/run' / (CONFIG + '.toml')),
                    *map(str, paths)], env=env, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('label', help='new unique output label')
    ap.add_argument('--verify-only', action='store_true')
    args = ap.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', args.label):
        raise ValueError('invalid label')
    if 'BF16_PY' in os.environ and os.environ['BF16_PY'] != str(PYTHON):
        raise ValueError('BF16_PY must use the pinned interpreter')
    verify_snapshot(SNAPSHOT, MANIFEST)
    verify_driver(DRIVER, ENTRY)
    verify_paths(PYTHON, MEGATRON, CAUSAL, FLASHQLA)
    verify_python(PYTHON, SNAPSHOT, MEGATRON, CAUSAL, FLASHQLA)
    print('full source snapshot and pinned FlashQLA driver: PASS', flush=True)
    if args.verify_only:
        return
    env = os.environ.copy()
    env.update(BF16_PY=str(PYTHON), QWEN_FSDP_RS_DIAG='1', QWEN_FSDP_RS_DIAG_RANKS='0,6',
               PYTHONDONTWRITEBYTECODE='1')
    os.execve('/bin/bash', ['/bin/bash', str(DRIVER), args.label, str(SNAPSHOT), CONFIG], env)


if __name__ == '__main__':
    main()
