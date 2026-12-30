"""Bounded, CPU-only supervisor for the fixed-sample Stage4 data audit."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import threading
import time


REPO = Path(__file__).resolve().parents[1]
PYTHON = '/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python'
FRAMEWORK = Path('/tmp/qwen4-kickoff-megatron/megatron')
AUDIT_TOOLS = ('flash_next_stage4_real_data_audit.py', 'flash_next_stage4_private_plan.py',
               'flash_next_stage4_private_replay.py', 'flash_next_omp8_sanitize_evidence.py')


def tree_digest(root):
    digest = hashlib.sha256()
    files = sorted([*root.glob('src/qwen_sft/**/*.py'), *root.glob('configs/**/*.toml'),
                    *(root / 'tools' / name for name in AUDIT_TOOLS)])
    if not files:
        raise RuntimeError('empty source snapshot')
    for path in files:
        if path.is_symlink() or not path.is_file():
            raise RuntimeError('invalid source snapshot entry')
        digest.update(path.relative_to(root).as_posix().encode() + b'\0')
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def resource_sample():
    root = Path('/sys/fs/cgroup')
    current = int((root / 'memory.current').read_text())
    limit = int((root / 'memory.max').read_text())
    full = next(line for line in (root / 'memory.pressure').read_text().splitlines()
                if line.startswith('full '))
    avg10 = float(next(field.split('=', 1)[1] for field in full.split() if field.startswith('avg10=')))
    return {'monotonic_ns': time.monotonic_ns(), 'current_bytes': current,
            'limit_bytes': limit, 'full_avg10': avg10}


def framework_digest():
    digest = hashlib.sha256()
    files = sorted(FRAMEWORK.rglob('*.py'))
    if not files or not (FRAMEWORK / 'bridge/models/qwen/qwen3/modeling/rope.py').is_file():
        raise RuntimeError('missing pinned Megatron framework')
    for path in files:
        if path.is_symlink():
            raise RuntimeError('symlinked framework source')
        digest.update(path.relative_to(FRAMEWORK).as_posix().encode() + b'\0')
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, required=True)
    parser.add_argument('--timeout', type=int, default=1200)
    args = parser.parse_args()
    if not args.outdir.is_absolute() or args.outdir.parent != Path('/tmp') or not 60 <= args.timeout <= 3600:
        raise ValueError('expected a new immediate /tmp directory and bounded timeout')
    initial = resource_sample()
    if initial['limit_bytes'] - initial['current_bytes'] < 192 << 30 or initial['full_avg10'] > 1:
        raise RuntimeError('resource admission failed')
    args.outdir.mkdir(mode=0o700, exist_ok=False)
    out = args.outdir
    snapshot = out / 'snapshot'
    (snapshot / 'src').mkdir(parents=True)
    (snapshot / 'tools').mkdir()
    hf_home = out / 'hf_home'; hf_home.mkdir(mode=0o700)
    tmp = out / 'tmp'; tmp.mkdir(mode=0o700)
    before = tree_digest(REPO)
    framework_before = framework_digest()
    if framework_before != '46a58eec3c0237f674ba4813036832409c0390eb9253657692a886f04bab36fb':
        raise RuntimeError('pinned Megatron source does not match archived source')
    shutil.copytree(REPO / 'src/qwen_sft', snapshot / 'src/qwen_sft',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copytree(REPO / 'configs', snapshot / 'configs')
    for name in AUDIT_TOOLS:
        shutil.copy2(REPO / 'tools' / name, snapshot / 'tools' / name)
    if tree_digest(REPO) != before or tree_digest(snapshot) != before:
        raise RuntimeError('source changed during snapshot')
    spec = importlib.util.spec_from_file_location('flash_stage4_subreaper',
                                                  REPO / 'tools/flash_next_diagnostic_subreaper.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(('RANK', 'WORLD', 'LOCAL', 'MASTER', 'GROUP', 'ROLE',
                                  'TORCHELASTIC_', 'QWEN_FLASH_', 'FLASH_'))}
    env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false',
               PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               HF_HOME=str(hf_home), TMPDIR=str(tmp),
               PYTHONPATH=str(snapshot / 'src') + ':' + str(FRAMEWORK.parent))
    runs = REPO / 'outputs/flash-next.bbCEKuZ4/runs'
    command = [PYTHON, str(snapshot / 'tools/flash_next_stage4_real_data_audit.py'),
               '--config', str(snapshot / 'configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_ga4_diagnostic.toml'),
               '--trace-root', str(runs / 'flash-next-180b-local-nosave-60.5eotsg54/independent-collection'),
               '--redacted-archive', str(runs / 'omp8-60step-redacted-20261230.96829a268fc3.tar.gz'),
               '--archive-sha256', '96829a268fc3bb91c565f38c54724b7afdb520ab2d9acc4560f7b89a30c81b4f']
    stop = threading.Event(); faults = []; samples = []; progress = []
    def observe():
        last = 0
        try:
            while not stop.is_set():
                sample = resource_sample(); samples.append(sample)
                if (sample['limit_bytes'] - sample['current_bytes'] < 192 << 30
                        or sample['current_bytes'] - initial['current_bytes'] > 48 << 30
                        or sample['full_avg10'] > 1):
                    faults.append('resource_guard'); os.kill(os.getpid(), signal.SIGTERM); return
                log = out / 'runner.log'
                if log.exists():
                    for line in log.read_text(errors='replace').splitlines():
                        try: row = json.loads(line)
                        except (ValueError, TypeError): continue
                        step = row.get('completed_step') if isinstance(row, dict) else None
                        if type(step) is int and last < step <= 15:
                            progress.append(step); last = step
                            print(json.dumps({'completed_step': step}), flush=True)
                stop.wait(5)
        except Exception:
            faults.append('monitor_failure'); os.kill(os.getpid(), signal.SIGTERM)
    thread = threading.Thread(target=observe, daemon=True)
    thread.start()
    try:
        code, cleanup = module._run_subreaped(command, env, out / 'runner.log', args.timeout)
    finally:
        stop.set(); thread.join(timeout=10)
    result = None
    for line in (out / 'runner.log').read_text(errors='replace').splitlines():
        try: row = json.loads(line)
        except (ValueError, TypeError): continue
        if isinstance(row, dict) and row.get('status') in ('PASS', 'INCOMPLETE'):
            result = row
    expected = {'node_updates': 12, 'source_occurrences': 660, 'source_packs': 384,
                'A_prime_packs': 384, 'B_packs': 288, 'C_packs': 192, 'D_packs': 96}
    valid = (code == 0 and not faults and not thread.is_alive() and cleanup['tree_empty_echild']
             and result is not None and result.get('status') == 'PASS' and result.get('counts') == expected
             and result.get('mrope_checked') is True and result.get('training_authorized') is False
             and tree_digest(snapshot) == before and tree_digest(REPO) == before
             and framework_digest() == framework_before)
    report = {'status': 'PASS' if valid else 'INCOMPLETE', 'child_exit_code': code,
              'cleanup': cleanup, 'monitor_faults': faults, 'progress_steps': progress,
              'source_sha256': before, 'framework_sha256': framework_before, 'result': result,
              'resource_samples': len(samples),
              'max_current_bytes': max((s['current_bytes'] for s in samples), default=None),
              'min_headroom_bytes': min((s['limit_bytes'] - s['current_bytes'] for s in samples), default=None),
              'max_full_avg10': max((s['full_avg10'] for s in samples), default=None),
              'scope': 'CPU simulated DP16; no model, optimizer, actual collective, checkpoint, or MFU'}
    (out / 'supervisor.json').write_text(json.dumps(report, sort_keys=True, indent=2) + '\n')
    print(json.dumps(report, sort_keys=True), flush=True)
    return 0 if valid else 1


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({'status': 'INCOMPLETE', 'error_type': type(exc).__name__}), flush=True)
        raise SystemExit(1) from None
