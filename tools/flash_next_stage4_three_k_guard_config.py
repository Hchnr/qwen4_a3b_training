"""Build a guarded 3K single-arm rank command; this is not run admission.

The existing watchdog owns process supervision and cleanup.  This adapter
reuses its guard configuration builder, then substitutes the research rank
entry after checking the full Python snapshot and the single-arm contract.
Both nodes still need independent resource/proof admission and identity
agreement before the watchdog may be started.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from tools.experimental.diagnostic_supervision import make_guard_config as base

CONFIG = 'configs/run/flash_next_16gpu_3k_frozen_engram_bucketed_ga2_research.toml'
CONFIG_GA4 = 'configs/run/flash_next_16gpu_3k_frozen_engram_bucketed_ga4_research.toml'
MODULE = 'tools.flash_next_stage4_three_k_rank'


def _verify_snapshot(run, ga=2):
    manifest = run / 'source.sha256'
    entries = {}
    for line in manifest.read_text().splitlines():
        match = re.fullmatch(r'([0-9a-f]{64})  ([^\n]+)', line)
        if not match:
            raise ValueError('source manifest rejected')
        name = match.group(2)
        p = Path(name)
        if p.is_absolute() or '..' in p.parts or name in entries:
            raise ValueError('source manifest rejected')
        entries[name] = match.group(1)
    if ga not in (2,4):
        raise ValueError('3K accumulation rejected')
    paths = [CONFIG if ga == 2 else CONFIG_GA4]
    for prefix in ('src/qwen_sft', 'tools'):
        directory = run / prefix
        if not directory.is_dir() or directory.is_symlink():
            raise ValueError('source snapshot rejected')
        paths.extend(p.relative_to(run).as_posix() for p in directory.rglob('*.py'))
    if 'tools/flash_next_stage4_three_k_rank.py' not in paths:
        raise ValueError('research rank missing')
    for name in paths:
        path = run / name
        if (path.is_symlink() or not path.is_file() or not path.resolve(strict=True).is_relative_to(run)
                or entries.get(name) != hashlib.sha256(path.read_bytes()).hexdigest()):
            raise ValueError('source snapshot rejected')


def build(dest, node, master, port, run, config, out, steps, checkpoint, proof):
    run = Path(run)
    ga = os.environ.get('QWEN_THREE_K_GA', '2')
    if ga not in ('2','4'):
        raise ValueError('3K accumulation rejected')
    selected = CONFIG if ga == '2' else CONFIG_GA4
    if (not run.is_absolute() or run.resolve(strict=True) != run or not run.is_relative_to('/tmp')
            or Path(config) != run / selected):
        raise ValueError('3K snapshot/config rejected')
    if (os.environ.get('QWEN_THREE_K_VARIANT') != 'B'
            or os.environ.get('QWEN_THREE_K_COMPARISON') != 'single_arm'
            or os.environ.get('QWEN_THREE_K_STEPS') != str(steps)
            or not re.fullmatch(r'[0-9a-f]{64}', os.environ.get('QWEN_THREE_K_NONCE', ''))
            or os.environ.get('QWEN_THREE_K_OMP_THREADS') not in ('2', '8')
            or os.environ.get('OMP_NUM_THREADS') != os.environ.get('QWEN_THREE_K_OMP_THREADS')
            or os.environ.get('QWEN_FLASH_QSA_PRECAST_TEACHER') != '0'
            or any(k in os.environ for k in ('QWEN_FLASH_DIAGNOSTIC_OMP_THREADS', 'QWEN_THREE_K_RECEIPT_FD', 'QWEN_FLASH_MFU_WINDOW',
                                              'QWEN_FLASH_MFU_SESSION'))
            or not 1 <= int(steps) <= 60):
        raise ValueError('3K single-arm environment rejected')
    _verify_snapshot(run, int(ga))
    dest = Path(dest)
    if not dest.is_absolute() or not dest.is_relative_to('/tmp') or dest.exists():
        raise ValueError('new local guard config required')
    # The legacy builder provides all original command/path/QSA checks.  Its
    # intermediate output is private and never usable by the guard.
    with tempfile.TemporaryDirectory(prefix='.three-k-guard-', dir=dest.parent) as directory:
        intermediate = Path(directory) / 'legacy.json'
        payload = base.build(str(intermediate), str(node), str(master), str(port), str(run),
                             str(config), str(out), str(steps), str(checkpoint), str(proof))
    if (payload.get('module') != 'qwen_sft.train' or payload.get('local_world_size') != 8
            or payload.get('qsa_precast_mode') != '0'):
        raise ValueError('legacy guard contract rejected')
    payload['module'] = MODULE
    fd = os.open(dest, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(payload, stream, sort_keys=True)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    return payload


if __name__ == '__main__':
    import sys
    if len(sys.argv) != 11:
        raise SystemExit('expected destination node master port run config output steps checkpoint proof')
    build(*sys.argv[1:])
