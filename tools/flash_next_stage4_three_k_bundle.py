"""Prepare an immutable, not-yet-admitted standalone 3K watchdog bundle.

Input revisions and the base manifest are explicit; no live process, shared
checkpoint, preflight evidence, credentials, admission markers or data are
created or modified. Run this separately on both nodes with identical inputs.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile

WATCHDOG_REV = '0ccdb116edee84d2ddc2c48e5a83798e194f4b5c'
WATCHDOG_FILES = {
    'exec_agent.py': 'exec_agent.py',
    'rank_gate.py': 'rank_gate.py',
    'runtime_guard.py': 'runtime_guard.py',
    'progress_watch.py': 'progress_watch.py',
    'rank_parent_death.py': 'rank_parent_death.py',
    'monitor/gpu_observer.py': 'gpu_observer.py',
    'monitor/local_supervisor.py': 'local_supervisor.py',
}
BASE_REQUIRED = {'admission.py', 'environment_identity.py', 'exec_shell.py', 'finish.py',
                 'outer_reaper.py', 'peer_watch.py', 'write_monitor_identity.py',
                 'monitor/node_monitor.py', 'monitor/preflight.py'}
OVERLAYS = {
    'launcher.py': 'tools/experimental/diagnostic_supervision/three_k_launcher.py',
    'three_k_preflight.py': 'tools/experimental/diagnostic_supervision/three_k_preflight.py',
    'three_k_gpu_locks.py': 'tools/experimental/diagnostic_supervision/three_k_gpu_locks.py',
    'train_node.sh': 'tools/flash_next_stage4_three_k_train_node.sh',
    'rank_start_barrier.py': 'tools/experimental/diagnostic_supervision/three_k_rank_barrier.py',
    'precast_mode.py': 'tools/experimental/diagnostic_supervision/precast_mode.py',
}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _revision(repo, value):
    if not re.fullmatch(r'[0-9a-f]{40}', value):
        raise ValueError('full revision required')
    actual = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', value + '^{commit}'], text=True).strip()
    if actual != value:
        raise ValueError('revision differs')


def _entries(root, expected):
    manifest = root / 'source.sha256'
    if _sha(manifest) != expected:
        raise ValueError('base manifest pin differs')
    entries = {}
    for line in manifest.read_text().splitlines():
        match = re.fullmatch(r'([0-9a-f]{64})  ([^\n]+)', line)
        if not match:
            raise ValueError('base manifest rejected')
        name = match.group(2)
        path = Path(name)
        item = root / path
        if (path.is_absolute() or '..' in path.parts or name in entries or item.is_symlink()
                or not item.is_file() or not item.resolve(strict=True).is_relative_to(root)
                or _sha(item) != match.group(1)):
            raise ValueError('base manifest rejected')
        entries[name] = match.group(1)
    if not BASE_REQUIRED <= entries.keys():
        raise ValueError('base watchdog is incomplete')
    return entries


def _archive(repo, revision, prefixes):
    blob = subprocess.check_output(['git', '-C', str(repo), 'archive', '--format=tar', revision, *prefixes])
    with tarfile.open(fileobj=io.BytesIO(blob), mode='r:') as archive:
        for member in archive:
            if member.isdir():
                continue
            p = Path(member.name)
            if (not member.isfile() or p.is_absolute() or '..' in p.parts or member.size > 16*1024*1024):
                raise ValueError('revision archive rejected')
            reader = archive.extractfile(member)
            if reader is None:
                raise ValueError('revision archive rejected')
            yield member.name, reader.read()


def _write(root, name, data):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def build(*, base, base_sha256, candidate, candidate_rev, watchdog, destination):
    base, candidate, watchdog, destination = map(Path, (base, candidate, watchdog, destination))
    for path in (base, candidate, watchdog):
        if not path.is_absolute() or path.resolve(strict=True) != path:
            raise ValueError('canonical input paths required')
    if (not re.fullmatch(r'[0-9a-f]{64}', base_sha256) or not destination.is_absolute()
            or not destination.is_relative_to('/tmp') or destination.exists()
            or destination.parent.resolve(strict=True) != destination.parent):
        raise ValueError('new canonical local destination required')
    _revision(candidate, candidate_rev)
    _revision(watchdog, WATCHDOG_REV)
    entries = _entries(base, base_sha256)
    # Read source only from immutable Git objects, never from a mutable worktree.
    candidate_files = dict(_archive(candidate, candidate_rev, ('src/qwen_sft', 'configs', 'tools')))
    wd_prefix = 'tools/experimental/diagnostic_supervision/'
    watchdog_files = dict(_archive(watchdog, WATCHDOG_REV,
                                  tuple(wd_prefix + x for x in WATCHDOG_FILES.values())))
    if any(source not in candidate_files for source in OVERLAYS.values()):
        raise ValueError('candidate overlay missing')
    if any(wd_prefix + source not in watchdog_files for source in WATCHDOG_FILES.values()):
        raise ValueError('watchdog overlay missing')
    destination.mkdir(mode=0o700)
    try:
        for name in entries:
            if not name.startswith(('src/', 'configs/', 'tools/')):
                out = destination / name
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(base / name, out)
        for name, data in candidate_files.items():
            _write(destination, name, data)
        for target, source in WATCHDOG_FILES.items():
            _write(destination, target, watchdog_files[wd_prefix + source])
        for target, source in OVERLAYS.items():
            _write(destination, target, candidate_files[source])
        files = sorted(p for p in destination.rglob('*') if p.is_file())
        text = ''.join(f'{_sha(p)}  {p.relative_to(destination).as_posix()}\n' for p in files)
        (destination / 'source.sha256').write_text(text)
        # The adapter demands that every Python file is bound by this manifest.
        report = {'status': 'PREPARED_ONLY', 'candidate_revision': candidate_rev,
                  'watchdog_revision': WATCHDOG_REV, 'base_manifest_sha256': base_sha256,
                  'source_manifest_sha256': _sha(destination / 'source.sha256'),
                  'training_authorization': False, 'credentials_created': False}
        fd = os.open(destination / 'bundle-prepared.json', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'w') as stream:
            json.dump(report, stream, sort_keys=True); stream.write('\n')
        return report
    except BaseException:
        shutil.rmtree(destination)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('base', 'base-sha256', 'candidate', 'candidate-rev', 'watchdog', 'destination'):
        parser.add_argument('--' + option, required=True)
    args = parser.parse_args()
    print(json.dumps(build(base=args.base, base_sha256=args.base_sha256, candidate=args.candidate,
                           candidate_rev=args.candidate_rev, watchdog=args.watchdog,
                           destination=args.destination), sort_keys=True))
