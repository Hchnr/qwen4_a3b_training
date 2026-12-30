"""Prepare a 2K GA4/QSA1 diagnostic from its exact measured model snapshot.

Copies the original source/config files byte-for-byte, applying the separately
tested 12-step profiler and guarded launcher only outside those model trees.
Creates no admission, token, GPU context or training process.
"""
import argparse
import hashlib
from pathlib import Path
import shutil


def digest(data):
    return hashlib.sha256(data).hexdigest()


def entries(root, expected):
    raw = (root / 'source.sha256').read_bytes()
    if digest(raw) != expected:
        raise ValueError('base source manifest digest changed')
    result = {}
    for line in raw.decode().splitlines():
        sha, sep, name = line.partition('  ')
        p = Path(name)
        if (not sep or len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha)
                or p.is_absolute() or '..' in p.parts or name in result):
            raise ValueError('unsafe or duplicate source manifest entry')
        result[name] = sha
    return result


def checked(root, name, expected):
    p = root / name
    if p.is_symlink() or not p.is_file():
        raise ValueError(f'missing or unsafe source: {name}')
    data = p.read_bytes()
    if digest(data) != expected:
        raise ValueError(f'source checksum changed: {name}')
    return data


def prepare(baseline, strict, target, tools, baseline_sha, strict_sha):
    baseline, strict, target, tools = map(Path, (baseline, strict, target, tools))
    if any(not p.is_absolute() for p in (baseline, strict, target, tools)):
        raise ValueError('all paths must be absolute')
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    base = entries(baseline, baseline_sha)
    safety = entries(strict, strict_sha)
    overlays = ('train_node.sh', 'monitor/node_monitor.py', 'monitor/gpu_observer.py',
                'monitor/local_supervisor.py', 'peer_watch.py', 'progress_watch.py')
    if any(k not in base or k not in safety for k in overlays):
        raise ValueError('expected launcher or observer missing')
    target.mkdir(parents=True, mode=0o700)
    result = {}
    for name, expected in base.items():
        data = checked(baseline, name, expected)
        if name in overlays:
            data = checked(strict, name, safety[name])
        if name == 'train_node.sh':
            text = data.decode()
            before = '--node "$node" --final-step "$diagnostic_steps" --teardown-grace-seconds 120'
            after = '--node "$node" --ga "$diagnostic_ga" --final-step "$diagnostic_steps" --teardown-grace-seconds 120'
            if text.count(before) != 1:
                raise ValueError('unexpected supervisor GA contract')
            data = text.replace(before, after, 1).encode()
        if name == 'proof-check.py':
            text = data.decode()
            if text.count('stop_after_step=60') != 1 or text.count('stop_iteration=60') != 1:
                raise ValueError('unexpected baseline proof contract')
            text = text.replace('stop_after_step=60', 'stop_after_step=12').replace('stop_iteration=60', 'stop_iteration=12')
            start = text.index('    window = window_from_environment(')
            end = text.index('    policy.validate_runtime(native, callbacks)', start)
            text = text[:start] + '    callbacks = [callback]\n' + text[end:]
            text = text.replace('GA4 BF16 PROOF, QSA MODE, NO-SAVE MFU WINDOW AND RECIPE PREFLIGHT PASS',
                                'GA4 BF16 PROOF, QSA MODE, 12-STEP NO-SAVE RECIPE PREFLIGHT PASS')
            data = text.encode()
        if name == 'local_preflight.py':
            text = data.decode()
            old = "'steps': 60, 'mfu_window': '10:59'"
            if text.count(old) != 1:
                raise ValueError('unexpected baseline preflight window contract')
            text = text.replace(old, "'steps': 12, 'mfu_window': None", 1)
            text = text.replace('GA4 BF16 PROOF, QSA MODE, NO-SAVE MFU WINDOW AND RECIPE PREFLIGHT PASS',
                                'GA4 BF16 PROOF, QSA MODE, 12-STEP NO-SAVE RECIPE PREFLIGHT PASS')
            data = text.encode()
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        shutil.copymode(baseline / name, dest)
        result[name] = digest(data)
    for name in ('flash_next_perf_probe.py', 'flash_next_teardown_guard.py',
                 'flash_next_teardown_supervisor.py', 'flash_next_terminal_evidence.py',
                 'flash_next_overlap_gpu_observer.py'):
        data = (tools / name).read_bytes()
        relative = f'tools/{name}'
        if relative in result:
            raise ValueError(f'unexpected existing instrumentation: {relative}')
        (target / relative).parent.mkdir(parents=True, exist_ok=True)
        (target / relative).write_bytes(data)
        result[relative] = digest(data)
    manifest = ''.join(f'{sha}  {name}\n' for name, sha in sorted(result.items())).encode()
    (target / 'source.sha256').write_bytes(manifest)
    (target / 'PROBE_PREPARED_ONLY').write_text(f'baseline_manifest_sha256={baseline_sha}\n'
                                                f'strict_manifest_sha256={strict_sha}\n'
                                                f'new_manifest_sha256={digest(manifest)}\n')
    return digest(manifest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline', 'strict', 'target', 'tools', 'baseline-sha', 'strict-sha'):
        p.add_argument('--' + name, required=True)
    a = p.parse_args()
    print('prepared_only manifest_sha256=' + prepare(a.baseline, a.strict, a.target, a.tools,
                                                       a.baseline_sha, a.strict_sha))


if __name__ == '__main__':
    main()
