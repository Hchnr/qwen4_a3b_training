"""Create private historical aggregate geometry certificate under /tmp only."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import time


def _write(root, name, value):
    directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        info = os.fstat(directory)
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
            raise ValueError('invalid private directory')
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                     0o600, dir_fd=directory)
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, sort_keys=True, separators=(',', ':'), allow_nan=False)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    finally:
        os.close(directory)


def _run(root):
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != '' or not root.is_absolute() or root.parent != Path('/tmp')
            or root.is_symlink() or root.stat().st_uid != os.geteuid() or stat.S_IMODE(root.stat().st_mode) != 0o700):
        raise ValueError('invalid private CPU-only output')
    raw = sys.stdin.buffer.read(4096)
    if not raw.startswith(b'FGP1'):
        raise ValueError('invalid input')
    cursor, geometry = 4, []
    for _ in range(32):
        if cursor >= len(raw): raise ValueError('missing source pack')
        count = raw[cursor]; cursor += 1
        if not 1 <= count <= 72 or cursor + 4 * count > len(raw): raise ValueError('invalid source pack')
        total = 0
        for _ in range(count):
            length, vision = struct.unpack_from('!HH', raw, cursor); cursor += 4
            if not 0 < length <= 2048 or not 0 <= vision <= min(length, 730): raise ValueError('invalid geometry')
            geometry.append((length, vision)); total += length
        if total > 2048: raise ValueError('source pack over budget')
    if cursor != len(raw) or len(geometry) != 63 or len(set(geometry)) != 23:
        raise ValueError('historical inventory mismatch')
    counts = Counter(geometry)
    types = tuple((length, vision, count) for (length, vision), count in sorted(counts.items()))
    from tools.flash_next_stage4_lp_bound import _patterns, _verify_exact
    patterns = _patterns(types, deadline=time.monotonic() + 20, max_patterns=63000)
    worker = Path(__file__).with_name('flash_next_stage4_lp_highs_worker.py').resolve(strict=True)
    payload = struct.pack('!4sIdI', b'FLP1', len(types), 20.0, 63000)
    payload += b''.join(struct.pack('!HHH', *row) for row in types)
    env = os.environ.copy(); env.update({'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
    proc = subprocess.Popen([sys.executable, '-I', '-B', str(worker)], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env)
    try:
        out, _ = proc.communicate(payload, timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill(); proc.communicate(timeout=5)
        raise ValueError('solver wall timeout') from None
    if proc.returncode != 0 or len(out) != 9 + len(types)*8 or out[:1] != b'O':
        raise ValueError('no certified LP vector')
    scale = struct.unpack_from('!Q', out, 1)[0]
    weights = [struct.unpack_from('!Q', out, 9 + 8*i)[0] for i in range(len(types))]
    bound = _verify_exact(types, patterns, weights, scale)
    if bound.status != 'PROVEN_GT_24': raise ValueError('bound insufficient')
    certificate = {'schema':'redacted-lp-bound-v1','scope':'historical redacted geometry only',
        'matches_current_capture':False,'types':[list(row) for row in types], 'scale':scale,
        'weights':weights,'numerator':bound.numerator}
    _write(root, 'certificate.json', certificate)
    _write(root, 'patterns.json', [list(pattern) for pattern in patterns])
    return {'status':'PASS','occurrences':63,'geometry_types':23,'patterns':len(patterns),
            'bound_numerator':bound.numerator,'bound_denominator':scale,'matches_current_capture':'NOT_VERIFIED'}


def main():
    try:
        result = _run(Path(sys.argv[1]))
    except BaseException:
        result = {'status':'INCOMPLETE','code':'certificate_creation_rejected','matches_current_capture':'NOT_VERIFIED'}
    print(json.dumps(result,sort_keys=True),flush=True)
    return 0 if result['status']=='PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
