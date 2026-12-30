"""Check all eight GPUs while owning outer locks, then exec c90104 supervisor."""
import os
import hashlib
from pathlib import Path
import re
import subprocess
import socket
import sys
from precast_bundle_integrity import verify as verify_bundle
from world16_extra_locks import verify as verify_locks


def launcher_rendezvous_port(attempt):
    """Read the exact data port in the integrity-pinned shell entrypoint."""
    manifest = (attempt / 'outer-files.sha256').read_text()
    entries = re.findall(r'^([0-9a-f]{64})  start-node\.sh$', manifest, re.MULTILINE)
    if len(entries) != 1:
        raise ValueError('missing or ambiguous launcher digest')
    path = attempt / 'start-node.sh'
    if path.is_symlink() or not path.is_file():
        raise ValueError('invalid launcher file')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != entries[0]:
        raise ValueError('launcher digest differs')
    pattern = r'^exec bash "\$run/train_node\.sh" "\$run" "\$node" diagnostic ([0-9]+) '
    ports = re.findall(pattern, raw.decode('utf-8'), re.MULTILINE)
    if len(ports) != 1:
        raise ValueError('missing or ambiguous launcher data port')
    port = int(ports[0])
    if not 1024 <= port <= 65530:
        raise ValueError('launcher port range invalid')
    return port


def main():
    if len(sys.argv) != 6: raise ValueError('expected bundle, digest, attempt, node and outer output')
    bundle, digest, attempt, node, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4], Path(sys.argv[5])
    if attempt != Path('/tmp/flash-ga4-omp16-c90104') or node not in ('0', '1'):
        raise ValueError('unexpected production attempt or node')
    verify_bundle(bundle, digest)
    raw = os.environ.get('QWEN_FLASH_SUPERVISOR_LOCK_FDS', '')
    verify_locks(Path('/tmp'), range(8), [int(x) for x in raw.split(',') if x])
    def query(field):
        return subprocess.check_output(['nvidia-smi', field, '--format=csv,noheader,nounits'],
                                       text=True, timeout=10).strip().splitlines()
    rows = [[int(x.strip()) for x in line.split(',')]
            for line in query('--query-gpu=index,memory.used,utilization.gpu')]
    if len(rows) != 8 or {x[0] for x in rows} != set(range(8)) or any(mem > 3 or util for _, mem, util in rows):
        raise RuntimeError('GPU resources busy while outer locks held')
    if query('--query-compute-apps=pid'): raise RuntimeError('GPU compute processes present')
    # Data rendezvous, peer, admission, finish, readiness and rank barrier.
    data_port = launcher_rendezvous_port(attempt)
    for port in range(data_port, data_port + 6):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(('0.0.0.0', port))
    if out != Path(f'/tmp/flash-ga4-omp16-c90104-extra-node{node}'):
        raise ValueError('unexpected outer output')
    marker = out / 'inner-intent.json'
    import json
    fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as stream:
        json.dump({'pid': os.getpid(), 'node': int(node)}, stream); stream.flush(); os.fsync(stream.fileno())
    os.execv('/bin/bash', ['/bin/bash', str(attempt/'launch-supervisor-node.sh'), node])


if __name__ == '__main__': main()
