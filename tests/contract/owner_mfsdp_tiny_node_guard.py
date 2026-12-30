"""Two-node, no-save synthetic WORLD4 tiny guard. Never a performance runner.

Must be launched separately on two nodes with the same private, one-time
session identity and secret; each owns only two local GPUs and its descendants.
Source/config/runtime hashes and all resource checks are performed on each
node. This is a diagnostic guard, not a GPU reservation against nonparticipants.
"""
import argparse
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import secrets
import select
import shlex
import signal
import shutil
import socket
import stat
import subprocess
import sys
import time

from owner_placement_nccl_runner import lock_devices, ensure_gpu_idle
from owner_subreaper_guard import _children, _run_subreaped, _signal_adopted
from owner_mfsdp_tiny_runtime import build_runtime_manifest, validate_runtime_manifest, validate_runtime_origins

HEX = re.compile(r'^[0-9a-f]{64}$')
MAX_FRAME = 65536
SOURCE_FILES = ('tests/contract/owner_mfsdp_tiny_worker.py',
                'tests/contract/owner_mfsdp_tiny_optimizer.py',
                'tests/contract/owner_mfsdp_tiny_ptxas_op.py',
                'tests/contract/owner_mfsdp_tiny_ptxas_op_runner.py',
                'tests/contract/owner_tiny_tensor_archive.py',
                'tests/contract/owner_mfsdp_tiny_node_guard.py',
                'tests/contract/owner_mfsdp_tiny_runtime.py',
                'tests/contract/owner_subreaper_guard.py',
                'tests/contract/owner_placement_nccl_runner.py')
SOURCE_TREES = ('src/qwen_sft', 'tools/experimental')
IDENTITY_KEYS = {'version', 'session', 'arm', 'source_sha256', 'config_sha256',
                 'python_sha256', 'megatron_sha256', 'runtime_sha256', 'mapping_sha256',
                 'ptxas_path', 'ptxas_sha256', 'ptxas_version',
                 'cuda_include_path', 'cuda_headers_sha256', 'cc_path', 'cc_sha256',
                 'master_addr', 'master_port', 'control_port', 'world_size',
                 'local_world_size', 'no_checkpoint', 'synthetic_only', 'timeout_seconds'}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def tree_hash(root, relative_files=(), relative_trees=(), *, all_files=False):
    root = Path(root).resolve(strict=True)
    files = {root / name for name in relative_files}
    for relative in relative_trees:
        folder = root / relative
        if not folder.is_dir():
            raise ValueError(f'missing required source tree {relative}')
        for path in folder.rglob('*'):
            if path.is_symlink():
                raise ValueError('source tree contains symlink')
            if path.is_file() and (all_files or path.suffix in ('.py', '.so') or '.so.' in path.name):
                files.add(path)
    if not files:
        raise ValueError('empty source tree')
    output = hashlib.sha256()
    for path in sorted(files):
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
            raise ValueError('source symlink or missing source file')
        name = str(path.relative_to(root)).encode()
        output.update(len(name).to_bytes(4, 'big')); output.update(name)
        output.update(bytes.fromhex(file_hash(path)))
    return output.hexdigest()


def private_file(path):
    path = Path(path)
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_mode & 0o077:
        raise ValueError('file must be regular and private')
    return path


def read_secret(path):
    value = private_file(path).read_text(encoding='ascii').strip()
    if not HEX.fullmatch(value):
        raise ValueError('secret must be 32 random bytes encoded as hex')
    return bytes.fromhex(value)


def check_identity(identity):
    if not isinstance(identity, dict) or set(identity) != IDENTITY_KEYS:
        raise ValueError('identity fields differ from prescribed contract')
    for key in ('session', 'source_sha256', 'config_sha256', 'python_sha256',
                'megatron_sha256', 'runtime_sha256', 'mapping_sha256', 'ptxas_sha256',
                'cuda_headers_sha256', 'cc_sha256'):
        if not isinstance(identity[key], str) or not HEX.fullmatch(identity[key]):
            raise ValueError(f'invalid identity {key}')
    if (identity['version'] != 'owner-mfsdp-tiny-v1' or identity['arm'] not in ('A1', 'A2', 'B')
            or type(identity['world_size']) is not int or identity['world_size'] != 4
            or type(identity['local_world_size']) is not int or identity['local_world_size'] != 2
            or identity['no_checkpoint'] is not True or identity['synthetic_only'] is not True
            or any(not isinstance(identity[key], str) or not Path(identity[key]).is_absolute()
                   for key in ('ptxas_path', 'cuda_include_path', 'cc_path'))
            or not isinstance(identity['ptxas_version'], str) or not re.fullmatch(r'V[0-9]+\.[0-9]+\.[0-9]+', identity['ptxas_version'])
            or not isinstance(identity['master_addr'], str) or not identity['master_addr']
            or type(identity['master_port']) is not int or not 1024 <= identity['master_port'] <= 65535
            or type(identity['control_port']) is not int or not 1024 <= identity['control_port'] <= 65535
            or identity['master_port'] == identity['control_port']
            or type(identity['timeout_seconds']) is not int or not 30 <= identity['timeout_seconds'] <= 1800):
        raise ValueError('invalid synthetic no-save WORLD4 identity')
    return identity


def send_frame(sock, token, payload):
    frame = {'payload': payload, 'mac': hmac.new(token, canonical(payload), hashlib.sha256).hexdigest()}
    data = canonical(frame) + b'\n'
    if len(data) > MAX_FRAME:
        raise ValueError('oversized frame')
    sock.sendall(data)


def decode_frame(line, token):
    if len(line) > MAX_FRAME:
        raise ValueError('oversized frame')
    envelope = json.loads(line)
    if not isinstance(envelope, dict) or set(envelope) != {'payload', 'mac'}:
        raise ValueError('invalid authenticated envelope')
    actual = hmac.new(token, canonical(envelope['payload']), hashlib.sha256).hexdigest()
    if not isinstance(envelope['mac'], str) or not hmac.compare_digest(actual, envelope['mac']):
        raise ValueError('peer authentication failed')
    return envelope['payload']


def receive_one(sock, token):
    # Read one byte at a time during admission so no following message is lost.
    frame = bytearray()
    while True:
        value = sock.recv(1)
        if not value:
            raise ConnectionError('peer closed during admission')
        if value == b'\n':
            return decode_frame(frame, token)
        frame.extend(value)
        if len(frame) > MAX_FRAME:
            raise ValueError('oversized frame')


def authenticated_exchange(sock, token, node, identity, preflight):
    check_identity(identity)
    hash_keys = ('source_sha256', 'config_sha256', 'python_sha256', 'megatron_sha256',
                 'runtime_sha256', 'mapping_sha256', 'ptxas_sha256', 'cuda_headers_sha256', 'cc_sha256')
    if (node not in (0, 1) or not isinstance(preflight, dict) or preflight.get('status') != 'PASS'
            or preflight.get('node') != node or preflight.get('no_checkpoint') is not True
            or preflight.get('synthetic_only') is not True or not isinstance(preflight.get('final_host'), dict)
            or not isinstance(preflight.get('hashes'), dict)
            or any(preflight['hashes'].get(key) != identity[key] for key in hash_keys)):
        raise ValueError('local preflight not passed or identity mismatch')
    my_nonce = secrets.token_hex(32)
    ready = {'kind': 'ready', 'node': node, 'identity': identity,
             'preflight_sha256': hashlib.sha256(canonical(preflight)).hexdigest(), 'nonce': my_nonce}
    def validate_peer(value):
        if (not isinstance(value, dict) or set(value) != set(ready) or value['kind'] != 'ready'
                or value['node'] != 1-node or value['identity'] != identity
                or not isinstance(value['nonce'], str) or not HEX.fullmatch(value['nonce'])
                or not isinstance(value['preflight_sha256'], str) or not HEX.fullmatch(value['preflight_sha256'])):
            raise ValueError('peer identity or preflight mismatch')
    if node == 0:
        peer = receive_one(sock, token); validate_peer(peer)
        send_frame(sock, token, {'kind': 'challenge', 'ready': ready, 'peer_nonce': peer['nonce']})
        ack = receive_one(sock, token)
        if ack != {'kind': 'ack', 'node': 1, 'peer_nonce': my_nonce}:
            raise ValueError('invalid peer acknowledgement')
        send_frame(sock, token, {'kind': 'go', 'node': 0, 'peer_nonce': peer['nonce']})
    else:
        send_frame(sock, token, ready)
        response = receive_one(sock, token)
        if (not isinstance(response, dict) or set(response) != {'kind', 'ready', 'peer_nonce'}
                or response['kind'] != 'challenge' or response['peer_nonce'] != my_nonce):
            raise ValueError('invalid peer challenge')
        peer = response['ready']; validate_peer(peer)
        send_frame(sock, token, {'kind': 'ack', 'node': 1, 'peer_nonce': peer['nonce']})
        if receive_one(sock, token) != {'kind': 'go', 'node': 0, 'peer_nonce': my_nonce}:
            raise ValueError('invalid peer go')
    return {'local_preflight_sha256': ready['preflight_sha256'],
            'peer_preflight_sha256': peer['preflight_sha256']}


class PeerMonitor:
    def __init__(self, sock, token, node, identity):
        self.sock, self.token, self.node = sock, token, node
        self.run = hashlib.sha256(canonical(identity)).hexdigest()
        self.buffer = bytearray(); self.last_send = 0.0; self.last_recv = time.monotonic()
        self.local_done = False; self.peer_done = False; self.peer_ack = False
        self.seq = 0; self.peer_seq = 0
        self.sock.setblocking(False)

    def send(self, kind, **extra):
        self.seq += 1
        payload = {'kind': kind, 'node': self.node, 'run': self.run, 'seq': self.seq, **extra}
        # Small frames only; timeout bounds a stalled peer even on send.
        self.sock.settimeout(2)
        try:
            send_frame(self.sock, self.token, payload)
        finally:
            self.sock.setblocking(False)
        self.last_send = time.monotonic()

    def poll(self):
        readable, _, _ = select.select([self.sock], [], [], 0)
        if readable:
            chunk = self.sock.recv(MAX_FRAME)
            if not chunk:
                raise ConnectionError('peer control connection closed')
            self.buffer.extend(chunk)
            if len(self.buffer) > MAX_FRAME:
                raise ValueError('oversized peer buffer')
            while b'\n' in self.buffer:
                line, _, rest = self.buffer.partition(b'\n'); self.buffer = bytearray(rest)
                row = decode_frame(line, self.token)
                if (not isinstance(row, dict) or row.get('node') != 1-self.node or row.get('run') != self.run
                        or type(row.get('seq')) is not int or row['seq'] != self.peer_seq+1):
                    raise ValueError('peer message identity or sequence mismatch')
                self.peer_seq = row['seq']; self.last_recv = time.monotonic()
                kind = row.get('kind')
                if kind == 'heartbeat' and set(row) == {'kind', 'node', 'run', 'seq'}:
                    pass
                elif kind == 'done' and set(row) == {'kind', 'node', 'run', 'seq', 'ok'} and row['ok'] is True and not self.peer_done:
                    self.peer_done = True
                elif kind == 'ack' and set(row) == {'kind', 'node', 'run', 'seq'} and self.local_done and self.peer_done and not self.peer_ack:
                    self.peer_ack = True
                else:
                    raise RuntimeError('peer failure or invalid control message')
        if time.monotonic() - self.last_recv > 15:
            raise TimeoutError('peer heartbeat expired')
        if time.monotonic() - self.last_send > 2:
            self.send('heartbeat')

    def finish(self, ok):
        self.local_done = True
        self.send('done', ok=bool(ok))
        if not ok:
            return False
        deadline = time.monotonic() + 30
        while not self.peer_done:
            self.poll()
            if time.monotonic() >= deadline:
                raise TimeoutError('peer did not complete')
            time.sleep(.05)
        self.send('ack')
        while not self.peer_ack:
            self.poll()
            if time.monotonic() >= deadline:
                raise TimeoutError('peer did not acknowledge completion')
            time.sleep(.05)
        return True


def acquire_locks(devices, lock_root=Path('/tmp')):
    if (len(devices) != 2 or len(set(devices)) != 2
            or any(type(device) is not int or not 0 <= device <= 7 for device in devices)):
        raise ValueError('exactly two distinct physical GPUs required')
    return lock_devices(devices, lock_root)


def ensure_running_gpu_exclusive(devices):
    def query(fields):
        return subprocess.check_output(['nvidia-smi', fields, '--format=csv,noheader,nounits'],
                                       text=True, timeout=8)
    inventory = {}
    for line in query('--query-gpu=index,uuid').splitlines():
        parts = [part.strip() for part in line.split(',')]
        if len(parts) != 2:
            raise ValueError('invalid GPU inventory')
        inventory[int(parts[0])] = parts[1]
    if any(device not in inventory for device in devices):
        raise RuntimeError('target GPU disappeared')
    counts = {inventory[device]: 0 for device in devices}
    for line in query('--query-compute-apps=gpu_uuid,pid').splitlines():
        parts = [part.strip() for part in line.split(',')]
        if len(parts) != 2 or not parts[1].isdigit():
            raise ValueError('invalid GPU app inventory')
        if parts[0] in counts:
            counts[parts[0]] += 1
    if any(count > 1 for count in counts.values()):
        raise RuntimeError('target GPU has multiple compute applications')


def host_preflight():
    root = Path('/sys/fs/cgroup')
    maximum, current = (root / 'memory.max').read_text().strip(), int((root / 'memory.current').read_text())
    if maximum == 'max':
        raise ValueError('unbounded cgroup memory cannot be safely preflighted')
    available = int(maximum) - current
    pressure = (root / 'memory.pressure').read_text().splitlines()
    line = next(row for row in pressure if row.startswith('full '))
    psi = float(next(value.split('=')[1] for value in line.split() if value.startswith('avg10=')))
    free = shutil.disk_usage('/tmp').free
    if available < 64 << 30 or psi >= 2 or free < 20 << 30:
        raise RuntimeError('insufficient host memory/headroom or local scratch')
    return {'memory_headroom': available, 'memory_psi_full_avg10': psi, 'tmp_free': free}


def connect_peer(node, address, port, timeout=60):
    deadline = time.monotonic() + timeout
    if node == 0:
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(('0.0.0.0', port)); listener.listen(1); listener.settimeout(timeout)
            conn, _ = listener.accept()
    else:
        while True:
            try:
                conn = socket.create_connection((address, port), timeout=3)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError('peer connection deadline')
                time.sleep(.2)
    conn.settimeout(timeout)
    return conn


def mapping_hash(arm):
    layers = [f'trunk.{i}' for i in range(48)] + ['mtp.0']
    permutation = (list(range(16)) if arm in ('A1', 'A2')
                   else [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15])
    return hashlib.sha256(canonical({'schema': 'expert-placement-reference-v1', 'layers': layers,
                                     'ep_size': 2, 'physical_to_logical': [permutation] * 49})).hexdigest()


def validate_ptxas(identity):
    path = Path(identity['ptxas_path'])
    if path.is_symlink() or not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError('ptxas must be an executable, non-symlink file')
    if file_hash(path) != identity['ptxas_sha256']:
        raise ValueError('ptxas SHA mismatch')
    output = subprocess.check_output([str(path), '--version'], stderr=subprocess.STDOUT, text=True,
                                     timeout=15, env={'PATH': '/usr/bin:/bin', 'LC_ALL': 'C'})
    versions = re.findall(r'\bV[0-9]+\.[0-9]+\.[0-9]+\b', output)
    if versions != [identity['ptxas_version']]:
        raise ValueError('ptxas version mismatch')
    return {'ptxas_sha256': identity['ptxas_sha256'], 'ptxas_path': str(path),
            'ptxas_version': identity['ptxas_version']}


def compute_cuda_headers_digest(include_path, cc_path):
    root = Path(include_path)
    compiler = Path(cc_path)
    if root.is_symlink() or not root.is_dir() or compiler.is_symlink() or not compiler.is_file() or not os.access(compiler, os.X_OK):
        raise ValueError('CUDA include root or C compiler unavailable')
    root = root.resolve(strict=True)
    source = '#include <cuda.h>\n#include <cuda_runtime_api.h>\n'
    output = subprocess.check_output([str(compiler), '-MM', '-I' + str(root), '-xc', '-'], input=source,
                                     text=True, stderr=subprocess.STDOUT, timeout=20,
                                     env={'PATH': '/usr/bin:/bin', 'LC_ALL': 'C'})
    # GCC Makefile dependency output contains escaped line continuations.
    tokens = shlex.split(output.replace('\\\n', ' '))
    if not tokens or not tokens[0].endswith(':'):
        raise ValueError('invalid CUDA header dependency output')
    paths = []
    for name in tokens[1:]:
        path = Path(name)
        if path.is_symlink() or not path.is_file() or not path.resolve(strict=True).is_relative_to(root):
            raise ValueError('CUDA header dependency outside pinned include root')
        paths.append(path.resolve(strict=True))
    if len(set(paths)) != len(paths) or not {root / 'cuda.h', root / 'cuda_runtime_api.h'} <= set(paths):
        raise ValueError('CUDA header dependency coverage mismatch')
    hashes = {str(path.relative_to(root)): file_hash(path) for path in paths}
    return hashlib.sha256(canonical(hashes)).hexdigest()


def validate_cuda_headers(identity):
    compiler = Path(identity['cc_path'])
    if compiler.is_symlink() or not compiler.is_file() or not os.access(compiler, os.X_OK):
        raise ValueError('C compiler missing or symbolic')
    if file_hash(compiler) != identity['cc_sha256']:
        raise ValueError('C compiler SHA mismatch')
    actual = compute_cuda_headers_digest(identity['cuda_include_path'], identity['cc_path'])
    if actual != identity['cuda_headers_sha256']:
        raise ValueError('CUDA headers SHA mismatch')
    return {'cuda_headers_sha256': actual, 'cc_sha256': identity['cc_sha256']}


def source_preflight(identity, root, config, python, megatron_root, runtime_root):
    root, megatron_root = map(lambda p: Path(p).resolve(strict=True), (root, megatron_root))
    config, python = Path(config).resolve(strict=True), Path(python).resolve(strict=True)
    if (not root.is_relative_to(Path('/tmp')) or not megatron_root.is_relative_to(Path('/tmp'))
            or not config.is_relative_to(Path('/tmp')) or not config.is_file() or not python.is_file()):
        raise ValueError('configuration must be node-local and interpreter must exist')
    actual = {'source_sha256': tree_hash(root, SOURCE_FILES, SOURCE_TREES),
              'config_sha256': file_hash(config), 'python_sha256': file_hash(python),
              'megatron_sha256': tree_hash(megatron_root, (), ('megatron',)),
              'mapping_sha256': mapping_hash(identity['arm'])}
    actual['ptxas_sha256'] = validate_ptxas(identity)['ptxas_sha256']
    actual.update(validate_cuda_headers(identity))
    if any(actual[key] != identity[key] for key in actual):
        raise ValueError('source, runtime, config or mapping SHA mismatch')
    return actual


def make_worker_env(source, *, identity, node, devices, root, config, megatron_root):
    rejected = ('RANK', 'WORLD', 'LOCAL', 'GROUP', 'MASTER', 'TORCHELASTIC_', 'OWNER_',
                'CUDA_', 'NCCL_', 'TORCH_', 'PYTHON', 'LD_', 'TRITON_', 'CUDNN_', 'CUBLAS_',
                'QWEN_', 'FLASH_', 'PTXAS_', 'DISABLE_PTXAS_OPT', 'NVPTX_', 'LLVM_',
                'CPATH', 'C_INCLUDE_PATH', 'CPLUS_INCLUDE_PATH', 'COMPILER_PATH', 'GCC_EXEC_PREFIX',
                'CFLAGS', 'CPPFLAGS', 'LDFLAGS', 'LIBRARY_PATH')
    env = {key: value for key, value in source.items() if not key.startswith(rejected)}
    env.update({'CUDA_VISIBLE_DEVICES': ','.join(map(str, devices)),
                'OWNER_TINY_ARM': identity['arm'], 'OWNER_TINY_NO_CHECKPOINT': '1',
                'OWNER_TINY_SYNTHETIC_ONLY': '1', 'OWNER_TINY_CONFIG': str(Path(config).resolve()),
                'OWNER_TINY_CONFIG_SHA256': identity['config_sha256'], 'OMP_NUM_THREADS': '1',
                'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
                'PYTHONPATH': ':'.join((str(Path(root).resolve() / 'src'), str(Path(root).resolve()),
                                        str(Path(megatron_root).resolve()))),
                'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONHASHSEED': '0', 'PYTHONNOUSERSITE': '1',
                'TORCH_NCCL_BLOCKING_WAIT': '0', 'TORCH_NCCL_DUMP_ON_TIMEOUT': '0', 'NCCL_DEBUG': 'WARN',
                'TRITON_PTXAS_PATH': identity['ptxas_path'],
                'TRITON_CUDACRT_PATH': identity['cuda_include_path'],
                'TRITON_CUDART_PATH': identity['cuda_include_path'], 'CC': identity['cc_path']})
    return env


def validate_driver_compile(identity, runtime, python, env):
    # Compile exactly the Triton NVIDIA driver C source with no cache or GPU.
    driver = Path(runtime['manifest']['packages']['triton']['root']) / 'backends/nvidia/driver.c'
    if driver.is_symlink() or not driver.is_file():
        raise ValueError('pinned Triton NVIDIA driver source missing')
    python_include = subprocess.check_output([str(Path(python).absolute()), '-c',
        "import sysconfig; print(sysconfig.get_paths()['include'])"], env=env, text=True, timeout=20).strip()
    if not Path(python_include, 'Python.h').is_file():
        raise ValueError('Python C headers missing')
    subprocess.check_output([identity['cc_path'], '-fsyntax-only', '-I' + identity['cuda_include_path'],
                             '-I' + python_include, str(driver)], stderr=subprocess.STDOUT,
                            env={'PATH': '/usr/bin:/bin', 'LC_ALL': 'C'}, timeout=30)
    return {'status': 'PASS', 'driver_sha256': file_hash(driver)}


def drain_owned_children(grace_seconds=5):
    """TERM, then KILL only PID-pinned direct/adopted children until ECHILD."""
    started = time.monotonic()
    signalled_term, signalled_kill = set(), set()
    while True:
        try:
            pid, _status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid:
            continue
        for child in _children():
            if child not in signalled_term:
                if _signal_adopted(child, signal.SIGTERM):
                    signalled_term.add(child)
            elif time.monotonic() - started >= grace_seconds and child not in signalled_kill:
                if _signal_adopted(child, signal.SIGKILL):
                    signalled_kill.add(child)
        time.sleep(.05)


def validate_local_reports(node, identity, out):
    reports = []
    for rank in (node * 2, node * 2 + 1):
        path = Path(out) / f'owner-tiny-rank-{rank}.json'
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 8 << 20:
            raise ValueError('missing or invalid local rank report')
        report = json.loads(path.read_text())
        if (report.get('status') != 'PASS' or report.get('rank') != rank or report.get('ep_rank') != rank % 2
                or report.get('arm') != identity['arm'] or report.get('config_sha256') != identity['config_sha256']
                or report.get('mapping_sha256') != identity['mapping_sha256']):
            raise ValueError('local rank report identity mismatch')
        routes, results = report.get('routes'), report.get('results')
        if (not isinstance(routes, dict) or len(routes) != 49 or any(count != 2 for count in routes.values())
                or not isinstance(results, list) or len(results) != 2):
            raise ValueError('local route/update report incomplete')
        for step, row in enumerate(results, 1):
            if (not isinstance(row, dict) or row.get('step') != step
                    or type(row.get('tokens')) is not int or row['tokens'] <= 0
                    or type(row.get('loss')) not in (int, float) or not math.isfinite(row['loss'])):
                raise ValueError('invalid local step result')
        for suffix in ('bin', 'json'):
            archive = Path(out) / f'tensors-rank-{rank}.{suffix}'
            if archive.is_symlink() or not archive.is_file():
                raise ValueError('local rank archive missing')
        reports.append({'rank': rank, 'sha256': file_hash(path)})
    return reports


def guard_run(*, node, identity, token, devices, root, config, python, megatron_root, runtime_root, out):
    check_identity(identity)
    if node not in (0, 1) or len(token) != 32:
        raise ValueError('invalid node or session secret')
    out = Path(out)
    if not out.is_absolute() or not out.parent.resolve(strict=True).is_relative_to(Path('/tmp')):
        raise ValueError('output must be in a private node-local /tmp directory')
    # O_EXCL permanently burns this node-local run ID even when preflight fails.
    marker = Path('/tmp') / ('owner-mfsdp-tiny-session-' + identity['session'])
    fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
    os.close(fd)
    out.mkdir(mode=0o700)
    locks = acquire_locks(devices)
    monitor = None; sock = None; health_failure = []; result = None; code = None; cleanup = None
    try:
        hashes = source_preflight(identity, root, config, python, megatron_root, runtime_root)
        env = make_worker_env(os.environ, identity=identity, node=node, devices=devices,
                              root=root, config=config, megatron_root=megatron_root)
        cache, triton_cache, scratch = (out / 'pycache', out / 'triton-cache', out / 'tmp')
        for directory in (cache, triton_cache, scratch):
            directory.mkdir(mode=0o700)
        env.update({'PYTHONPYCACHEPREFIX': str(cache.resolve()),
                    'TRITON_CACHE_DIR': str(triton_cache.resolve()), 'TMPDIR': str(scratch.resolve())})
        runtime = validate_runtime_origins(python, runtime_root, env)
        if runtime['runtime_sha256'] != identity['runtime_sha256']:
            raise ValueError('runtime SHA mismatch')
        hashes['runtime_sha256'] = runtime['runtime_sha256']
        driver_compile = validate_driver_compile(identity, runtime, python, env)
        checks = []
        for _ in range(2):
            checks.append(host_preflight()); ensure_gpu_idle(devices); time.sleep(.2)
        preflight = {'status': 'PASS', 'node': node, 'hashes': hashes, 'host': checks,
                     'physical_devices': devices, 'runtime_module_origins': runtime['origins'],
                     'driver_compile': driver_compile,
                     'no_checkpoint': True, 'synthetic_only': True}
        sock = connect_peer(node, identity['master_addr'], identity['control_port'])
        # Last local checks precede READY; GO requires authenticated READY on both nodes.
        preflight['final_host'] = host_preflight(); ensure_gpu_idle(devices)
        admission = authenticated_exchange(sock, token, node, identity, preflight)
        monitor = PeerMonitor(sock, token, node, identity)
        env['OWNER_TINY_OUT'] = str(out.resolve())
        command = [str(Path(python).absolute()), '-m', 'torch.distributed.run', '--nnodes=2',
                   '--nproc-per-node=2', '--node-rank=' + str(node), '--max-restarts=0',
                   '--master-addr=' + identity['master_addr'], '--master-port=' + str(identity['master_port']),
                   str(Path(root).resolve() / 'tests/contract/owner_mfsdp_tiny_worker.py')]
        last_check = 0.0
        def healthcheck():
            nonlocal last_check
            try:
                monitor.poll()
                if time.monotonic() - last_check > 2:
                    host_preflight(); ensure_running_gpu_exclusive(devices); last_check = time.monotonic()
            except Exception as exc:
                health_failure.append(f'{type(exc).__name__}: {exc}')
                raise
        code, cleanup = _run_subreaped(command, env, out / 'launcher.log', identity['timeout_seconds'],
                                       grace_seconds=5, drain_seconds=20, healthcheck=healthcheck)
        if not cleanup['tree_empty_echild']:
            # Preserve locks until kernel ECHILD even if the health deadline expired.
            try: monitor.send('done', ok=False)
            except Exception: pass
            drain_owned_children()
        ok = (code == 0 and cleanup['tree_empty_echild'] and not cleanup['timed_out']
              and not cleanup['interrupted'] and not cleanup['health_abort'] and not health_failure)
        local_reports = validate_local_reports(node, identity, out) if ok else []
        both_done = monitor.finish(ok)
        result = {'status': 'PASS' if ok and both_done else 'FAIL', 'node': node, 'identity': identity,
                  'admission': admission, 'preflight': preflight, 'local_reports': local_reports, 'exit_code': code,
                  'cleanup': cleanup, 'health_failure': health_failure,
                  'scope': 'synthetic random tiny no-save; not MFU or real training'}
        return result
    finally:
        active_error = sys.exc_info()[1]
        if sock is not None:
            if result is None and monitor is not None:
                try: monitor.send('done', ok=False)
                except Exception: pass
            sock.close()
        # An unexpected Python exception may interrupt the normal runner;
        # still terminate only our own pinned descendants and wait for ECHILD.
        watched = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
        old_handlers = {sig: signal.signal(sig, lambda *_: None) for sig in watched}
        try:
            while True:
                try:
                    drain_owned_children()
                    break
                except BaseException as exc:
                    print(f'cleanup retry while holding locks: {type(exc).__name__}', file=sys.stderr, flush=True)
                    time.sleep(.25)
        finally:
            for fd in locks:
                os.close(fd)
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)
        if result is None:
            result = {'status': 'FAIL', 'node': node, 'identity': identity, 'exit_code': code,
                      'cleanup': cleanup, 'health_failure': health_failure,
                      'exception': (f'{type(active_error).__name__}: {active_error}' if active_error else 'unknown')}
        (out / 'guard-result.json').write_text(json.dumps(result, sort_keys=True) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--enable-synthetic-no-save', action='store_true')
    parser.add_argument('--node', type=int, choices=(0, 1), required=True)
    parser.add_argument('--identity-file', type=Path, required=True)
    parser.add_argument('--token-file', type=Path, required=True)
    parser.add_argument('--devices', required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--python', type=Path, required=True)
    parser.add_argument('--megatron-root', type=Path, required=True)
    parser.add_argument('--runtime-root', type=Path, help='deprecated; origins are independently bound')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not args.enable_synthetic_no_save:
        parser.error('explicit synthetic no-save authorization required')
    values = args.devices.split(',')
    if len(values) != 2 or any(not value.isdecimal() for value in values):
        parser.error('two physical numeric device indices required')
    identity = json.loads(private_file(args.identity_file).read_text())
    result = guard_run(node=args.node, identity=identity, token=read_secret(args.token_file),
                       devices=[int(value) for value in values], root=args.root, config=args.config,
                       python=args.python, megatron_root=args.megatron_root, runtime_root=args.runtime_root, out=args.out)
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0 if result['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
