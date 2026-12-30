"""Preflight for an isolated 12-step CE64 profiling run; never starts training.

Output is compatible with the existing authenticated two-node admission
exchange. A PASS is a point-in-time observation, not a GPU reservation. The
trainer and all its runtime monitors remain independently responsible for
enforcing their own safety and failure conditions.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def command(args, *, env=None, cwd=None, timeout=180):
    return subprocess.run(args, check=True, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, env=env, cwd=cwd, timeout=timeout).stdout


def resource_sample():
    output = command(['nvidia-smi', '--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu',
                      '--format=csv,noheader,nounits'], timeout=10)
    gpus = []
    for line in output.splitlines():
        index, uuid, name, used, total, utilization = [part.strip() for part in line.split(',')]
        gpus.append(dict(index=int(index), uuid=uuid, name=name, memory_used_mib=int(used),
                         memory_total_mib=int(total), utilization_percent=int(utilization)))
    apps = command(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], timeout=10).strip()
    if (len(gpus) != 8 or {g['index'] for g in gpus} != set(range(8)) or apps
            or any('H100' not in g['name'] or g['memory_total_mib'] < 79000
                   or g['memory_used_mib'] > 3 or g['utilization_percent'] for g in gpus)):
        raise ValueError('eight idle H100 GPUs with no compute applications required')
    return gpus


PROOF_12 = r'''
from pathlib import Path
import sys
run, checkpoint, proof = map(Path, sys.argv[1:])
source = (run / 'proof-check.py').read_text()
assert source.count('stop_after_step=60') == 1 and source.count('stop_iteration=60') == 1
source = source.replace('stop_after_step=60', 'stop_after_step=12').replace('stop_iteration=60', 'stop_iteration=12')
start = source.index('    window = window_from_environment(')
end = source.index('    policy.validate_runtime(native, callbacks)', start)
source = source[:start] + '    callbacks = [callback]\n' + source[end:]
sys.argv = ['proof-check.py', '--config', str(run / 'configs/run/flash_next_16gpu_native4k_ga1_diagnostic.toml'),
            '--init', str(checkpoint), '--proof', str(proof), '--ga', '1']
exec(compile(source, '<12-step-in-memory-proof-check>', 'exec'), {'__name__': '__main__'})
print('12-step no-save, no-MFU-window runtime gate: PASS')
'''


def run(args):
    root = Path(args.run).resolve(strict=True)
    checkpoint = Path(args.checkpoint).resolve(strict=True)
    proof = Path(args.proof).resolve(strict=True)
    if not root.is_relative_to('/tmp') or root != Path(args.run):
        raise ValueError('run must be an absolute node-local path without symlink aliases')
    if digest(root / 'source.sha256') != args.manifest_sha256:
        raise ValueError('snapshot manifest differs')
    command(['sha256sum', '-c', 'source.sha256'], cwd=root)
    probe_sha = digest(root / 'tools/flash_next_perf_probe.py')
    data_cmd = [sys.executable, str(root / 'native4k_admission.py'), '--audit-root', args.audit_root,
                '--target-root', str(root), '--source-sha256', args.audit_source_sha256,
                '--reference-node0-sha256', args.reference_node0_sha256,
                '--reference-node1-sha256', args.reference_node1_sha256,
                '--candidate-node0-sha256', args.candidate_node0_sha256,
                '--candidate-node1-sha256', args.candidate_node1_sha256]
    data_gate = json.loads(command(data_cmd))
    if data_gate.get('status') != 'PASS' or data_gate.get('training_authorization') is not False:
        raise ValueError('native 4K data gate did not pass')
    env = dict(os.environ, PYTHONPATH=f'{root}/src:/tmp/qwen4-kickoff-megatron',
               CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', QWEN_FLASH_CE_CHUNK_TOKENS='64')
    proof_out = command([args.training_python, '-c', PROOF_12, str(root), str(checkpoint), str(proof)], env=env)
    if '12-step no-save, no-MFU-window runtime gate: PASS' not in proof_out:
        raise ValueError('12-step proof/recipe gate did not pass')
    sys.path.insert(0, str(root / 'monitor'))
    from node_monitor import read_key_values, read_pressure, read_scalar
    # Observe GPUs after slow checks, minimizing staleness before handshake.
    samples = []
    for i in range(3):
        samples.append({'wall_time_ns': time.time_ns(), 'gpus': resource_sample()})
        if i != 2:
            time.sleep(1)
    maximum, current = read_scalar('memory.max'), read_scalar('memory.current')
    pressure, events, stat = read_pressure('memory.pressure'), read_key_values('memory.events'), read_key_values('memory.stat')
    keys = ('anon', 'shmem', 'slab_unreclaimable')
    if any(type(stat.get(k)) is not int for k in keys):
        raise ValueError('missing cgroup memory accounting')
    proxy = sum(stat[k] for k in keys)
    available = None
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            available = int(line.split()[1]) * 1024
    if (type(maximum) is not int or maximum < 1550000000000 or type(current) is not int
            or not 0 <= current <= maximum or type(available) is not int or available < 64 * 1024**3
            or proxy >= 1500000000000 or (current >= maximum * .95 and proxy >= 1350000000000)
            or pressure.get('full', {}).get('avg10', 101) > 1):
        raise ValueError('cgroup/host memory capacity or pressure guard failed')
    fs = os.statvfs(root)
    if fs.f_bavail * fs.f_frsize < 20 * 1024**3:
        raise ValueError('local output free space below 20 GiB')
    with tempfile.TemporaryDirectory(prefix='flash-perf-preflight-', dir='/tmp') as temp:
        path = Path(temp) / 'write-test'
        with path.open('xb') as f:
            f.write(b'flash-perf-probe'); f.flush(); os.fsync(f.fileno())
        if path.read_bytes() != b'flash-perf-probe':
            raise ValueError('node-local output readback differs')
    identity = {'mode': 'native4k_ce64_probe_no_save_v1', 'run': str(root),
                'manifest_sha256': args.manifest_sha256, 'probe_sha256': probe_sha,
                'audit_source_sha256': args.audit_source_sha256,
                'reference_node0_sha256': args.reference_node0_sha256,
                'reference_node1_sha256': args.reference_node1_sha256,
                'candidate_node0_sha256': args.candidate_node0_sha256,
                'candidate_node1_sha256': args.candidate_node1_sha256,
                'checkpoint': str(checkpoint), 'proof_sha256': digest(proof),
                'preflight_sha256': digest(__file__), 'training_python': args.training_python,
                'fla_tilelang': os.environ.get('FLA_TILELANG'),
                'session': args.session, 'ce_chunk_tokens': 64, 'steps': 12,
                'probe_first': 9, 'probe_last': 11, 'mfu_window': None}
    return {'status': 'PASS', 'training_authorization': False, 'node': args.node,
            'identity': identity, 'data_gate': data_gate, 'resources': samples,
            'memory': {'current': current, 'max': maximum, 'unreclaimable_proxy': proxy,
                       'mem_available': available, 'pressure': pressure, 'events': events},
            'wall_time_ns': time.time_ns(), 'proof_12': 'PASS',
            'limitations': ['resource observation is not a reservation', 'data gate covers only the audited prefix',
                            'GPU training, distributed numerical correctness and recovery are not validated']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--node', type=int, choices=(0, 1), required=True)
    for field in ('run', 'checkpoint', 'proof', 'audit-root', 'manifest-sha256', 'audit-source-sha256',
                  'reference-node0-sha256', 'reference-node1-sha256',
                  'candidate-node0-sha256', 'candidate-node1-sha256', 'session', 'training-python', 'output'):
        p.add_argument('--' + field, required=True)
    args = p.parse_args()
    try:
        result = run(args)
    except Exception as exc:
        result = {'status': 'FAIL', 'training_authorization': False, 'node': args.node,
                  'error': f'{type(exc).__name__}: {exc}', 'wall_time_ns': time.time_ns()}
    fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as f:
        json.dump(result, f, indent=2, sort_keys=True); f.write('\n'); f.flush(); os.fsync(f.fileno())
    print(json.dumps({'status': result['status'], 'error': result.get('error')}))
    return int(result['status'] != 'PASS')


if __name__ == '__main__':
    raise SystemExit(main())
