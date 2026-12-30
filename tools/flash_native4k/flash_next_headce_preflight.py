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
from flash_next_ga2_window import check_mode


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



def run(args):
    boundary_mode = os.environ.get('FLASH_ALLOCATOR_BOUNDARY_MODE')
    window=check_mode(args.steps,os.environ,args.session)
    if (os.environ.get('QWEN_FLASH_AUDIT_SESSION') != args.session
            or os.environ.get('QWEN_FLASH_AUDIT_NOT_BEFORE_UTC') != args.audit_not_before_utc):
        raise ValueError('audit session and creation time must match the run session')
    if os.environ.get('PYTHONOPTIMIZE') or sys.flags.optimize:
        raise ValueError('Python assertions must be enabled for preflight')
    if os.environ.get('PYTORCH_CUDA_ALLOC_CONF') or os.environ.get('PYTORCH_ALLOC_CONF'):
        raise ValueError('default CUDA allocator configuration is required')
    if boundary_mode != 'reclaim':
        raise ValueError('allocator reclaim mode is required')
    expected_probe=('60','60') if args.steps==60 else ('9','11')
    if ((os.environ.get('FLASH_PERF_FIRST'),os.environ.get('FLASH_PERF_LAST')) != expected_probe
            or os.environ.get('FLASH_PERF_NVTX', '0') != '0' or os.environ.get('FLASH_PERF_TEARDOWN') != '1'):
        raise ValueError('the exact b759 probe window and teardown mode are required')
    evidence = Path(os.environ.get('FLASH_ALLOCATOR_OUTPUT', ''))
    expected_evidence = Path(args.run).parent / 'perf-output' / 'allocator'
    if evidence != expected_evidence or not evidence.is_dir() or evidence.is_symlink() or evidence.resolve() != evidence:
        raise ValueError('invalid node-local allocator evidence directory')
    perf=evidence.parent
    teardown=perf/'teardown'
    for directory in (perf,evidence,teardown):
        info=directory.lstat()
        if directory.is_symlink() or not directory.is_dir() or info.st_uid!=os.geteuid() or info.st_mode&0o077:
            raise ValueError('telemetry directories must be private, owned and nonsymlink')
    if any(evidence.iterdir()) or any(teardown.iterdir()):
        raise ValueError('telemetry directories must be fresh')
    pinned = Path('/tmp/qwen4-kickoff-megatron/megatron/core/distributed/finalize_model_grads.py')
    if digest(pinned) != 'bed6e8bfde238af8fbd9056ac995dc5e82e27eeeb6848440e145b95b082a14b5':
        raise ValueError('pinned finalize source changed')
    if (os.environ.get('QWEN_FLASH_HEAD_RECOMPUTE') != '1'
            or os.environ.get('QWEN_FLASH_CE_CHUNK_TOKENS') != '64'
            or os.environ.get('QWEN_FLASH_MFU_INTERVAL') != '1'):
        raise ValueError('head recompute, CE64 and per-step MFU observation must be enabled')
    if any(os.environ.get(k) for k in ('QWEN_FLASH_QSA_DENSE_IMPLICIT', 'FLA_TILELANG')):
        raise ValueError('unbound runtime options must be absent')
    root = Path(args.run).resolve(strict=True)
    checkpoint = Path(args.checkpoint).resolve(strict=True)
    proof = Path(args.proof).resolve(strict=True)
    if not root.is_relative_to('/tmp') or root != Path(args.run):
        raise ValueError('run must be an absolute node-local path without symlink aliases')
    if digest(root / 'source.sha256') != args.manifest_sha256:
        raise ValueError('snapshot manifest differs')
    command(['sha256sum', '-c', 'source.sha256'], cwd=root)
    probe_sha = digest(root / 'tools/flash_next_perf_probe.py')
    data_cmd = [sys.executable, str(root / 'ga2_admission.py'), '--audit-root', args.audit_root,
                '--target-root', str(root), '--source-sha256', args.audit_source_sha256,
                '--audit-session',args.session,'--audit-not-before-utc',args.audit_not_before_utc,
                '--ga1-node0-sha256', args.reference_node0_sha256,
                '--ga1-node1-sha256', args.reference_node1_sha256,
                '--ga2-node0-sha256', args.candidate_node0_sha256,
                '--ga2-node1-sha256', args.candidate_node1_sha256]
    data_gate = json.loads(command(data_cmd))
    if data_gate.get('status') != 'PASS' or data_gate.get('training_authorization') is not False:
        raise ValueError('native 4K data gate did not pass')
    env = dict(os.environ, PYTHONPATH=f'{root}/src:/tmp/qwen4-kickoff-megatron',
               CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', QWEN_FLASH_CE_CHUNK_TOKENS='64')
    proof_out = command([args.training_python, str(root / 'proof-check.py'), '--config',
                         str(root / 'configs/run/flash_next_16gpu_native4k_ga2_diagnostic.toml'),
                         '--init', str(checkpoint), '--proof', str(proof), '--ga', '2', '--steps', str(args.steps)], env=env)
    if 'NATIVE4K BF16 IMPORT PROOF AND NO-SAVE RECIPE PREFLIGHT PASS' not in proof_out:
        raise ValueError('requested proof/recipe gate did not pass')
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
    identity = {'mode': 'native4k_ga2_b759_ce64_no_save_v1', 'run': str(root),
                'manifest_sha256': args.manifest_sha256, 'probe_sha256': probe_sha,
                'audit_source_sha256': args.audit_source_sha256,
                'audit_session':args.session,'audit_not_before_utc':args.audit_not_before_utc,
                'reference_node0_sha256': args.reference_node0_sha256,
                'reference_node1_sha256': args.reference_node1_sha256,
                'candidate_node0_sha256': args.candidate_node0_sha256,
                'candidate_node1_sha256': args.candidate_node1_sha256,
                'checkpoint': str(checkpoint), 'proof_sha256': digest(proof),
                'preflight_sha256': digest(__file__), 'training_python': args.training_python,
                'fla_tilelang': os.environ.get('FLA_TILELANG'),
                'session': args.session, 'ce_chunk_tokens': 64, 'head_recompute': True, 'mfu_interval': 1, 'allocator_boundary_mode': boundary_mode, 'steps': args.steps, 'sequence_length': 4096, 'ga': 2,
                'probe_first': 60 if args.steps==60 else 9,
                'probe_last': 60 if args.steps==60 else 11, 'mfu_window': window}
    return {'status': 'PASS', 'training_authorization': False, 'node': args.node,
            'identity': identity, 'data_gate': data_gate, 'resources': samples,
            'memory': {'current': current, 'max': maximum, 'unreclaimable_proxy': proxy,
                       'mem_available': available, 'pressure': pressure, 'events': events},
            'wall_time_ns': time.time_ns(), f'proof_{args.steps}': 'PASS',
            'limitations': ['resource observation is not a reservation', 'data gate covers only the audited prefix',
                            'GPU training, distributed numerical correctness and recovery are not validated']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--node', type=int, choices=(0, 1), required=True)
    p.add_argument('--steps', type=int, choices=(12, 60), required=True)
    for field in ('run', 'checkpoint', 'proof', 'audit-root', 'manifest-sha256', 'audit-source-sha256', 'audit-not-before-utc',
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
