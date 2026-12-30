"""Dedicated node-local GA no-save resource gate; does not authorize training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
try:
    from precast_mode import ENV as PRECAST_ENV, parse_mode
except ModuleNotFoundError as exc:
    if exc.name != 'precast_mode': raise
    from tools.experimental.diagnostic_supervision.precast_mode import ENV as PRECAST_ENV, parse_mode



EXPECTED_PYTHON = '/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python'

def validate_training_python(value):
    if value != EXPECTED_PYTHON:
        raise ValueError('Python differs from training executable')
    return str(Path(value).resolve(strict=True))

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def writable_local(directory):
    fd, name = tempfile.mkstemp(prefix='.local-admission-', dir=directory)
    try:
        payload = b'flash-local-only\0' * 65536
        with os.fdopen(fd, 'wb') as out:
            out.write(payload)
            out.flush()
            os.fsync(out.fileno())
        if Path(name).read_bytes() != payload:
            raise ValueError('local filesystem readback differs')
    finally:
        os.unlink(name)


def filesystem_type(path):
    path = Path(path).resolve(strict=True)
    matches = []
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        before, sep, after = line.partition(' - ')
        if not sep:
            continue
        fields, tail = before.split(), after.split()
        if len(fields) < 5 or not tail:
            continue
        mount = fields[4].replace('\\040', ' ').replace('\\011', '\t').replace('\\134', '\\')
        if path.is_relative_to(mount):
            matches.append((len(mount), tail[0]))
    if not matches:
        raise ValueError('local filesystem type unavailable')
    return max(matches)[1]


def command(args, *, cwd=None, env=None, timeout=300):
    result = subprocess.run(args, cwd=cwd, env=env, check=True, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    return result.stdout


class GaDataError(RuntimeError):
    """Safe public summary; private child output remains node-local."""


def ga_data_command(args, *, run_root, node, timeout=300):
    """Run the existing GA gate with complete, private node-local output.

    The private directory is outside the run tree so ordinary run archives do
    not include child output. Its path is deterministic for local operators;
    neither its contents nor raw child error text enters the public report.
    """
    if type(node) is not int or node not in (0,1):raise ValueError('invalid node')
    root=Path(run_root).resolve(strict=True)
    if root!=Path(run_root) or not root.is_relative_to('/tmp'):
        raise ValueError('GA private logs require a canonical node-local run')
    if Path('/tmp').resolve(strict=True)!=Path('/tmp') or filesystem_type('/tmp') not in ('overlay','ext4','xfs'):
        raise ValueError('GA private logs require node-local /tmp')
    ident=hashlib.sha256(os.fsencode(str(root))).hexdigest()[:24]
    private=Path('/tmp')/f'.flash-ga-data-private-{ident}-node{node}'
    os.mkdir(private,0o700)
    outfd=errfd=None;exit_code=None;timed_out=False;failure=None
    try:
        flags=os.O_RDWR|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC
        outfd=os.open(private/'stdout.bin',flags,0o600)
        errfd=os.open(private/'stderr.bin',flags,0o600)
        try:
            child=subprocess.Popen(args,stdout=outfd,stderr=errfd)
        except OSError:
            failure='spawn_error'
        else:
            try:
                try:exit_code=child.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    timed_out=True;child.kill();exit_code=child.wait()
            except BaseException:
                # Match subprocess.run's cleanup: do not abandon an owned child.
                try:child.kill()
                except ProcessLookupError:pass
                child.wait()
                raise
        os.fsync(outfd);os.fsync(errfd)
        if timed_out:failure='timeout'
        elif exit_code is not None and exit_code!=0:failure='nonzero_exit'
        metadata={'exit_code':exit_code,'timed_out':timed_out,'failure_kind':failure}
        fd=os.open(private/'result.json',os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o600)
        with os.fdopen(fd,'w') as out:
            json.dump(metadata,out,sort_keys=True);out.write('\n');out.flush();os.fsync(out.fileno())
        if failure is not None:
            raise GaDataError(f'GA data subprocess {failure}; exit_code={exit_code}; private output retained locally')
        os.lseek(outfd,0,os.SEEK_SET);chunks=[]
        while True:
            chunk=os.read(outfd,1024*1024)
            if not chunk:break
            chunks.append(chunk)
        try:return b''.join(chunks).decode()
        except UnicodeError:raise GaDataError('GA data stdout is not valid UTF-8; private output retained locally') from None
    finally:
        if outfd is not None:os.close(outfd)
        if errfd is not None:os.close(errfd)


def run(args):
    # The launch interface is explicit even though the model switch defaults off.
    if type(args.precast_mode) is not int or args.precast_mode not in (0, 1):
        raise ValueError('explicit QSA precast mode required')
    precast = parse_mode(str(args.precast_mode), qsa_mode=str(args.qsa_mode))
    run_root = Path(args.run).resolve(strict=True)
    audit_root = Path(args.audit).resolve(strict=True)
    baseline = Path(args.baseline).resolve(strict=True)
    if not all(p.is_relative_to('/tmp') for p in (run_root, audit_root, baseline)):
        raise ValueError('run and audit evidence must be node-local under /tmp')
    if run_root != Path(args.run) or audit_root != Path(args.audit) or baseline != Path(args.baseline):
        raise ValueError('local paths must be absolute and have no symlink aliases')
    sys.path.insert(0, str(run_root / 'monitor'))
    from preflight import data_checks, gpu_inventory, run as inventory_command
    from node_monitor import read_key_values, read_pressure, read_scalar

    failures = []
    details = {}
    def check(name, fn):
        try:
            details[name] = fn()
        except Exception as exc:
            failures.append(f'{name}: {type(exc).__name__}: {exc}')

    def sources():
        if sha(run_root / 'source.sha256') != args.source_sha256:
            raise ValueError('run source manifest differs from pinned digest')
        command(['sha256sum', '-c', 'source.sha256'], cwd=run_root)
        return {'manifest_sha256': args.source_sha256}
    check('source', sources)

    def environment():
        expected = EXPECTED_PYTHON
        validate_training_python(args.python)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', PYTHONOPTIMIZE='0',
                   OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   QWEN_FLASH_QSA_DENSE_IMPLICIT=str(args.qsa_mode),
                   **{PRECAST_ENV: precast},
                   PYTHONPATH=f'{run_root}/src:/tmp/qwen4-kickoff-megatron',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        output = command([expected, str(run_root/'environment_identity.py')], env=env)
        prefix = 'QWEN_ENV_IDENTITY_JSON='
        lines = [line[len(prefix):] for line in output.splitlines() if line.startswith(prefix)]
        if len(lines) != 1: raise ValueError('environment identity record missing or duplicated')
        data = json.loads(lines[0])
        if data.get('python_executable') != expected: raise ValueError('interpreter self-report differs')
        return data
    check('environment', environment)

    def resources():
        gpus = gpu_inventory()
        apps = inventory_command('nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader')
        if len(gpus) != 8 or {g['index'] for g in gpus} != set(range(8)) or apps:
            raise ValueError('requires eight unoccupied GPUs and no compute apps')
        if any('H100' not in g['name'] or g['memory_total_mib'] < 79000
               or g['memory_used_mib'] > 3 or g['utilization_percent'] for g in gpus):
            raise ValueError('GPU busy or incorrect hardware')
        maximum, current = read_scalar('memory.max'), read_scalar('memory.current')
        pressure, events = read_pressure('memory.pressure'), read_key_values('memory.events')
        memory_stat = read_key_values('memory.stat')
        if any(type(memory_stat.get(key)) is not int for key in ('anon', 'shmem', 'slab_unreclaimable')):
            raise ValueError('required cgroup memory accounting unavailable')
        unreclaimable_proxy = sum(memory_stat[key] for key in ('anon', 'shmem', 'slab_unreclaimable'))
        host_values = {}
        for line in Path('/proc/meminfo').read_text().splitlines():
            key, _, value = line.partition(':')
            if key == 'MemAvailable':
                host_values[key] = int(value.split()[0]) * 1024
        available = host_values.get('MemAvailable')
        if (type(maximum) is not int or type(current) is not int or maximum < 1550000000000
                or current < 0 or current > maximum or type(available) is not int
                or available < 64 * 1024**3 or unreclaimable_proxy >= 1500000000000
                or (current >= maximum * .95 and unreclaimable_proxy >= 1350000000000)
                or pressure.get('full', {}).get('avg10', 101) > 1):
            raise ValueError('cgroup memory capacity/pressure guard failed')
        return {'gpus': gpus, 'memory_max': maximum, 'memory_current': current,
                'cgroup_headroom': maximum-current, 'unreclaimable_proxy': unreclaimable_proxy,
                'host_mem_available': available,
                'memory_pressure': pressure, 'memory_events': events,
                'memory_estimate': '1.35 TB plus 0.20 TB margin; proxy and reclaim are not reservations'}

    def local_disk():
        if not run_root.is_relative_to('/tmp') or (run_root / 'training').exists():
            raise ValueError('local run must be new and have no existing training output')
        fs = os.statvfs(run_root)
        free = fs.f_bavail * fs.f_frsize
        kind = filesystem_type(run_root)
        if kind not in ('overlay', 'ext4', 'xfs'):
            raise ValueError(f'unsupported nonlocal or memory-backed filesystem: {kind}')
        if free < 20 * 1024**3:
            raise ValueError('local evidence disk free below 20 GiB')
        writable_local(run_root)
        return {'filesystem_type': kind, 'filesystem_free_bytes': free, 'write_fsync_read': 'PASS',
                'scope': 'local diagnostic output only; no shared checkpoint claim'}
    check('local_output', local_disk)

    def inputs():
        if sha(baseline / 'world16-summary.json') != args.baseline_sha256:
            raise ValueError('baseline data summary differs')
        return data_checks(baseline / 'world16-summary.json', baseline,
                           run_root / 'configs', run_root / 'src')
    check('baseline_data', inputs)

    def ga_data():
        output = ga_data_command([sys.executable, str(run_root / 'ga_admission.py'), '--audit-root', str(audit_root),
            '--target-root', str(run_root), '--source-manifest-sha256', args.ga_source_sha256,
            '--node0-manifest-sha256', args.ga_node0_sha256, '--node1-manifest-sha256', args.ga_node1_sha256,
            '--ga', str(args.ga)], run_root=run_root, node=args.node)
        try:value = json.loads(output)
        except (ValueError,TypeError):raise GaDataError('GA data stdout is not valid JSON; private output retained locally') from None
        if not isinstance(value,dict) or value.get('status') != 'PASS' or value.get('training_authorization') is not False:
            raise GaDataError('GA data gate differs; private output retained locally')
        return value
    check('ga_data', ga_data)

    def proof():
        path = Path(args.proof).resolve(strict=True)
        if path != Path(args.proof) or sha(path) != args.proof_sha256:
            raise ValueError('original shared proof path or SHA differs')
        init = Path(args.init).resolve(strict=True)
        hf_source = Path(args.hf_source).resolve(strict=True)
        proof_data = json.loads(path.read_text())
        if (init != Path(args.init) or hf_source != Path(args.hf_source)
                or proof_data.get('checkpoint') != str(init) or proof_data.get('source') != str(hf_source)):
            raise ValueError('proof checkpoint or HF source path differs')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', PYTHONOPTIMIZE='0',
                   OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', FLASH_FINAL_RUN=str(run_root),
                   FLASH_INITIAL_DIR=str(Path(args.init).parent),
                   QWEN_FLASH_QSA_DENSE_IMPLICIT=str(args.qsa_mode),
                   **{PRECAST_ENV: precast},
                   PYTHONPATH=f'{run_root}/src:/tmp/qwen4-kickoff-megatron',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        result = command([args.python, str(run_root / 'proof-check.py')], env=env)
        if 'GA4 BF16 PROOF, QSA MODE, NO-SAVE MFU WINDOW AND RECIPE PREFLIGHT PASS' not in result:
            raise ValueError('proof/recipe gate did not report success')
        return {'proof_sha256': args.proof_sha256, 'read_only_shared_proof': str(path)}
    check('proof', proof)
    # Check GPU and cgroup last, after potentially slow proof/data reads.
    check('resources', resources)

    identity = {'mode': 'ga4_no_save_local_v1', 'local_run': str(run_root),
        'source_sha256': args.source_sha256, 'ga_audit_source_sha256': args.ga_source_sha256,
        'ga_node0_sha256': args.ga_node0_sha256, 'ga_node1_sha256': args.ga_node1_sha256,
        'baseline_sha256': args.baseline_sha256, 'proof_sha256': args.proof_sha256,
        'checkpoint': str(args.init),
        'hf_source': args.hf_source, 'ga': args.ga, 'qsa_mode': args.qsa_mode,
        'qsa_precast_mode': int(precast),
        'fla_tilelang': os.environ.get('FLA_TILELANG'), 'environment': details.get('environment'), 'steps': 60, 'mfu_window': '10:59',
        'session': args.session}
    return {'status': 'FAIL' if failures else 'PASS', 'training_authorization': False,
            'node': args.node, 'wall_time_ns': time.time_ns(), 'identity': identity,
            'details': details, 'failures': failures,
            'limitations': ['no checkpoint write verified', 'local /tmp evidence is ephemeral',
                            'GA gradients and full training correctness require separate tests']}


def main():
    p = argparse.ArgumentParser()
    for option in ('run','audit','baseline','init','proof','python','hf-source','session',
                   'source-sha256','ga-source-sha256','ga-node0-sha256','ga-node1-sha256',
                   'baseline-sha256','proof-sha256','output'):
        p.add_argument('--' + option, required=True)
    p.add_argument('--node', type=int, choices=(0,1), required=True)
    p.add_argument('--ga', type=int, choices=(4,), required=True)
    p.add_argument('--qsa-mode', type=int, choices=(0,1), required=True)
    p.add_argument('--precast-mode', type=int, choices=(0,1), required=True)
    args = p.parse_args()
    report = run(args)
    fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as out:
        json.dump(report, out, indent=2)
        out.write('\n')
        out.flush()
        os.fsync(out.fileno())
    print(report['status'])
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
