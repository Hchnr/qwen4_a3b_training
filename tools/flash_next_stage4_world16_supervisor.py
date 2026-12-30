"""Node-local bounded CPU-only supervisor for Stage4 WORLD16 replay."""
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
import tarfile
import threading

ROOT = Path('/share-mixed/project/eai_pwm/home/hcr/repos/qwen4_a3b_training')
RUNS = ROOT / 'outputs/flash-next.bbCEKuZ4/runs'
PYTHON = '/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python'
MASTER = 'job-7c3019b9-453e-4d8b-8cf6-21aa25efb70a-master-0'
WORKER = 'job-7c3019b9-453e-4d8b-8cf6-21aa25efb70a-worker-0'
FRAMEWORK = Path('/tmp/qwen4-kickoff-megatron/megatron')
FRAMEWORK_SHA = '46a58eec3c0237f674ba4813036832409c0390eb9253657692a886f04bab36fb'
ARCHIVE_SHA = '96829a268fc3bb91c565f38c54724b7afdb520ab2d9acc4560f7b89a30c81b4f'
STRICT_SHA = '571fd6204a4818d8fd275703b361b328808d54c4d3b726b16e914c03a6d4fef3'
TOOLS = ('__init__.py', 'flash_next_stage4_world16_probe.py', 'flash_next_stage4_no_save_replay.py',
         'flash_next_stage4_real_data_audit.py', 'flash_next_stage4_private_plan.py',
         'flash_next_stage4_private_replay.py', 'flash_next_omp8_sanitize_evidence.py')
AUDITED_TOOLS = TOOLS[3:]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def supervisor_digest(support):
    digest = hashlib.sha256()
    for path in (Path(__file__), support / 'subreaper_guard.py', support / 'world16_supervisor.py'):
        digest.update(path.name.encode() + b'\0')
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def tree_digest(root):
    files = sorted([*root.glob('src/qwen_sft/**/*.py'), *root.glob('configs/**/*.toml'),
                    *(root / 'tools' / name for name in TOOLS)])
    digest = hashlib.sha256()
    if not files:
        raise RuntimeError('empty source snapshot')
    for path in files:
        if path.is_symlink() or not path.is_file():
            raise RuntimeError('invalid source snapshot')
        digest.update(path.relative_to(root).as_posix().encode() + b'\0')
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def framework_digest():
    files = sorted(FRAMEWORK.rglob('*.py'))
    if not files or not (FRAMEWORK / 'bridge/models/qwen/qwen3/modeling/rope.py').is_file():
        raise RuntimeError('pinned Megatron unavailable')
    digest = hashlib.sha256()
    for path in files:
        if path.is_symlink():
            raise RuntimeError('symlinked framework source')
        digest.update(path.relative_to(FRAMEWORK).as_posix().encode() + b'\0')
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def verify_strict_sources(root):
    archive = RUNS / 'stage4-fixed-realdata.20261230/sixk-snapshot.tar.gz'
    if sha(archive) != STRICT_SHA:
        raise RuntimeError('prior fixed-data source snapshot mismatch')
    checked = set()
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar.getmembers():
            name = member.name
            selected = (name.startswith(('snapshot/src/qwen_sft/data/', 'snapshot/src/qwen_sft/sft/'))
                        and name.endswith('.py') and member.isfile())
            selected = selected or name in {'snapshot/tools/' + x for x in AUDITED_TOOLS}
            if not selected:
                continue
            if not member.isfile():
                raise RuntimeError('audited source is not a file')
            path = root / name.removeprefix('snapshot/')
            stream = tar.extractfile(member)
            if (path.is_symlink() or not path.is_file() or stream is None
                    or hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(stream.read()).digest()):
                raise RuntimeError('audited data/processor source changed')
            checked.add(name)
    if len(checked) != 28:
        raise RuntimeError('audited source inventory mismatch')
    return len(checked)


def evidence_valid(out, node, mode, fault):
    try:
        for rank in range(8 * node, 8 * node + 8):
            rows = [json.loads(s) for s in (out / f'progress-{rank:02d}.jsonl').read_text().splitlines()]
            if any(row.get('rank') != rank for row in rows) or rows[0].get('event') != 'topology_verified':
                return False
            if fault in ('fetch15', 'fetch15d'):
                completed = [(r.get('variant'), r.get('step_label')) for r in rows
                             if r.get('event') == 'update_complete']
                expected = ([(v, i) for v in ('A', 'A_prime', 'B', 'C') for i in range(10, 16)]
                            if fault == 'fetch15d' else [])
                expected_events = (['topology_verified'] + ['update_complete'] * len(expected)
                                   + ['injected_fetch_rejected', 'finished'])
                if completed != expected or [r.get('event') for r in rows] != expected_events:
                    return False
            else:
                pairs = [(r.get('variant'), r.get('step_label')) for r in rows if r.get('event') == 'update_complete']
                if pairs != [(v, i) for v in ('A', 'A_prime', 'B', 'C', 'D') for i in range(10, 16)]:
                    return False
                if rows[-1].get('event') != 'finished':
                    return False
        if node == 0:
            rows = (out / 'world16-summary.jsonl').read_text().splitlines()
            if len(rows) != 1:
                return False
            result = json.loads(rows[0])
            expected_status = 'EXPECTED_REJECTION' if fault in ('fetch15', 'fetch15d') else 'PASS'
            if (result.get('status') != expected_status or result.get('world_size') != 16
                    or result.get('mode') != mode or result.get('fault', 'none') != fault
                    or result.get('training_authorized') is not False
                    or result.get('mfu') is not None):
                return False
            if fault == 'none':
                for variant in ('A', 'A_prime', 'B', 'C', 'D'):
                    items = result['variants'][variant]
                    positions = {'A': 131072, 'A_prime': 131072, 'B': 98304, 'C': 98304, 'D': 98304}[variant]
                    if ([x['step_label'] for x in items] != list(range(10, 16))
                            or any(x['physical_positions'] != positions or len(x['global_qsa']) != 13 for x in items)):
                        return False
                    if mode == 'real' and sum(x['global_occurrences'] for x in items) != 660:
                        return False
                    if mode == 'real' and (sum(x['global_valid_positions'] for x in items) != 535676
                                           or sum(x['global_vision_positions'] for x in items) != 160600):
                        return False
                fields = ('global_ce', 'global_mtp', 'global_qsa', 'global_occurrences',
                          'global_valid_positions', 'global_vision_positions')
                reference = result['variants']['A']
                for variant in ('A_prime', 'B', 'C', 'D'):
                    if any(any(left[k] != right[k] for k in fields)
                           for left, right in zip(reference, result['variants'][variant], strict=True)):
                        return False
        return True
    except (OSError, ValueError, IndexError, KeyError, TypeError):
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--node', type=int, choices=(0, 1), required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mode', choices=('synthetic', 'real'), required=True)
    parser.add_argument('--fault', choices=('none', 'fetch15', 'fetch15d'), default='none')
    parser.add_argument('--timeout', type=int, default=1800)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535 or not 120 <= args.timeout <= 3600:
        raise ValueError('invalid bounded limits')
    if not args.out.is_absolute() or args.out.parent != Path('/tmp') or args.out.exists():
        raise ValueError('new immediate /tmp directory required')
    if os.uname().nodename != (MASTER if args.node == 0 else WORKER):
        raise ValueError('node identity mismatch')
    support = RUNS / 'weighted-world16-profile.20261230'
    supervisor_before = supervisor_digest(support)
    sys.path.insert(0, str(support))
    import subreaper_guard as subreaper
    spec = importlib.util.spec_from_file_location('stage4_resource_guard', support / 'world16_supervisor.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    resource = module.ResourceGuard()
    resource.sample(force=True)
    args.out.mkdir(mode=0o700)
    snapshot = args.out / 'snapshot'
    (snapshot / 'src').mkdir(parents=True)
    (snapshot / 'tools').mkdir()
    (args.out / 'hf').mkdir(mode=0o700)
    (args.out / 'tmp').mkdir(mode=0o700)
    plan = None
    stop = threading.Event()
    prep_fault = []
    def prep_interrupt(_signum, _frame):
        raise InterruptedError('supervisor preparation interrupted')
    old_term = signal.signal(signal.SIGTERM, prep_interrupt)
    def monitor_preparation():
        while not stop.wait(1):
            try:
                resource.sample()
            except Exception:
                prep_fault.append('resource_guard')
                os.kill(os.getpid(), signal.SIGTERM)
                return
    monitor = threading.Thread(target=monitor_preparation, daemon=True)
    monitor.start()
    phase = 'source_verification'
    try:
        source_before = tree_digest(ROOT)
        audited_count = verify_strict_sources(ROOT)
        framework_before = framework_digest()
        if framework_before != FRAMEWORK_SHA:
            raise RuntimeError('framework identity mismatch')
        shutil.copytree(ROOT / 'src/qwen_sft', snapshot / 'src/qwen_sft',
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        shutil.copytree(ROOT / 'configs', snapshot / 'configs')
        for name in TOOLS:
            shutil.copy2(ROOT / 'tools' / name, snapshot / 'tools' / name)
        if tree_digest(snapshot) != source_before or tree_digest(ROOT) != source_before:
            raise RuntimeError('source changed during snapshot')
        resource.sample(force=True)
        if args.mode == 'real':
            phase = 'private_plan'
            sys.path[:0] = [str(snapshot), str(snapshot / 'src')]
            from tools.flash_next_stage4_private_plan import write_private
            from tools.flash_next_stage4_private_replay import _rebuild_against_archive
            trace = RUNS / 'flash-next-180b-local-nosave-60.5eotsg54/independent-collection'
            redacted = RUNS / 'omp8-60step-redacted-20261230.96829a268fc3.tar.gz'
            plans, summary = _rebuild_against_archive(trace, redacted, ARCHIVE_SHA)
            plan = write_private(plans, summary)
            del plans, summary
        stop.set()
        monitor.join(timeout=10)
        signal.signal(signal.SIGTERM, old_term)
        if monitor.is_alive() or prep_fault:
            raise RuntimeError('preparation resource monitor failed')
        resource.sample(force=True)
        env = subreaper.clean_env(os.environ, snapshot)
        env.update({'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                    'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1', 'TOKENIZERS_PARALLELISM': 'false',
                    'HF_HOME': str(args.out / 'hf'), 'TMPDIR': str(args.out / 'tmp'),
                    'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                    'PYTHONPATH': str(snapshot / 'src') + ':' + str(snapshot) + ':' + str(FRAMEWORK.parent),
                    'STAGE4_PROBE_MODE': args.mode, 'STAGE4_INJECT': args.fault,
                    'STAGE4_OUTPUT': str(args.out), 'STAGE4_SNAPSHOT': str(snapshot),
                    'STAGE4_SNAPSHOT_SHA': source_before, 'STAGE4_FRAMEWORK_SHA': framework_before,
                    'STAGE4_SUPERVISOR_SHA': supervisor_before,
                    'STAGE4_MASTER': MASTER, 'STAGE4_WORKER': WORKER,
                    'STAGE4_PRIVATE_PLAN': str(plan) if plan is not None else '',
                    'STAGE4_TRACE_ROOT': str(RUNS / 'flash-next-180b-local-nosave-60.5eotsg54/independent-collection'),
                    'STAGE4_REDACTED_ARCHIVE': str(RUNS / 'omp8-60step-redacted-20261230.96829a268fc3.tar.gz'),
                    'STAGE4_ARCHIVE_SHA': ARCHIVE_SHA})
        command = [PYTHON, '-m', 'torch.distributed.run', '--nnodes=2', '--nproc-per-node=8',
                   '--max-restarts=0', f'--node-rank={args.node}', f'--master-addr={MASTER}',
                   f'--master-port={args.port}', str(snapshot / 'tools/flash_next_stage4_world16_probe.py')]
        phase = 'subreaper'
        code, cleanup = subreaper._run_subreaped(command, env, args.out / 'private.log', args.timeout,
                                                healthcheck=resource.sample)
        try:
            resource.sample(force=True)
            health_ok = True
        except Exception:
            health_ok = False
        evidence_ok = evidence_valid(args.out, args.node, args.mode, args.fault) if code == 0 else False
        snapshot_unchanged = tree_digest(snapshot) == source_before
        framework_unchanged = framework_digest() == framework_before
        supervisor_unchanged = supervisor_digest(support) == supervisor_before
        valid = (code == 0 and cleanup['tree_empty_echild'] and health_ok and evidence_ok
                 and snapshot_unchanged and framework_unchanged and supervisor_unchanged)
        result = {'status': 'PASS' if valid else 'INCOMPLETE', 'node': args.node, 'mode': args.mode,
                  'fault': args.fault, 'exit_code': code, 'cleanup': cleanup, 'health_ok': health_ok,
                  'evidence_ok': evidence_ok, 'source_sha256': source_before,
                  'snapshot_unchanged': snapshot_unchanged, 'framework_unchanged': framework_unchanged,
                  'supervisor_sha256': supervisor_before, 'supervisor_unchanged': supervisor_unchanged,
                  'framework_sha256': framework_before, 'audited_source_files': audited_count,
                  'resource_samples': resource.samples, 'resource_failure': resource.failure,
                  'scope': 'CPU-only data transaction, not training/checkpoint/MFU'}
        with (args.out / 'supervisor.json').open('x') as stream:
            json.dump(result, stream, sort_keys=True)
            stream.write('\n')
        print(json.dumps({'status': result['status'], 'node': args.node, 'mode': args.mode,
                          'fault': args.fault, 'exit_code': code, 'health_ok': health_ok,
                          'tree_empty_echild': cleanup['tree_empty_echild']}), flush=True)
        return 0 if valid else 1
    except BaseException as exc:
        try:
            with (args.out / 'supervisor-error.json').open('x') as stream:
                json.dump({'status': 'INCOMPLETE', 'phase': phase, 'error_type': type(exc).__name__,
                           'resource_failure': resource.failure}, stream, sort_keys=True)
                stream.write('\n')
        except OSError:
            pass
        raise
    finally:
        stop.set()
        monitor.join(timeout=10)
        signal.signal(signal.SIGTERM, old_term)
        if plan is not None:
            shutil.rmtree(plan)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({'status': 'INCOMPLETE', 'error_type': type(exc).__name__}), flush=True)
        raise SystemExit(1) from None
