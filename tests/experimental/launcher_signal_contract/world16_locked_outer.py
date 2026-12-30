"""Additional ECHILD-bounded locks around the original c90104 supervisor."""
import hashlib
import os
from pathlib import Path
import shutil
import sys
from precast_bundle_integrity import verify


def main():
    if len(sys.argv) != 4: raise ValueError('expected bundle, bundle SHA and node')
    if sys.executable != '/usr/bin/python3': raise ValueError('use pinned system control Python')
    bundle, digest, node = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    if (not bundle.is_absolute() or bundle.resolve(strict=True) != bundle
            or not bundle.is_relative_to('/tmp') or node not in ('0', '1')):
        raise ValueError('invalid bundle or node')
    if any(k.startswith(('GUARD_TEST_', 'OUTER_TEST_', 'QWEN_BARRIER_TEST_'))
           or k == 'GUARD_ENABLE_TEST_INJECTION' for k in os.environ):
        raise ValueError('inherited injection variables forbidden')
    verify(bundle, digest)
    attempt = Path('/tmp/flash-ga4-omp16-c90104')
    out = Path(f'/tmp/flash-ga4-omp16-c90104-extra-node{node}')
    if out.exists(): raise ValueError('unique output already exists')
    if (attempt/f'launcher-supervisor-result-node{node}.json').exists():
        raise ValueError('attempt already has an inner supervisor result')
    out.mkdir(mode=0o700)
    outer=out/'outer'; outer.mkdir(mode=0o700)
    sup=bundle/'tools/experimental/diagnostic_supervision'
    src=bundle/'tests/experimental/launcher_signal_contract'
    shutil.copyfile(sup/'outer_signal_observer.py',outer/'outer_signal_observer.py')
    shutil.copyfile(src/'world16_outer_supervisor.py',outer/'launcher_signal_supervisor.py')
    shutil.copyfile(src/'world16_inner_release_gate.py',outer/'world16_inner_release_gate.py')
    shutil.copyfile(src/'world16_extra_locks.py',outer/'preheld_gpu_locks.py')
    proxy=attempt/'run/signal_trace_proxy'
    digest_proxy='3123b7f38b7bd5d9b5f01adb1b483883e7265fb953a1c96f0f6b4ff775bafa2a'
    if hashlib.sha256(proxy.read_bytes()).hexdigest() != digest_proxy:
        raise ValueError('attempt tracer binary differs from audited build')
    os.environ['QWEN_FLASH_SSH_PEER_OBSERVE']='0'
    sys.path.insert(0,str(outer))
    from launcher_signal_supervisor import supervise
    return supervise(base=out,node=int(node),proxy=proxy,proxy_sha256=digest_proxy,
                     command=[sys.executable,str(src/'world16_locked_exec.py'),str(bundle),digest,str(attempt),node,str(out)],
                     lock_root=Path('/tmp'),devices=tuple(range(8)),expected_parent=os.getppid())


if __name__ == '__main__': raise SystemExit(main())
