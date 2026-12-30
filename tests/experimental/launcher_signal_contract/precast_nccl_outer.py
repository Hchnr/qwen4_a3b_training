"""Own extra cooperative locks until ECHILD while running the NCCL contract."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from precast_bundle_integrity import verify


def main():
    if len(sys.argv) != 4:
        raise ValueError('expected immutable bundle, new node-local output and manifest SHA')
    bundle, out = map(Path, sys.argv[1:3]); expected=sys.argv[3]
    expected_python = '/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python'
    if sys.executable != expected_python:
        raise ValueError('use pinned training venv')
    if (not out.is_absolute() or not out.is_relative_to('/tmp') or out.exists()
            or out.parent.resolve(strict=True) != out.parent):
        raise ValueError('new canonical local output required')
    if not bundle.is_absolute() or bundle.resolve(strict=True) != bundle or not bundle.is_relative_to('/tmp'):
        raise ValueError('canonical node-local bundle required')
    if any(k.startswith(('GUARD_TEST_', 'OUTER_TEST_', 'QWEN_BARRIER_TEST_'))
           or k == 'GUARD_ENABLE_TEST_INJECTION' for k in os.environ):
        raise ValueError('inherited test injection variables forbidden')
    verify(bundle,expected)
    out.mkdir(mode=0o700)
    outer=out/'outer';outer.mkdir(mode=0o700)
    sup=bundle/'tools/experimental/diagnostic_supervision'
    src=bundle/'tests/experimental/launcher_signal_contract'
    shutil.copyfile(sup/'outer_signal_observer.py',outer/'outer_signal_observer.py')
    shutil.copyfile(src/'world16_outer_supervisor.py',outer/'launcher_signal_supervisor.py')
    shutil.copyfile(src/'world16_inner_release_gate.py',outer/'world16_inner_release_gate.py')
    shutil.copyfile(src/'world16_extra_locks.py',outer/'preheld_gpu_locks.py')
    binary=outer/'signal_trace_proxy'
    subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror','-O2',
                    str(sup/'signal_trace_proxy.c'),'-o',str(binary)],check=True,timeout=30)
    digest=hashlib.sha256(binary.read_bytes()).hexdigest()
    if digest != '3123b7f38b7bd5d9b5f01adb1b483883e7265fb953a1c96f0f6b4ff775bafa2a':
        raise ValueError('tracer binary differs from audited build')
    os.environ['QWEN_FLASH_SSH_PEER_OBSERVE']='0'
    sys.path.insert(0,str(outer))
    from launcher_signal_supervisor import supervise
    return supervise(base=out,node=0,proxy=binary,proxy_sha256=digest,
                     command=[sys.executable,str(src/'precast_nccl_sequence.py'),str(bundle),str(out),expected],
                     lock_root=Path('/tmp'),devices=(2,3),expected_parent=os.getppid())


if __name__ == '__main__': raise SystemExit(main())
