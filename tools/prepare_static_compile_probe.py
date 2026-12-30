#!/usr/bin/env python3
"""Build a pinned, node-local 2-GPU diagnostic bundle without launching GPUs."""
import argparse
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile


GUARD_SHA = {
    'dual_guard.py': '918e6f92a3f307d03cbf3c102a0db949f5f1c389d3d1eab21c0ba8be8f7db414',
    'exec_shell.py': '5ee056141352af61fe2ed28bc77d182af388b2a761bfe507a8c7514bca466018',
    'node_monitor.py': 'a4aab9bca8da1d41a0954423f177b9f0418b2ee9c315d53ae0becead510d14cb',
    'outer_reaper.py': '4d941a84129f4e3f2021bd9e9c7d683db125deb677fa83a251224c9ea027285e',
    'start.sh': '85d2d15e845259438e4564e30620cdf3ec1cc4a68714d2aa9b94c2468763c894',
    'verify_sources.py': 'c07f021b6f4a00421ac5c0d9113a04221dea48bb635c4b855f5670d30f3c0197',
}
OLD_PROBE = '39d70891888d28e6cb1707177924388ea98c76b8ecb24343bf8e6698afcfbe4c'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare(repo, reference, output, commit, *, kind='model'):
    repo, reference = Path(repo).resolve(strict=True), Path(reference).resolve(strict=True)
    output = Path(output)
    if not output.is_absolute() or not output.parent.resolve(strict=True).is_relative_to(Path('/tmp')):
        raise ValueError('bundle must be a fresh path under node-local /tmp')
    if not re.fullmatch('[0-9a-f]{40}', commit):
        raise ValueError('a full immutable commit id is required')
    if kind not in ('model', 'stream', 'capture'):
        raise ValueError('unknown probe kind')
    actual = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', f'{commit}^{{commit}}'], text=True).strip()
    if actual != commit:
        raise ValueError('commit identity mismatch')
    for name, expected in GUARD_SHA.items():
        path = reference / name
        if path.is_symlink() or not path.is_file() or digest(path) != expected:
            raise ValueError(f'pinned guard mismatch: {name}')
    os.mkdir(output, mode=0o700)
    paths = ['src/qwen_sft', 'tests/experimental/flash_static_compile_mfsdp_2k.py',
             'tests/experimental/flash_static_compile_stream_cuda.py',
             'tests/experimental/flash_static_compile_gate.py',
             'tests/experimental/flash_static_compile_moe_boundary.py',
             'tests/experimental/flash_static_compile_capture.py',
             'tests/experimental/flash_static_compile_capture_gate.py',
             'tests/experimental/flash_qsa_dtype_observer.py',
             'tests/experimental/flash_qsa_dtype_compare.py',
             'tests/experimental/flash_qsa_teacher_compare_2k.py',
             'tests/experimental/run_flash_static_compile_mfsdp_2k.sh',
             'tests/experimental/FLASH_NEXT_STATIC_MFSDP_GATE.md']
    try:
        archive = subprocess.check_output(['git', '-C', str(repo), 'archive', '--format=tar', commit, *paths])
        with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
            stream.extractall(output, filter='data')
        if any(item.is_symlink() for item in output.rglob('*')):
            raise ValueError('source symlinks are forbidden')
        tests = output / 'tests' / 'experimental'
        probes = {'model': 'flash_static_compile_mfsdp_2k.py', 'stream': 'flash_static_compile_stream_cuda.py',
                  'capture': 'flash_static_compile_mfsdp_2k.py'}
        shutil.move(tests / probes[kind], output / 'probe.py')
        (tests / probes['model' if kind == 'stream' else 'stream']).unlink()
        for name in ('flash_static_compile_gate.py', 'flash_static_compile_moe_boundary.py',
                     'flash_static_compile_capture.py', 'flash_static_compile_capture_gate.py', 'flash_qsa_dtype_observer.py',
                     'flash_qsa_dtype_compare.py', 'flash_qsa_teacher_compare_2k.py'):
            shutil.move(tests / name, output / 'src' / name)
        shutil.move(tests / 'run_flash_static_compile_mfsdp_2k.sh', output / 'runner.sh')
        shutil.move(tests / 'FLASH_NEXT_STATIC_MFSDP_GATE.md', output / 'plan.md')
        (output / 'kind.txt').write_text(kind + '\n')
        (output / 'tests' / 'experimental').rmdir()
        (output / 'tests').rmdir()
        (output / 'guard').mkdir(mode=0o700)
        for name in GUARD_SHA:
            shutil.copyfile(reference / name, output / 'guard' / name)
        verifier = output / 'guard' / 'verify_sources.py'
        text = verifier.read_text()
        anchor = f"PROBE_SHA = '{OLD_PROBE}'"
        if text.count(anchor) != 1:
            raise ValueError('guard probe identity anchor mismatch')
        verifier.write_text(text.replace(anchor, f"PROBE_SHA = '{digest(output / 'probe.py')}'", 1))
        files = sorted(item for item in output.rglob('*') if item.is_file())
        lines = [f'{digest(item)}  {item.relative_to(output).as_posix()}\n' for item in files]
        (output / 'source.sha256').write_text(''.join(lines))
        return {'commit': commit, 'kind': kind, 'files': len(lines), 'manifest_sha256': digest(output / 'source.sha256'),
                'probe_sha256': digest(output / 'probe.py')}
    except BaseException:
        # Output was created exclusively by this call and contains only copied,
        # non-user source. Remove it on failed construction rather than leave
        # a partially trusted bundle.
        shutil.rmtree(output)
        raise


def main():
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--guard-reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--kind', choices=('model', 'stream', 'capture'), default='model')
    args = parser.parse_args()
    print(json.dumps(prepare(args.repo, args.guard_reference, args.output, args.commit, kind=args.kind), indent=2))


if __name__ == '__main__':
    main()
