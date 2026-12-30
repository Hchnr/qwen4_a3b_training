#!/usr/bin/env python3
"""Create a new node-local 4K diagnostic bundle without launching anything.

Template supplies existing peer/resource sidecars only; no token, admission,
output or proof is copied. The source snapshot additionally binds real CPU data
probes to the exact training source/config tree.
"""
import argparse
import hashlib
import shutil
from pathlib import Path


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def copy_selected(src, dst, subdir, suffixes):
    for path in sorted((src / subdir).rglob('*')):
        if path.is_file() and not path.is_symlink() and path.suffix in suffixes:
            out = dst / path.relative_to(src)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, out)


def manifest(root):
    files = sorted(p for p in root.rglob('*') if p.is_file() and not p.is_symlink() and p.name != 'source.sha256')
    result = root / 'source.sha256'
    with result.open('x') as out:
        for path in files:
            out.write(f'{digest(path)}  {path.relative_to(root)}\n')
    return digest(result)


def prepare(repo, template, output):
    output.mkdir(mode=0o700)
    run, source = output / 'run', output / 'audit/source'
    run.mkdir()
    source.mkdir(parents=True)
    for target in (run, source):
        copy_selected(repo, target, 'configs', {'.toml'})
        copy_selected(repo, target, 'src/qwen_sft', {'.py'})
        copy_selected(repo, target, 'tools/flash_native4k', {'.py', '.sh'})
    for filename in ('peer_watch.py', 'progress_watch.py', 'ga_admission.py'):
        shutil.copyfile(template / filename, run / filename)
    copy_selected(template, run, 'monitor', {'.py'})
    tool = repo / 'tools/flash_native4k'
    for src, dst in (('train_node.sh', 'train_node.sh'), ('start_node.sh', 'start-node.sh'),
                     ('audit_node.sh', 'audit-node.sh'),
                     ('native4k_admission.py', 'native4k_admission.py'),
                     ('ga2_admission.py', 'ga2_admission.py'),
                     ('ga2_preflight_gate.py', 'ga2_preflight_gate.py'),
                     ('ga2_audit_node.sh', 'ga2-audit-node.sh'),
                     ('proof_check.py', 'proof-check.py')):
        shutil.copyfile(tool / src, run / dst)
    (run / 'tools').mkdir(exist_ok=True)
    for name in ('allocator_boundary.py', 'allocator_patch_pinned.py',
                 'flash_next_perf_probe.py', 'flash_next_headce_preflight.py',
                 'flash_next_teardown_guard.py', 'flash_next_teardown_supervisor.py',
                 'flash_next_overlap_gpu_observer.py', 'flash_next_terminal_evidence.py',
                 'flash_next_subreap_diagnostic.py', 'flash_next_diagnostic_subreaper.py',
                 'flash_next_preflight_admission.py', 'flash_next_ga2_window.py',
                 'flash_next_ga2_acceptance.py'):
        shutil.copyfile(tool / name, run / 'tools' / name)
    return {'run_source_manifest_sha256': manifest(run), 'audit_source_manifest_sha256': manifest(source),
            'run': str(run), 'audit_root': str(output / 'audit'),
            'resource_admission': 'NOT_CREATED', 'proof_preflight': 'NOT_RUN', 'gpu_launch': 'NOT_RUN'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--template', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    import json
    print(json.dumps(prepare(args.repo.resolve(strict=True), args.template.resolve(strict=True),
                             args.output.absolute()), sort_keys=True))


if __name__ == '__main__':
    main()
