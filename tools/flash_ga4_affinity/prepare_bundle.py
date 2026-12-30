#!/usr/bin/env python3
"""Copy the audited OMP8 source and only the reviewed diagnostic affinity delta."""
import argparse
import hashlib
from pathlib import Path
import shutil

BASE_MANIFEST_SHA = 'a4e958a29bf41a7e89fefd989fe75d7ffcc911ea62b21c469288be334bebd8f7'
REPLACEMENTS = {
    'src/qwen_sft/train.py': '795162e95bb00eb0e2a2e93441f6d9f844389ba06636dd9807e49c7b1972b82c',
    'src/qwen_sft/megatron/flash_next/bucketed_cpu_adamw.py': '276e5c234aa8093eed6a2454583899b6c3cd848dafb51938f8d848703b32f885',
    'src/qwen_sft/megatron/flash_next/diagnostic_affinity.py': '76c3e529a7362124af87edb281a30f1dc78cd1c8b4f2d9e3b5dca9d35cdef2bd',
}
NEW_SOURCE = 'src/qwen_sft/megatron/flash_next/diagnostic_affinity.py'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    baseline, repo = args.baseline.resolve(strict=True), args.repo.resolve(strict=True)
    manifest = baseline / 'source.sha256'
    if manifest.is_symlink() or sha(manifest) != BASE_MANIFEST_SHA:
        raise ValueError('OMP8 baseline source manifest mismatch')
    entries = {}
    for line in manifest.read_text().splitlines():
        digest, sep, name = line.partition('  ')
        path = Path(name)
        if (not sep or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest)
                or path.is_absolute() or '..' in path.parts or name in entries):
            raise ValueError('unsafe source manifest')
        source = baseline / path
        if source.is_symlink() or not source.is_file() or sha(source) != digest:
            raise ValueError('baseline file mismatch: ' + name)
        entries[name] = digest
    for name, digest in REPLACEMENTS.items():
        source = repo / name
        if source.is_symlink() or not source.is_file() or sha(source) != digest:
            raise ValueError('candidate file mismatch: ' + name)
        if (name in entries) == (name == NEW_SOURCE):
            raise ValueError('unexpected old or new source: ' + name)
        entries[name] = digest
    args.output.mkdir(mode=0o700, parents=False, exist_ok=False)
    for name, digest in sorted(entries.items()):
        source = (repo if name in REPLACEMENTS else baseline) / name
        target = args.output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if sha(target) != digest:
            raise ValueError('copy mismatch: ' + name)
    (args.output / 'source.sha256').write_text(''.join(f'{h}  {n}\n' for n, h in sorted(entries.items())))
    print('PASS: pinned OMP8 baseline and affinity delta', sha(args.output / 'source.sha256'))


if __name__ == '__main__':
    main()
