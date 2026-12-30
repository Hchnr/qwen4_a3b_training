"""Copy a verified GA4 diagnostic snapshot and select a rank-zero Nsight wrapper."""
import argparse
import hashlib
from pathlib import Path
import shutil


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare(source, target, wrapper, expected):
    source, target, wrapper = map(Path, (source, target, wrapper))
    if any(not p.is_absolute() for p in (source, target, wrapper)) or target.exists() or target.is_symlink():
        raise ValueError('absolute source and new target required')
    manifest = (source / 'source.sha256').read_bytes()
    if sha(manifest) != expected:
        raise ValueError('source manifest mismatch')
    entries = {}
    for line in manifest.decode().splitlines():
        digest, sep, name = line.partition('  ')
        rel = Path(name)
        if (not sep or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest)
                or rel.is_absolute() or '..' in rel.parts or name in entries):
            raise ValueError('unsafe source manifest')
        p = source / rel
        if p.is_symlink() or not p.is_file() or sha(p.read_bytes()) != digest:
            raise ValueError('source file mismatch')
        entries[name] = p.read_bytes()
    old = b'"$run/tools/flash_next_perf_probe.py" --config'
    new = b'"$run/tools/flash_next_nsys_rank_entry.py" --config'
    launcher = entries['train_node.sh']
    if launcher.count(old) != 1 or 'tools/flash_next_nsys_rank_entry.py' in entries:
        raise ValueError('unexpected launcher or wrapper')
    entries['train_node.sh'] = launcher.replace(old, new)
    entries['tools/flash_next_nsys_rank_entry.py'] = wrapper.read_bytes()
    target.mkdir(mode=0o700, parents=True)
    for name, data in entries.items():
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        if (source / name).exists():
            shutil.copymode(source / name, dest)
    output = ''.join(f'{sha(data)}  {name}\n' for name, data in sorted(entries.items())).encode()
    (target / 'source.sha256').write_bytes(output)
    (target / 'NSYS_PREPARED_ONLY').write_text('source_manifest_sha256=' + expected + '\n')
    return sha(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'target', 'wrapper', 'source-sha256'):
        p.add_argument('--' + name, required=True)
    a = p.parse_args()
    print('prepared_only manifest_sha256=' + prepare(a.source, a.target, a.wrapper, a.source_sha256))


if __name__ == '__main__':
    main()
