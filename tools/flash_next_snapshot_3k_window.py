"""Copy only completed rank records for a 3K measurement window.

Writes node-local output, with no sample data printed.  Original records are
never modified; a partial active line causes an explicit retry rather than
being treated as a missing/valid record.
"""
import argparse
import json
from pathlib import Path
import shutil


def snapshot(source, dest, ranks, first, last):
    source, dest = Path(source), Path(dest)
    if dest.exists() or not 1 <= first <= last <= 60:
        raise ValueError('fresh output and valid window required')
    dest.mkdir(mode=0o700)
    try:
        for kind in ('trace', 'router_metrics'):
            (dest / kind).mkdir()
            for rank in ranks:
                name = f'dp_rank_{rank:05d}.jsonl'
                selected = []
                for line in (source / kind / name).read_text().splitlines():
                    row = json.loads(line)
                    if first <= row.get('iteration', -1) <= last:
                        if row.get('rank') != rank: raise ValueError('rank mismatch')
                        selected.append(row)
                expected = (last-first+1) * (2 if kind == 'trace' else 1)
                if len(selected) != expected: raise ValueError('incomplete iteration window')
                (dest / kind / name).write_text(''.join(json.dumps(row)+'\n' for row in selected))
        for kind in ('flash_mfu_runtime', 'research_step_wallclock'):
            for step in range(first, last + 1):
                target = dest / kind / f'iter_{step:07d}'
                target.mkdir(parents=True)
                folder = source / kind / f'iter_{step:07d}'
                for rank in ranks:
                    suffix = '_*.json' if kind == 'flash_mfu_runtime' else '.json'
                    files = list(folder.glob(f'rank_{rank:05d}' + suffix))
                    if len(files) != 1: raise ValueError('rank audit incomplete')
                    json.loads(files[0].read_text())
                    shutil.copyfile(files[0], target / files[0].name)
    except Exception:
        shutil.rmtree(dest)
        raise
    return {'status': 'SNAPSHOT_COMPLETE', 'ranks': len(ranks), 'first': first, 'last': last}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', required=True); p.add_argument('--dest', required=True)
    p.add_argument('--rank-start', type=int, required=True); p.add_argument('--rank-end', type=int, required=True)
    p.add_argument('--first', type=int, required=True); p.add_argument('--last', type=int, required=True)
    a = p.parse_args()
    if not 0 <= a.rank_start < a.rank_end <= 16: raise ValueError('rank range rejected')
    print(json.dumps(snapshot(a.source, a.dest, range(a.rank_start, a.rank_end), a.first, a.last)))

if __name__ == '__main__': main()
