"""Read-only comparison of the archived CE64 and shortcut first-step evidence.

The failed run has no committed per-rank trace or phase profile. NVML samples
are device-wide ~2-second snapshots; timestamps align via host wall clocks,
which have not been independently synchronized. Outputs are descriptive and
must not be presented as allocator object sizes, causality or MFU.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(1024*1024), b''): h.update(data)
    return h.hexdigest()


def rows(path, start_ns, seconds):
    result = []
    for line in Path(path).read_bytes().splitlines():
        try: row = json.loads(line)
        except json.JSONDecodeError: continue  # Live copies may end in a partial line.
        wall = row.get('wall_time_ns')
        if isinstance(wall, int) and 0 <= (wall - start_ns) / 1e9 <= seconds:
            result.append(row)
    return result


def gpu_summary(path, start_ns, seconds):
    samples = [row for row in rows(path, start_ns, seconds)
               if isinstance(row.get('gpus'), list) and len(row['gpus']) == 8]
    maxima = []
    for index in range(8):
        values = [(entry['memory_used_mib'], (row['wall_time_ns']-start_ns)/1e9,
                   entry['memory_total_mib']) for row in samples for entry in row['gpus']
                  if entry.get('index') == index and isinstance(entry.get('memory_used_mib'), int)]
        if not values: raise ValueError(f'GPU {index} samples missing in {path}')
        peak, at, total = max(values)
        maxima.append({'index': index, 'sampled_max_mib': peak, 'total_mib': total,
                       'sampled_headroom_mib': total-peak, 'at_seconds_from_rank0_step_start': at})
    return {'window_seconds': seconds, 'complete_samples': len(samples), 'devices': maxima}


def memory_summary(path, start_ns, seconds):
    samples = rows(path, start_ns, seconds)
    if not samples: raise ValueError(f'memory samples missing in {path}')
    full = [r.get('cgroup_memory_pressure', {}).get('full', {}).get('avg10') for r in samples]
    full = [x for x in full if isinstance(x, (int,float))]
    return {'samples': len(samples),
            'max_current_bytes': max(r['cgroup_memory_current_bytes'] for r in samples),
            'max_anon_shmem_slab_bytes': max(r['anon_shmem_slab_bytes'] for r in samples),
            'minimum_host_available_bytes': min(r['host_mem_available_bytes'] for r in samples),
            'max_memory_full_psi_avg10': max(full) if full else None,
            'first_memory_events': samples[0]['cgroup_memory_events'],
            'last_memory_events': samples[-1]['cgroup_memory_events']}


def first_four_equal(base, candidate):
    ranks = []
    for rank in range(16):
        relative = Path(f'candidate/node{rank//8}/results/rank{rank:02d}.jsonl')
        a = [json.loads(line) for line in (base/relative).read_text().splitlines() if line]
        b = [json.loads(line) for line in (candidate/relative).read_text().splitlines() if line]
        if len(a) < 5 or len(b) < 5: raise ValueError('preflight audit incomplete')
        pack = b[1]['packs'][0]
        ranks.append({'rank': rank, 'four_updates_equal': a[1:5] == b[1:5],
                      'first_pack_valid_tokens': pack['valid_tokens'],
                      'first_pack_padding_tokens': pack['padding_tokens'],
                      'first_pack_image_patches': pack['image_patches'],
                      'first_pack_supervised_tokens': pack['ce'],
                      'first_pack_segment_lengths': pack['segment_lengths']})
    return ranks


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--baseline-root',type=Path,required=True)
    p.add_argument('--shortcut-node0',type=Path,required=True)
    p.add_argument('--shortcut-worker-control',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists(): raise ValueError('output already exists')
    base=datetime.fromisoformat('2026-12-30T05:46:57.471548+08:00').timestamp()*1e9
    candidate=datetime.fromisoformat('2026-12-30T06:35:56.484560+08:00').timestamp()*1e9
    cases=[('baseline_node0',a.baseline_root/'node0/control',base,120.894),
           ('baseline_node1',a.baseline_root/'node1/control',base,120.894),
           ('shortcut_node0',a.shortcut_node0/'control',candidate,57.632),
           ('shortcut_node1',a.shortcut_worker_control,candidate,57.632)]
    output={'status':'DESCRIPTIVE_ONLY', 'clock_note':'log timestamps CST UTC+08; cross-node clock not calibrated',
            'baseline_first_step_seconds':120.8924, 'shortcut_error_seconds_approx':57.632,
            'samples':{}, 'input_sha256':{}, 'preflight_ranks':first_four_equal(
                a.baseline_root/'node0/audit',a.shortcut_node0/'audit')}
    for name,root,start,interval in cases:
        gpu,memory=root/'gpu.jsonl',root/'memory.jsonl'
        output['samples'][name]={'gpu':gpu_summary(gpu,start,interval),
                                 'first_58s_memory':memory_summary(memory,start,min(58,interval))}
        for path in (gpu,memory):output['input_sha256'][str(path)]=digest(path)
    for audit in (a.baseline_root/'node0/audit', a.shortcut_node0/'audit'):
        for rank in range(16):
            path = audit/f'candidate/node{rank//8}/results/rank{rank:02d}.jsonl'
            output['input_sha256'][str(path)] = digest(path)
    output['limitations']=['no completed shortcut step or MFU', 'NVML device totals are sampled, not PyTorch allocator objects',
        'no failed-run per-rank phase, router histogram, optimizer event or pinned-memory record',
        'audited preflight input equality is not a committed runtime trace',
        'baseline completed training window has abnormal post-training exit']
    with a.output.open('x') as out:json.dump(output,out,sort_keys=True,indent=2);out.write('\n')
    print(json.dumps({'status':output['status'],'output':str(a.output),
                      'all_rank_first_four_preflight_equal':all(x['four_updates_equal'] for x in output['preflight_ranks'])}))


if __name__=='__main__':main()
