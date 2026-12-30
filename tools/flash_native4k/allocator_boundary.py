"""Isolated first-order diagnostic: observe or reclaim before token all-reduce.

Never installed into the training tree. Both enabled arms synchronize the
whole local device on both sides of the unchanged collective, so comparison
isolates empty_cache while explicitly measuring a synchronization-heavy regime.
"""
import json
import os
import time
from pathlib import Path


class Boundary:
    def __init__(self, *, mode, rank, out, torch_api, diagnostic, local_output, no_save, ce_rows):
        if mode not in ('off', 'observe', 'reclaim'):
            raise ValueError('invalid allocator boundary mode')
        if type(rank) is not int or rank < 0:
            raise ValueError('invalid rank')
        if mode != 'off' and (diagnostic is not True or local_output is not True or no_save is not True or ce_rows != 64):
            raise ValueError('allocator boundary requires node-local no-save CE64 diagnostic')
        self.mode, self.torch, self.rank, self.steps = mode, torch_api, rank, 0
        self.log = None
        if mode != 'off':
            out = Path(out)
            if (not out.is_absolute() or not out.is_relative_to('/tmp') or out.is_symlink()
                    or not out.is_dir() or out.resolve() != out):
                raise ValueError('output must be an existing canonical node-local /tmp directory')
            path = out / f'boundary-rank-{rank:05d}.jsonl'
            self.log = path.open('x', encoding='utf-8')

    def snapshot(self):
        cuda = self.torch.cuda
        free, total = cuda.mem_get_info()
        stats = cuda.memory_stats()
        return {'device_free': int(free), 'device_total': int(total),
                'allocated': int(cuda.memory_allocated()), 'reserved': int(cuda.memory_reserved()),
                'active_bytes': int(stats.get('active_bytes.all.current', 0)),
                'inactive_split_bytes': int(stats.get('inactive_split_bytes.all.current', 0)),
                'alloc_retries': int(stats.get('num_alloc_retries', 0)),
                'ooms': int(stats.get('num_ooms', 0))}

    def __call__(self, num_tokens, group, pg_collection=None):
        if self.mode == 'off':
            return self.torch.distributed.all_reduce(num_tokens, group=group)
        cuda, dist = self.torch.cuda, self.torch.distributed
        self.steps += 1
        record = {'rank': self.rank, 'step': self.steps, 'mode': self.mode,
                  'group_is_dense_dp_cp': (group is getattr(pg_collection, 'dp_cp', None)) if pg_collection is not None else None}
        start = time.perf_counter_ns()
        try:
            cuda.synchronize()
            record['sync_before_ns'] = time.perf_counter_ns() - start
            record['before'] = self.snapshot()
            start_cache = time.perf_counter_ns()
            if self.mode == 'reclaim':
                cuda.empty_cache()
            record['cache_call_ns'] = time.perf_counter_ns() - start_cache
            record['after_cache'] = self.snapshot()
            start_reduce = time.perf_counter_ns()
            result = dist.all_reduce(num_tokens, group=group)
            cuda.synchronize()
            record['reduce_and_sync_ns'] = time.perf_counter_ns() - start_reduce
            record['after_collective'] = self.snapshot()
            record['status'] = 'PASS'
            return result
        except BaseException as exc:
            record.update(status='FAIL', error_type=type(exc).__name__)
            raise
        finally:
            record['total_ns'] = time.perf_counter_ns() - start
            self.log.write(json.dumps(record, sort_keys=True, allow_nan=False) + '\n')
            self.log.flush()

    def close(self):
        if self.log is not None:
            self.log.close()
