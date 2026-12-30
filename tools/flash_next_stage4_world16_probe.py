"""Research-only WORLD16/Gloo fixed-data replay. Never prints private records."""
from __future__ import annotations

from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from datetime import timedelta
import gc
import json
import os
from pathlib import Path
import socket
import sys
from unittest.mock import patch

import torch
import torch.distributed as dist


def _all_ok(value):
    vote = torch.tensor([int(not value)], dtype=torch.int64)
    dist.all_reduce(vote)
    if vote.item():
        raise RuntimeError('collective audit failed')


def _ids(plan):
    result = []
    for pack in plan:
        for occurrence in pack:
            fields = tuple(occurrence.get(k) for k in ('origin_rank', 'pack_slot', 'sample_slot'))
            if any(type(x) is not int or x < 0 for x in fields):
                raise ValueError('private plan identity invalid')
            result.append(fields)
    return tuple(result)


def _write(path, row):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC, 0o600)
    with os.fdopen(fd, 'a') as stream:
        stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
        stream.flush()


class _SyntheticReader:
    def __init__(self, rank, variant):
        self.rank, self.variant = rank, variant

    def read_step(self, step):
        docs = [{'origin_rank': self.rank, 'pack_slot': step * 10 + i, 'sample_slot': 0,
                 'sample': {'id': i, 'step': step}} for i in range(6)]
        cuts = {'A': (2, 4, 5), 'A_prime': (2, 4, 5), 'B': (2, 4), 'C': (3,), 'D': ()}[self.variant]
        points = (0, *cuts, len(docs))
        return {'step': step, 'target_rank': self.rank, 'variant': self.variant,
                'training_authorized': False,
                'packs': [docs[a:b] for a, b in zip(points, points[1:])]}

    def close(self):
        pass


def _synthetic_fetch(occurrence):
    from qwen_sft.sft.collate import TokenBatch
    from qwen_sft.sft.conversation import SequenceLengths
    n = occurrence['sample']['id']
    ids = torch.arange(n * 10 + 1, n * 10 + 7).reshape(1, 6)
    return TokenBatch(ids, ids + 1, torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.float32),
                      torch.full((1, 3), n, dtype=torch.float32), torch.tensor([[1, 2, 2]]),
                      SequenceLengths(2, 4, 1, 6))


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU-only mode required')
    mode = os.environ['STAGE4_PROBE_MODE']
    if mode not in ('synthetic', 'real'):
        raise ValueError('invalid mode')
    fault = os.environ.get('STAGE4_INJECT', 'none')
    if fault not in ('none', 'fetch15', 'fetch15d'):
        raise ValueError('invalid fault mode')
    output = Path(os.environ['STAGE4_OUTPUT'])
    snapshot = Path(os.environ['STAGE4_SNAPSHOT'])
    if not output.is_dir() or output.is_symlink() or not snapshot.is_dir():
        raise ValueError('private output or snapshot missing')
    torch.set_num_threads(1)
    dist.init_process_group('gloo', timeout=timedelta(seconds=300))
    rank, world = dist.get_rank(), dist.get_world_size()
    try:
        if world != 16:
            raise ValueError('WORLD16 required')
        expected_hosts = [os.environ['STAGE4_MASTER']] * 8 + [os.environ['STAGE4_WORKER']] * 8
        identities = [None] * world
        dist.all_gather_object(identities, (rank, socket.gethostname(), os.environ['STAGE4_SNAPSHOT_SHA'],
                                            os.environ['STAGE4_FRAMEWORK_SHA'], os.environ['STAGE4_SUPERVISOR_SHA']))
        _all_ok(all(item[0] == i and item[1] == expected_hosts[i]
                    and item[2:] == identities[0][2:] for i, item in enumerate(identities)))
        progress = output / f'progress-{rank:02d}.jsonl'
        _write(progress, {'event': 'topology_verified', 'rank': rank})
        from qwen_sft.megatron.flash_next.update_batch import LossCounts
        from tools.flash_next_stage4_no_save_replay import NoSaveReplayLoader, NoSaveReplaySession
        from tools.flash_next_stage4_real_data_audit import check_pack, _readonly_metadata
        if mode == 'real':
            from qwen_sft.config import load_run_settings
            from qwen_sft.data import windows
            from qwen_sft.data.action58 import LoaderRuntime, build_action58_loader
            config = snapshot / 'configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_ga4_diagnostic.toml'
            settings = load_run_settings(config)
            if (settings.data.mode != 'fixed' or settings.sft.sequence_length != 2048
                    or settings.gradient_accumulation(16) != 4 or not settings.sft.packing
                    or settings.data.physical_workers or settings.data.prefetch_limit):
                raise ValueError('fixed 2K GA4 configuration mismatch')
            configs = [None] * world
            dist.all_gather_object(configs, settings.fingerprint)
            _all_ok(len(set(configs)) == 1)
        baseline_nodes, baseline_orders, baseline_counts, baseline_geometry = {}, {}, {}, {}
        summary = {}
        for variant in ('A', 'A_prime', 'B', 'C', 'D'):
            runtime = None
            if mode == 'real':
                runtime = LoaderRuntime()
                with patch.object(windows, 'load_episode_metadata', side_effect=_readonly_metadata):
                    base_loader = build_action58_loader(settings, runtime, dp_group=dist.group.WORLD)
                loader = NoSaveReplayLoader.from_private_sources(
                    directory=os.environ['STAGE4_PRIVATE_PLAN'],
                    trace_root=os.environ['STAGE4_TRACE_ROOT'],
                    redacted_archive=os.environ['STAGE4_REDACTED_ARCHIVE'],
                    archive_sha256=os.environ['STAGE4_ARCHIVE_SHA'], rank=rank, variant=variant,
                    base_loader=base_loader, base_runtime=runtime, precompute_mrope=True)
            else:
                loader = NoSaveReplayLoader(_SyntheticReader(rank, variant), rank=rank, dp_size=world,
                            variant=variant, fetch=_synthetic_fetch,
                            collate=lambda batches, physical: check_pack(batches, physical, precompute_mrope=False))
            session = NoSaveReplaySession(loader, dp_group=dist.group.WORLD)
            try:
                session.check_no_save_start(0, no_save=True)
                fault_variant = 'D' if fault == 'fetch15d' else 'A'
                if fault in ('fetch15', 'fetch15d') and rank == 15 and variant == fault_variant:
                    def fail_fetch(_occurrence):
                        raise RuntimeError('injected fetch failure')
                    loader._fetch = fail_fetch
                rows = []
                for step in range(6):
                    try:
                        counts = session.begin_update()
                    except RuntimeError:
                        if fault not in ('fetch15', 'fetch15d') or variant != fault_variant or step != 0:
                            raise
                        _all_ok(session._closed and loader.iteration == 0 and not loader.pending)
                        _write(progress, {'event': 'injected_fetch_rejected', 'rank': rank})
                        dist.barrier()
                        if rank == 0:
                            _write(output / 'world16-summary.jsonl', {'status': 'EXPECTED_REJECTION',
                                   'mode': mode, 'fault': fault, 'world_size': world,
                                   'training_authorized': False, 'mfu': None})
                        dist.barrier()
                        _write(progress, {'event': 'finished', 'rank': rank})
                        return
                    if not isinstance(counts, LossCounts) or len(counts.qsa) != 13:
                        raise ValueError('denominator geometry mismatch')
                    identities = _ids(loader._plan)
                    all_ids = [None] * world
                    dist.all_gather_object(all_ids, identities)
                    node_counters = tuple(Counter(x for r in range(start, start + 8) for x in all_ids[r])
                                          for start in (0, 8))
                    if variant == 'A':
                        baseline_nodes[step], baseline_counts[step] = node_counters, counts
                    else:
                        _all_ok(node_counters == baseline_nodes[step] and counts == baseline_counts[step])
                        if variant == 'A_prime':
                            baseline_orders[step] = identities
                        else:
                            _all_ok(identities == baseline_orders[step])
                    if len(session.buffer.batches) != loader.grad_accumulation:
                        raise ValueError('accumulation mismatch')
                    batches = [next(session) for _ in range(loader.grad_accumulation)]
                    if any(batch.input_ids.shape != (1, loader.physical) for batch in batches):
                        raise ValueError('physical batch mismatch')
                    geometry = torch.tensor([sum(batch.lengths.physical for batch in batches),
                                             sum(batch.lengths.image for batch in batches)], dtype=torch.int64)
                    dist.all_reduce(geometry)
                    global_geometry = tuple(int(x) for x in geometry.tolist())
                    if variant == 'A':
                        baseline_geometry[step] = global_geometry
                    else:
                        _all_ok(global_geometry == baseline_geometry[step])
                    session.commit(optimizer_succeeded=True)  # no optimizer exists in this CPU-only probe
                    rows.append({'step_label': step + 10, 'global_ce': counts.ce, 'global_mtp': counts.mtp,
                                 'global_qsa': list(counts.qsa),
                                 'global_occurrences': sum(len(x) for x in all_ids),
                                 'global_valid_positions': global_geometry[0],
                                 'global_vision_positions': global_geometry[1],
                                 'physical_positions': world * loader.grad_accumulation * loader.physical})
                    _write(progress, {'event': 'update_complete', 'rank': rank,
                                      'variant': variant, 'step_label': step + 10})
                _all_ok(loader.iteration == 6 and not loader.pending)
                summary[variant] = rows
            finally:
                session.close()
                del session, loader, runtime
                gc.collect()
        all_rows = [None] * world
        dist.all_gather_object(all_rows, summary)
        _all_ok(all(row == all_rows[0] for row in all_rows))
        if rank == 0:
            _write(output / 'world16-summary.jsonl', {'status': 'PASS', 'mode': mode,
                   'world_size': world, 'variants': summary,
                   'training_authorized': False, 'mfu': None})
        dist.barrier()
        _write(progress, {'event': 'finished', 'rank': rank})
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    stdout = sys.stdout
    try:
        with open(os.devnull, 'w') as quiet, redirect_stdout(quiet), redirect_stderr(quiet):
            main()
    except BaseException as exc:
        print(json.dumps({'status': 'INCOMPLETE', 'rank': os.environ.get('RANK'),
                          'error_type': type(exc).__name__}), file=stdout, flush=True)
        raise SystemExit(1) from None
