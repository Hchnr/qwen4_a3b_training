"""CPU/Gloo weighted Action58 cursor and denominator audit.

Run only on idle, explicitly allocated hosts from a pinned source/config snapshot.
Launch 16 ranks across both hosts with torchrun; see --help. No model is loaded,
no checkpoint is written, and output contains aggregate counts only. Existing
Action58 / HF caches may be read or updated by the loader. A timeout,
missing rank, or any failure means INCOMPLETE, never PASS. This is a small-prefix
input audit, not training/checkpoint recovery, gradient equivalence, or throughput.
"""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import timedelta
import hashlib
import io
import json
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist
import qwen_sft

from qwen_sft.config import load_run_settings
from qwen_sft.data.action58 import LoaderRuntime, build_action58_loader
from qwen_sft.megatron.flash_next.update_batch import UpdateBatchBuffer


def _tensor_hash(value):
    value = value.detach().cpu().contiguous()
    digest = hashlib.sha256(f'{value.dtype}/{tuple(value.shape)}\0'.encode())
    digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _signature(batch, pending):
    # Never return or print source keys, sample text, or user tensors.
    identity = tuple((item.candidate.source, item.key, item.candidate.epoch,
                      item.candidate.index, item.chunk)
                     for item in (pending.samples or (pending,)))
    fingerprint = hashlib.sha256(repr(identity).encode()).hexdigest()
    return (tuple(_tensor_hash(getattr(batch, name)) for name in
                  ('input_ids', 'labels', 'loss_mask', 'pixel_values', 'image_grid_thw')),
            tuple(batch.segment_lengths), batch.lengths.physical, fingerprint)


def _independent_counts(batch):
    mask = batch.loss_mask[0].tolist()
    physical = batch.lengths.physical
    if any(v not in (0, 1) for v in mask) or any(mask[physical:]):
        raise ValueError('invalid mask')
    ce = sum(int(v) for v in mask[:physical])
    mtp = trunk = mtp_kl = offset = 0
    for length in batch.segment_lengths:
        end = offset + length
        if offset < physical < end:
            raise ValueError('invalid physical boundary')
        if end <= physical:
            mtp += sum(int(v) for v in mask[offset + 1:end])
            trunk += max(0, length - 3)
            mtp_kl += max(0, length - 4)
        offset = end
    if offset != len(mask):
        raise ValueError('invalid segment lengths')
    return [ce, mtp, *([trunk] * 12), mtp_kl]


class AuditFailure(RuntimeError):
    def __init__(self, stage, failures):
        super().__init__('a rank failed the audit')
        self.stage, self.failures = stage, failures


def _safe_error(error):
    """Return types and source locations only, never exception messages or values."""
    chain, seen = [], set()
    while error is not None and id(error) not in seen and len(chain) < 8:
        seen.add(id(error))
        frames, tb = [], error.__traceback__
        while tb is not None:
            code = tb.tb_frame.f_code
            frames.append({'file': Path(code.co_filename).name, 'function': code.co_name, 'line': tb.tb_lineno})
            tb = tb.tb_next
        chain.append({'type': type(error).__name__, 'frames': frames[-12:]})
        error = error.__cause__ if error.__cause__ is not None else error.__context__
    return chain


def _all_ok(ok, group, *, stage='check', error=None):
    value = torch.tensor([int(not ok)], dtype=torch.int64)
    dist.all_reduce(value, group=group)
    if value.item():
        local = None if ok else {'rank': dist.get_rank(group), 'error_chain': _safe_error(error)}
        failures = [None] * dist.get_world_size(group)
        dist.all_gather_object(failures, local, group=group)
        raise AuditFailure(stage, [item for item in failures if item is not None])


def _source_identity(settings):
    digest = hashlib.sha256()
    root = Path(qwen_sft.__file__).resolve().parent
    for path in sorted(root.rglob('*.py')):
        digest.update(str(path.relative_to(root)).encode() + b'\0')
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest(), hashlib.sha256(repr(settings).encode()).hexdigest()


def _consume(buffer, loader, iteration, group):
    counts = buffer.begin_update()
    local = [0] * 15
    signatures, sources, identities = [], [], []
    error = None
    try:
        for _ in range(buffer.accumulation):
            batch = next(buffer)
            record = loader.pending[buffer.cursor - 1]
            signatures.append(_signature(batch, record))
            for i, n in enumerate(_independent_counts(batch)):
                local[i] += n
            for item in (record.samples or (record,)):
                sources.append(item.candidate.source)
                identities.append(hashlib.sha256(repr((item.candidate.source, item.key)).encode()).hexdigest())
    except Exception as exc:
        error = exc
    _all_ok(error is None, group, stage='consume', error=error)
    total = torch.tensor(local, dtype=torch.int64)
    dist.all_reduce(total, group=group)
    _all_ok([counts.ce, counts.mtp, *counts.qsa] == total.tolist(), group, stage='global_counts')
    error = None
    try:
        loader.commit_update(iteration)
        buffer.finish_update()
    except Exception as exc:
        error = exc
    _all_ok(error is None, group, stage='commit', error=error)
    return signatures, sources, identities, total.tolist()


def audit(factory, accumulation, group):
    """Execute two committed input updates and replay the second on fresh loader."""
    first = factory()
    try:
        buffer = UpdateBatchBuffer(first, accumulation=accumulation, dp_group=group, reduction_device='cpu')
        one = _consume(buffer, first, 1, group)
        state = first.save_state()
        two = _consume(buffer, first, 2, group)
        end_state = first.save_state()
    finally:
        first.close()
    second = factory()
    try:
        second.restore_state(state)
        buffer = UpdateBatchBuffer(second, accumulation=accumulation, dp_group=group, reduction_device='cpu')
        replay = _consume(buffer, second, 2, group)
        _all_ok(two == replay and second.save_state() == end_state, group, stage='cursor_replay')
    finally:
        second.close()
    return one, two


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, help='pinned weighted GA4 TOML')
    parser.add_argument('--timeout-seconds', type=int, default=1200)
    args = parser.parse_args()
    if args.timeout_seconds < 30 or args.timeout_seconds > 3600:
        raise ValueError('timeout must be 30..3600 seconds')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('explicit CUDA_VISIBLE_DEVICES empty is required')
    torch.set_num_threads(1)
    dist.init_process_group('gloo', timeout=timedelta(seconds=args.timeout_seconds))
    runtime = None
    try:
        if dist.get_world_size() != 16:
            raise ValueError('audit requires WORLD16')
        settings = load_run_settings(args.config)
        if settings.data.mode != 'weighted' or settings.data.expected_sources != 58 or settings.gradient_accumulation(16) != 4:
            raise ValueError('audit requires 58-source weighted GA4')
        identity = _source_identity(settings)
        identities = [None] * 16
        dist.all_gather_object(identities, identity)
        _all_ok(all(item == identity for item in identities), dist.group.WORLD, stage='snapshot_identity')
        runtimes = []
        def factory():
            runtime = LoaderRuntime()
            runtimes.append(runtime)
            return build_action58_loader(settings, runtime, dp_group=dist.group.WORLD)
        try:
            one, two = audit(factory, 4, dist.group.WORLD)
        finally:
            for runtime in runtimes:
                runtime.close()
        local = {'sources': one[1] + two[1], 'identities': one[2] + two[2]}
        gathered = [None] * 16
        dist.all_gather_object(gathered, local)
        if dist.get_rank() == 0:
            sources = set(x for rank in gathered for x in rank['sources'])
            identities = [x for rank in gathered for x in rank['identities']]
            result = {'status': 'PASS', 'world_size': 16, 'ga': 4, 'updates': 2,
                      'replayed_microbatches_per_rank': 4,
                      'distinct_sources': len(sources), 'sample_count': len(identities),
                      'unique_source_window_pairs': len(set(identities)),
                      'global_counts_by_update': [one[3], two[3]],
                      'source_sha256': identity[0], 'resolved_config_sha256': identity[1],
                      'scope': 'small real input prefix; not training, model/optimizer checkpoint, or gradient equivalence'}
            return result
    finally:
        dist.destroy_process_group()
    return None


if __name__ == '__main__':
    if '--help' in sys.argv[1:] or '-h' in sys.argv[1:]:
        print(__doc__)
        print('Usage: torchrun ... tools/flash_next_weighted_data_audit.py '
              '--config CONFIG [--timeout-seconds SECONDS]')
        sys.exit(0)
    # Runtime libraries sometimes log sample contents. Buffer and discard all output;
    # only print a sanitized aggregate from rank 0 after every rank has passed.
    try:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            result = main()
        if result is not None:
            print(json.dumps(result, sort_keys=True))
    except BaseException as exc:
        details = {'status': 'INCOMPLETE', 'error_type': type(exc).__name__,
                   'rank': os.environ.get('RANK', 'unknown'), 'error_chain': _safe_error(exc)}
        if isinstance(exc, AuditFailure):
            details.update(stage=exc.stage, failures=exc.failures)
        print(json.dumps(details))
        sys.exit(1)
