"""Research-only frozen row-sharded lookup; CPU/Gloo or CUDA/NCCL, not a training adapter.

All members of the explicitly supplied owner group must invoke lookup in the
same order, including members with no requests. Rows are owned once, in equal,
contiguous ranges. The function exchanges indices and requested rows, never a
whole table. It does not handle failures after the collective preflight or map
checkpoint/model ownership; callers must abort the process group on failure.
"""
import torch
import torch.distributed as dist


def frozen_row_lookup(local_rows, ids, *, group):
    if group is None or not dist.is_initialized():
        raise ValueError('an initialized explicit owner group is required')
    backend = str(dist.get_backend(group))
    if backend not in ('gloo', 'nccl'):
        raise ValueError('this research implementation supports Gloo or NCCL only')
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    error, metadata = None, None
    try:
        if not isinstance(local_rows, torch.Tensor) or local_rows.device.type != 'cpu':
            raise ValueError('local table must be a CPU tensor')
        if (local_rows.ndim != 2 or not local_rows.is_contiguous() or not local_rows.numel()
                or local_rows.dtype != torch.bfloat16 or local_rows.requires_grad):
            raise ValueError('local table must be contiguous, nonempty, frozen BF16 rows')
        expected = 'cpu' if backend == 'gloo' else 'cuda'
        if (not isinstance(ids, torch.Tensor) or ids.device.type != expected
                or ids.dtype != torch.int64 or not ids.is_contiguous()):
            raise ValueError(f'IDs must be a contiguous {expected} int64 tensor')
        if backend == 'nccl' and ids.device.index != torch.cuda.current_device():
            raise ValueError('NCCL IDs must use the current CUDA device')
        total = local_rows.shape[0] * size
        if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= total):
            raise ValueError('ID outside the global table')
        metadata = (tuple(local_rows.shape), str(local_rows.dtype))
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    reports = [None] * size
    dist.all_gather_object(reports, (metadata, error), group=group)
    if any(e is not None for _, e in reports) or any(m != reports[0][0] for m, _ in reports):
        raise ValueError(f'owner-group preflight failed: {reports}')

    nrows, width = local_rows.shape
    flat = ids.reshape(-1)
    owners = torch.div(flat, nrows, rounding_mode='floor')
    order = torch.argsort(owners, stable=True)
    sorted_ids = flat[order]
    send_counts = torch.bincount(owners, minlength=size).to(torch.int64)
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts, group=group)
    sends, receives = send_counts.tolist(), recv_counts.tolist()
    incoming = torch.empty(sum(receives), dtype=torch.int64, device=ids.device)
    dist.all_to_all_single(incoming, sorted_ids, output_split_sizes=receives,
                           input_split_sizes=sends, group=group)
    # All indices should be local after owner routing, including empty batches.
    local_idx = incoming - rank * nrows
    if incoming.numel() and (int(local_idx.min()) < 0 or int(local_idx.max()) >= nrows):
        raise RuntimeError('owner routing is inconsistent; abort group')
    selected = local_rows.index_select(0, local_idx.to('cpu')).to(ids.device).reshape(-1).contiguous()
    returned = torch.empty(flat.numel() * width, dtype=local_rows.dtype, device=ids.device)
    dist.all_to_all_single(returned, selected,
                           output_split_sizes=[n * width for n in sends],
                           input_split_sizes=[n * width for n in receives], group=group)
    output = torch.empty((flat.numel(), width), dtype=local_rows.dtype, device=ids.device)
    output[order] = returned.reshape(-1, width)
    return output.reshape(*ids.shape, width)
