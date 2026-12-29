"""Measure the eight simultaneous cross-node EDP2 pairs without loading a model."""

import argparse
from datetime import timedelta
import json
import os
import statistics
import time

import torch
import torch.distributed as dist


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reduce-scatter-dtype', choices=('bf16', 'fp32'), default='bf16',
                        help='Reduction dtype. AllGather always uses BF16. Default preserves the original benchmark.')
    return parser.parse_args(argv)


def payload_elements(mebibytes, dtype):
    """One direction's bytes per pair, converted to elements of ``dtype``."""
    if type(mebibytes) is not int or mebibytes <= 0 or dtype not in (torch.bfloat16, torch.float32):
        raise ValueError('positive integer MiB and BF16 or FP32 dtype required')
    return (mebibytes * 2**20) // torch.empty((), dtype=dtype).element_size()


def make_buffers(mebibytes, dtype, *, rank, slot, device):
    """Prepare rank-tagged payloads, including the full two-rank reduction input."""
    if not 0 <= slot < 8 or rank not in (slot, slot + 8):
        raise ValueError('rank and local slot must describe one of the EDP2 pairs')
    rows = payload_elements(mebibytes, dtype)
    send = torch.full((rows,), rank, dtype=dtype, device=device)
    gathered = torch.empty(2 * rows, dtype=dtype, device=device)
    gathered[:rows].fill_(slot)
    gathered[rows:].fill_(slot + 8)
    reduced = torch.empty_like(send)
    return send, gathered, reduced


def main(argv=None):
    args = parse_args(argv)
    slot = int(os.environ['LOCAL_RANK'])
    device = torch.device('cuda', slot)
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', device_id=device, timeout=timedelta(seconds=90))
    try:
        if dist.get_world_size() != 16 or dist.get_rank() % 8 != slot:
            raise ValueError('expected two eight-GPU nodes with matching local ranks')
        groups = [dist.new_group([i, i + 8]) for i in range(8)]
        pair = groups[slot]
        reduce_dtype = torch.float32 if args.reduce_scatter_dtype == 'fp32' else torch.bfloat16
        for mebibytes in (32, 96, 192):
            for name, dtype in (('allgather', torch.bfloat16), ('reduce_scatter', reduce_dtype)):
                send, gathered, reduced = make_buffers(mebibytes, dtype, rank=dist.get_rank(), slot=slot, device=device)
                if name == 'allgather':
                    def operation():
                        dist.all_gather_into_tensor(gathered, send, group=pair)
                else:
                    def operation():
                        dist.reduce_scatter_tensor(reduced, gathered, group=pair)
                for _ in range(3):
                    operation()
                torch.cuda.synchronize()
                if name == 'allgather':
                    assert (gathered[0].item(), gathered[-1].item()) == (slot, slot + 8)
                else:
                    assert (reduced[0].item(), reduced[-1].item()) == (2 * dist.get_rank(), 2 * dist.get_rank())
                samples = []
                for _ in range(5):
                    dist.barrier()
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    for _ in range(10):
                        operation()
                    torch.cuda.synchronize()
                    elapsed = torch.tensor(time.perf_counter() - start, device=device)
                    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                    samples.append(elapsed.item() / 10)
                if dist.get_rank() == 0:
                    seconds = statistics.median(samples)
                    byte_count = mebibytes * 2**20
                    print(json.dumps(dict(collective=name, dtype='bf16' if dtype == torch.bfloat16 else 'fp32',
                                          mib_per_pair_per_direction=mebibytes,
                                          bytes_per_pair_per_direction=byte_count,
                                          input_bytes_per_rank=byte_count if name == 'allgather' else 2 * byte_count,
                                          output_bytes_per_rank=2 * byte_count if name == 'allgather' else byte_count,
                                          elements_per_direction=payload_elements(mebibytes, dtype),
                                          seconds=seconds,
                                          aggregate_gb_per_second_per_direction=8 * byte_count / seconds / 1e9)),
                          flush=True)
                # Keep subsequent allocations independent of the preceding dtype.
                del send, gathered, reduced
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
