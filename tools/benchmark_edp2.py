"""Measure the eight simultaneous cross-node EDP2 pairs without loading a model."""

import argparse
from datetime import timedelta
import json
import os
import statistics
import time

import torch
import torch.distributed as dist

parser = argparse.ArgumentParser(description=__doc__)
parser.parse_args()

slot = int(os.environ["LOCAL_RANK"])
device = torch.device("cuda", slot)
torch.cuda.set_device(device)
dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=90))
assert dist.get_world_size() == 16
assert dist.get_rank() % 8 == slot
groups = [dist.new_group([i, i + 8]) for i in range(8)]
pair = groups[slot]

for mebibytes in (32, 96, 192):
    rows = mebibytes * 2**19
    send = torch.full((rows,), dist.get_rank(), dtype=torch.bfloat16, device=device)
    gathered = torch.empty(2 * rows, dtype=send.dtype, device=device)
    reduced = torch.empty_like(send)
    for name, operation in (
        ("allgather", lambda: dist.all_gather_into_tensor(gathered, send, group=pair)),
        ("reduce_scatter", lambda: dist.reduce_scatter_tensor(reduced, gathered, group=pair)),
    ):
        for _ in range(3):
            operation()
        torch.cuda.synchronize()
        if name == "allgather":
            assert (gathered[0].item(), gathered[-1].item()) == (slot, slot + 8)
        else:
            assert reduced[0].item() == 2 * dist.get_rank()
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
            print(json.dumps(dict(collective=name,
                                  mib_per_pair_per_direction=mebibytes, seconds=seconds,
                                  aggregate_gb_per_second_per_direction=8 * mebibytes * 2**20 / seconds / 1e9)),
                  flush=True)
dist.destroy_process_group()
