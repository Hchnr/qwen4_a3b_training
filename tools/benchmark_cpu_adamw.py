"""Measure the native FP32 fused AdamW used by Megatron CPU optimizer shards."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter


def bind_cpus(rank, world_size, placement):
    allowed = os.sched_getaffinity(0)
    nodes = []
    for node in sorted(Path("/sys/devices/system/node").glob("node[0-9]*")):
        cores = {}
        for path in node.glob("cpu[0-9]*"):
            cpu = int(path.name[3:])
            if cpu in allowed:
                siblings = (path / "topology/thread_siblings_list").read_text().strip()
                cores[siblings] = min(cpu, cores.get(siblings, cpu))
        if cores:
            nodes.append(sorted(cores.values()))
    nodes = nodes[:world_size]
    if not nodes:
        raise RuntimeError("The benchmark requires a Linux NUMA topology")
    node_index = rank % len(nodes)
    cpus = nodes[node_index]
    if placement == "exclusive":
        ranks_on_node = len(range(node_index, world_size, len(nodes)))
        cpus = cpus[rank // len(nodes) :: ranks_on_node]
    if not cpus:
        raise RuntimeError("Assign at least one physical core per benchmark rank")
    os.sched_setaffinity(0, cpus)
    return cpus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elements", type=int, default=32 * 1024**2)
    parser.add_argument("--threads", type=int, nargs="+", default=[4, 8, 10])
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--placement", choices=("shared", "exclusive"), default="exclusive")
    args = parser.parse_args()
    if min(args.elements, args.steps, *args.threads) < 1:
        parser.error("Elements, thread counts and steps must be positive")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size != int(os.environ.get("LOCAL_WORLD_SIZE", "1")):
        parser.error("Launch only local ranks to measure one node's CPU memory throughput")
    rank = int(os.environ.get("RANK", "0"))
    cpus = bind_cpus(rank, world_size, args.placement)
    if max(args.threads) > len(cpus):
        parser.error(f"Rank {rank} has only {len(cpus)} physical cores")

    # Set affinity before constructing optimizer arrays or OpenMP threads.
    import torch
    import torch.distributed as dist

    distributed = world_size > 1
    if distributed:
        dist.init_process_group("gloo")
    result = {
        "ranks": world_size,
        "placement": args.placement,
        "physical_cpus_by_rank": [cpus] * world_size,
        "fp32_elements_per_rank": args.elements,
        "resident_optimizer_bytes": world_size * args.elements * 16,
        "minimum_streamed_bytes_per_step": world_size * args.elements * 28,
        "steady_step_seconds": {},
    }
    try:
        if distributed:
            dist.all_gather_object(result["physical_cpus_by_rank"], cpus)
        torch.set_num_threads(args.threads[0])
        weight = torch.nn.Parameter(torch.ones(args.elements, dtype=torch.float32))
        weight.grad = torch.full_like(weight, 0.0625)
        optimizer = torch.optim.AdamW([weight], lr=1e-5, weight_decay=0.1, betas=(0.9, 0.95), fused=True)
        for threads in args.threads:
            torch.set_num_threads(threads)
            optimizer.step()
            times = torch.empty(args.steps, dtype=torch.float64)
            for step in range(args.steps):
                if distributed:
                    dist.barrier()
                start = perf_counter()
                optimizer.step()
                times[step] = perf_counter() - start
            if distributed:
                dist.all_reduce(times, op=dist.ReduceOp.MAX)
            result["steady_step_seconds"][threads] = {
                "p50_max_rank": median(times.tolist()),
                "max_rank_samples": times.tolist(),
            }
        if rank == 0:
            print(json.dumps(result, indent=2, sort_keys=True))
    finally:
        if distributed:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
