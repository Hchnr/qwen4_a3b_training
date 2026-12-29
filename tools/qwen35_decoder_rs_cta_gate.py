#!/usr/bin/env python3
"""Eight-H100 correctness gate for CE AllGather and separately capped ReduceScatter."""

import argparse
from datetime import timedelta
import json
import os

import torch
from torch import distributed as dist
from torch.distributed import _symmetric_memory as symm_mem

from qwen_sft.megatron.decoder_reduce_scatter import (
    _DecoderReduceOrder,
    _DecoderReduceScatter,
    _new_capped_reduce_group,
)
from qwen_sft.megatron.decoder_slab_all_gather import _EXPECTED_BUCKETS, configure_decoder_slab_process


def create_pool(group, device, capacity):
    symm_mem.set_backend("NCCL")
    slabs, windows = [], []
    for _ in range(2):
        slabs.append(symm_mem._SymmetricMemory.empty_strided_p2p(
            (capacity,), (1,), torch.bfloat16, device,
        ))
        windows.append(symm_mem.rendezvous(slabs[-1], group=group))
    return slabs, windows


def check_collectives(slabs, shard_group, gather_group, reduce_group, device):
    rank, world = shard_group.rank(), shard_group.size()
    gather_stream, reduce_stream = torch.cuda.Stream(), torch.cuda.Stream()
    order = _DecoderReduceOrder(_EXPECTED_BUCKETS)
    paths = [_DecoderReduceScatter(i, order, shard_group, reduce_group)
             for i in range(len(_EXPECTED_BUCKETS))]
    # The pinned BF16 NCCL PREMUL_SUM returned zero on both groups for a
    # nonzero exact case. The scoped router rejects it before launch.
    op_cases = [("avg", dist.ReduceOp.AVG, 1 / world), ("sum", dist.ReduceOp.SUM, 1)]
    for cycle, (name, op, scale) in enumerate(op_cases):
        for index in reversed(range(len(paths))):
            size = _EXPECTED_BUCKETS[index] // world
            slot = (cycle * len(paths) + index) % len(slabs)
            receive = slabs[slot].narrow(0, 0, size * world)
            own = receive.narrow(0, rank * size, size)
            gradients = torch.empty((world, size), dtype=torch.bfloat16, device=device)
            expected_rs = torch.empty(size, dtype=torch.bfloat16, device=device)
            output = torch.empty_like(expected_rs)
            reference = torch.empty_like(expected_rs)
            if cycle == 0 and index == len(paths) - 1:
                try:
                    paths[index](output, gradients.flatten(), shard_group, dist._make_nccl_premul_sum(0.25))
                except RuntimeError as error:
                    if "requires native AVG or SUM" not in str(error):
                        raise
                else:
                    raise RuntimeError("The BF16 PREMUL_SUM rejection missed the negative control")
            # Distinct peer, destination and tail values detect a wrong shard
            # and verify the end of every actual Qwen3.5 payload.
            for peer in range(world):
                gradients[peer].fill_(rank + peer)
                gradients[peer, -17:].fill_(2 * rank + peer)
            rank_sum = world * (world - 1) // 2
            expected_rs.fill_((rank_sum + world * rank) * scale)
            expected_rs[-17:].fill_((2 * rank_sum + world * rank) * scale)

            with torch.cuda.stream(gather_stream):
                own.fill_(rank + cycle)
                own[-17:].fill_(2 * rank + cycle)
                dist.all_gather_into_tensor(receive, own, group=gather_group)
            reduce_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(reduce_stream):
                paths[index](output, gradients.flatten(), shard_group, op)
            dist.reduce_scatter_tensor(reference, gradients.flatten(), op=op, group=shard_group)

            current = torch.cuda.current_stream(device)
            current.wait_stream(gather_stream)
            current.wait_stream(reduce_stream)
            expected_ag = torch.empty((world, size), dtype=torch.bfloat16, device=device)
            for peer in range(world):
                expected_ag[peer].fill_(peer + cycle)
                expected_ag[peer, -17:].fill_(2 * peer + cycle)
            if not torch.equal(receive.view(world, size), expected_ag):
                raise RuntimeError(f"CE AllGather failed on rank {rank}, owner {index}")
            if not torch.equal(output, reference) or not torch.equal(output, expected_rs):
                samples = [tensor[[0, size // 2, size - 17, size - 1]].tolist()
                           for tensor in (output, reference, expected_rs)]
                raise RuntimeError(f"ReduceScatter {name} mismatch on rank {rank}, owner {index}: "
                                   f"capped/native/expected samples are {samples}")
            if torch.equal(output * 2, expected_rs):
                raise RuntimeError("The wrong-scale negative control was not detected")
    order.check_drained()
    if order.launches != [len(op_cases)] * len(paths):
        raise RuntimeError(f"Unexpected ReduceScatter coverage {order.launches}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ctas", type=int, choices=(16, 12), default=16)
    args = parser.parse_args()
    configure_decoder_slab_process()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    if "H100" not in torch.cuda.get_device_name(device):
        raise RuntimeError("The decoder RS gate requires eight H100s")
    dist.init_process_group("nccl", timeout=timedelta(seconds=45), device_id=device)
    shard_group = dist.group.WORLD
    options = dist.ProcessGroupNCCL.Options()
    options.config.cta_policy = dist.ProcessGroupNCCL.NCCL_CTA_POLICY_ZERO
    gather_group = dist.new_group(
        ranks=list(range(8)), backend="nccl", pg_options=options,
        timeout=timedelta(seconds=45), group_desc="qwen35_decoder_two_slab_gate",
    )
    slabs, windows = create_pool(gather_group, device, max(_EXPECTED_BUCKETS))
    reduce_group = _new_capped_reduce_group(shard_group, device, args.ctas)
    dist.barrier(group=reduce_group, device_ids=[rank])

    # The launcher terminates all processes on failure. A failed peer must not
    # cause the other ranks to deregister windows while CUDA is using them.
    check_collectives(slabs, shard_group, gather_group, reduce_group, device)
    torch.cuda.synchronize(device)
    dist.barrier(group=reduce_group, device_ids=[rank])
    dist.destroy_process_group(reduce_group)
    dist.barrier(group=gather_group, device_ids=[rank])
    windows.clear()
    slabs.clear()
    dist.barrier(group=gather_group, device_ids=[rank])
    dist.destroy_process_group(gather_group)
    dist.destroy_process_group(shard_group)
    print(json.dumps({"rank": rank, "status": "PASS", "max_ctas": args.ctas,
                      "all_gathers": 6, "routed_reduce_scatters": 6,
                      "reference_reduce_scatters": 6, "premul_sum_rejected": True}), flush=True)


if __name__ == "__main__":
    main()
