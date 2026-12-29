"""Standalone 8xH100 NCCL CE and CUDA peer batch-copy gate. No FSDP hooks.

Run each mode in a fresh torchrun process with NCCL_LAUNCH_ORDER_IMPLICIT=1.
With NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,TUNING, preserve the CE selection log.
"""

import argparse
from contextlib import nullcontext
import ctypes
from dataclasses import dataclass
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import statistics


WORLD_SIZE = 8
ELEMENT_BYTES = 2
# BF16 elements per rank, in each rank-major FSDP receive row.
BUCKETS = {
    "ffn": (12_582_912, 6_291_456, 512),
    "gdn": (6_324_224, 2_097_152, 4_096, 512, 16, 4, 4),
    "attention": (5_242_880, 2_097_152, 512, 32, 32),
}
ORDER = tuple(BUCKETS)
MAX_INPUT = max(map(sum, BUCKETS.values()))
MAX_PAYLOAD = MAX_INPUT * WORLD_SIZE
GUARD_ELEMENTS = 4_096
SENTINEL = -8_192


@dataclass(frozen=True)
class Lease:
    ordinal: int
    slot: int
    size: int


class Ledger:
    """Lease decisions depend on the collective ordinal, never on GPU readiness."""

    def __init__(self):
        self.ordinal = 0
        self.active = [None, None]
        self.ready = [None, None]

    def acquire(self, size):
        if not 0 < size <= MAX_PAYLOAD:
            raise ValueError("Invalid slab payload size")
        slot = self.ordinal % len(self.active)
        if self.active[slot] is not None:
            raise RuntimeError("Two-slab lease overflow")
        lease = Lease(self.ordinal, slot, size)
        self.active[slot] = lease
        self.ordinal += 1
        return lease, self.ready[slot]

    def check(self, lease):
        if self.active[lease.slot] is not lease:
            raise RuntimeError("Stale slab lease")

    def release(self, lease, event):
        self.check(lease)
        if event is None:
            raise ValueError("Missing consumer completion event")
        self.ready[lease.slot] = event
        self.active[lease.slot] = None


def peer_copy_descriptors(widths, peers, destinations):
    """One disjoint descriptor for each parameter and source rank."""
    source_offset = 0
    target_ptrs, source_ptrs, sizes = [], [], []
    for width, destination in zip(widths, destinations, strict=True):
        size = width * ELEMENT_BYTES
        for source_rank, peer in enumerate(peers):
            target_ptrs.append(destination + source_rank * size)
            source_ptrs.append(peer + source_offset)
            sizes.append(size)
        source_offset += size
    count = len(sizes)
    return ((ctypes.c_void_p * count)(*target_ptrs),
            (ctypes.c_void_p * count)(*source_ptrs),
            (ctypes.c_size_t * count)(*sizes))


def self_test():
    sizes = {name: sum(widths) * WORLD_SIZE * ELEMENT_BYTES for name, widths in BUCKETS.items()}
    assert sizes == {"ffn": 301_998_080, "gdn": 134_816_128, "attention": 117_449_728}
    ledger = Ledger()

    def assert_raises(exception, operation):
        try:
            operation()
        except exception:
            return
        raise AssertionError(f"Expected {exception.__name__}")

    event = object()
    assert_raises(ValueError, lambda: ledger.acquire(MAX_PAYLOAD + 1))
    first, wait = ledger.acquire(MAX_PAYLOAD)
    assert first.ordinal == first.slot == 0 and wait is None
    second, wait = ledger.acquire(MAX_PAYLOAD - 32)
    assert second.ordinal == second.slot == 1 and wait is None
    assert_raises(RuntimeError, lambda: ledger.acquire(MAX_PAYLOAD))
    # Finding a free slot on this rank must never override the global slot order.
    ledger.release(second, event)
    assert_raises(RuntimeError, lambda: ledger.acquire(MAX_PAYLOAD))
    assert_raises(ValueError, lambda: ledger.release(first, None))
    ledger.release(first, event)
    third, wait = ledger.acquire(MAX_PAYLOAD - 64)
    assert third.ordinal == 2 and third.slot == 0 and wait is event
    assert_raises(RuntimeError, lambda: ledger.check(first))
    assert_raises(RuntimeError, lambda: ledger.release(first, event))
    ledger.release(third, event)
    assert ledger.active == [None, None]
    for slot in range(2):
        assert {ORDER[ordinal % len(ORDER)] for ordinal in range(slot, 6, 2)} == set(BUCKETS)
    for widths in BUCKETS.values():
        peers = [0x100000000 * (rank + 1) for rank in range(WORLD_SIZE)]
        destinations = [0x100000000 * (parameter + 20) for parameter in range(len(widths))]
        targets, sources, copy_sizes = peer_copy_descriptors(widths, peers, destinations)
        assert len(copy_sizes) == WORLD_SIZE * len(widths)
        assert sum(copy_sizes) == WORLD_SIZE * sum(widths) * ELEMENT_BYTES
        for peer_rank, peer in enumerate(peers):
            shard_sizes = list(copy_sizes[peer_rank::WORLD_SIZE])
            shard_sources = list(sources[peer_rank::WORLD_SIZE])
            assert shard_sources[0] == peer
            assert all(a + n == b for a, n, b in zip(shard_sources, shard_sizes, shard_sources[1:]))
        for parameter, destination in enumerate(destinations):
            offset = parameter * WORLD_SIZE
            row_bytes = widths[parameter] * ELEMENT_BYTES
            assert list(targets[offset:offset + WORLD_SIZE]) == [
                destination + peer_rank * row_bytes for peer_rank in range(WORLD_SIZE)
            ]
    print(json.dumps({"status": "PASS_CPU", "payload_bytes": sizes}))


def run(args):
    import torch
    from torch import distributed as dist
    from torch.distributed import _symmetric_memory as symm_mem

    if (os.environ.get("WORLD_SIZE") != str(WORLD_SIZE)
            or os.environ.get("LOCAL_WORLD_SIZE") != str(WORLD_SIZE)):
        raise ValueError("Use single-node torchrun with eight local ranks")
    if os.environ.get("NCCL_LAUNCH_ORDER_IMPLICIT") != "1":
        raise ValueError("Set NCCL_LAUNCH_ORDER_IMPLICIT=1 before starting torchrun")
    for name in ("NCCL_CTA_POLICY", "NCCL_MAX_CTAS", "NCCL_MIN_CTAS", "NCCL_MAX_NCHANNELS",
                 "NCCL_MIN_NCHANNELS"):
        if name in os.environ:
            raise ValueError(f"Unset {name} to isolate the communicator options")
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if "H100" not in torch.cuda.get_device_name(device):
        raise ValueError("The validation recipe requires H100")
    if tuple(torch.cuda.nccl.version()) != (2, 29, 7):
        raise ValueError("The validation recipe requires NCCL 2.29.7")

    timeout = timedelta(seconds=args.timeout_seconds)
    dist.init_process_group(backend="nccl", device_id=device, timeout=timeout)
    rank = dist.get_rank()
    hosts = [None] * WORLD_SIZE
    dist.all_gather_object(hosts, socket.gethostname())
    if len(set(hosts)) != 1 or rank != local_rank:
        raise RuntimeError("Expected identical global and local rank order on one node")
    use_peer = args.mode == "peer"
    options = dist.ProcessGroupNCCL.Options()
    if args.mode == "ce":
        options.config.cta_policy = dist.ProcessGroupNCCL.NCCL_CTA_POLICY_ZERO
    ag_group = dist.new_group(
        ranks=list(range(WORLD_SIZE)), backend="nccl", pg_options=options,
        timeout=timeout, group_desc=f"qwen35_slab_ag_{args.mode}",
    )
    if ag_group.rank() != rank or ag_group is dist.group.WORLD:
        raise RuntimeError("Separate AG communicator changed rank order")
    # Materialize the NCCL communicator before invoking window registration.
    dist.barrier(group=ag_group, device_ids=[local_rank])
    if use_peer:
        batch_library = ctypes.CDLL(os.fspath(args.batch_library.resolve()))
        batch_library.peer_batch_memcpy.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                                                    ctypes.POINTER(ctypes.c_void_p),
                                                    ctypes.POINTER(ctypes.c_size_t),
                                                    ctypes.c_size_t, ctypes.c_void_p]
        batch_library.peer_batch_memcpy.restype = ctypes.c_int
        batch_library.peer_batch_error.argtypes = [ctypes.c_int]
        batch_library.peer_batch_error.restype = ctypes.c_char_p
        # The vendor PyTorch NCCL symmetric-memory backend does not implement
        # handle.barrier. In this isolated process CUDA supplies VMM mappings and
        # system-scope release/acquire barriers. Native NCCL RS remains separate.
        if symm_mem.get_backend(device) != "CUDA":
            symm_mem.set_backend("CUDA")
        slabs = [symm_mem.empty(MAX_INPUT + GUARD_ELEMENTS, dtype=torch.bfloat16, device=device)
                 for _ in range(2)]
        windows = [symm_mem.rendezvous(slab, group=ag_group) for slab in slabs]
        peer_buffers = [[window.get_buffer(peer, (MAX_INPUT,), torch.bfloat16)
                         for peer in range(WORLD_SIZE)] for window in windows]
        if any(buffers[rank].data_ptr() != slab.data_ptr()
               or len({buffer.data_ptr() for buffer in buffers}) != WORLD_SIZE
               for slab, buffers in zip(slabs, peer_buffers)):
            raise RuntimeError("Invalid symmetric CUDA source mapping")
    elif args.mode == "ce":
        if symm_mem.get_backend(device) != "NCCL":
            symm_mem.set_backend("NCCL")
        slabs = [symm_mem.empty(MAX_PAYLOAD + GUARD_ELEMENTS, dtype=torch.bfloat16, device=device)
                 for _ in range(2)]
        windows = [symm_mem.rendezvous(slab, group=ag_group) for slab in slabs]
    else:
        slabs = [torch.empty(MAX_PAYLOAD + GUARD_ELEMENTS, dtype=torch.bfloat16, device=device)
                 for _ in range(2)]
        windows = []
    if slabs[0].data_ptr() == slabs[1].data_ptr():
        raise RuntimeError("The two slabs share storage")

    # Keep both slots, both windows, and their compute/RS buffers alive until the PG is drained.
    rs_inputs = [torch.zeros(MAX_PAYLOAD, dtype=torch.bfloat16, device=device) for _ in slabs]
    rs_outputs = [torch.empty(MAX_INPUT + GUARD_ELEMENTS, dtype=torch.bfloat16, device=device)
                  for _ in slabs]
    copies = [torch.empty(MAX_PAYLOAD, dtype=torch.bfloat16, device=device) for _ in slabs]
    # Exercise the same StorageImpl lifetime as FSDP2 independently of timed
    # allocation costs. Verification grows each destination on the DMA stream.
    recyclable = {}
    if use_peer:
        for name, widths in BUCKETS.items():
            for slot in range(len(slabs)):
                outputs = [torch.empty((WORLD_SIZE, width), dtype=torch.bfloat16, device=device)
                           for width in widths]
                for output in outputs:
                    output.untyped_storage().resize_(0)
                recyclable[name, slot] = outputs
    pattern = torch.arange(MAX_INPUT, dtype=torch.int32, device=device).remainder_(8).to(torch.bfloat16)
    if args.gemm:
        left = torch.full((16_128, 4_096), 1 / 128, dtype=torch.bfloat16, device=device)
        right = torch.full((4_096, 12_288), 1 / 128, dtype=torch.bfloat16, device=device)
        gemm_out = torch.empty((16_128, 12_288), dtype=torch.bfloat16, device=device)
    torch.cuda.synchronize()
    copy_stream, ag_stream, rs_stream = [torch.cuda.Stream(device=device) for _ in range(3)]
    consumer = torch.cuda.current_stream(device)
    ledger = Ledger()

    def launch(bucket, verify):
        widths = BUCKETS[bucket]
        count = sum(widths)
        lease, previous_release = ledger.acquire(count * WORLD_SIZE)
        slot = lease.slot
        age = lease.ordinal % 4
        ledger.check(lease)
        with torch.cuda.stream(copy_stream):
            if previous_release is not None:
                copy_stream.wait_event(previous_release)
            slab = slabs[slot]
            if use_peer:
                local = slab[:count]
            else:
                view = slab.narrow(0, 0, lease.size)
                local = view.narrow(0, rank * count, count)
                if (view.storage_offset() != 0 or view.data_ptr() != slab.data_ptr()
                        or local.data_ptr() != view.data_ptr() + rank * count * ELEMENT_BYTES):
                    raise RuntimeError("Unexpected native in-place AG layout")
            if verify:
                slab.fill_(SENTINEL)
                if (rank + lease.ordinal) % WORLD_SIZE == 0:
                    torch.cuda._sleep(250_000)
                for parameter, (destination, source) in enumerate(
                    zip(local.split(widths), pattern[:count].split(widths), strict=True)
                ):
                    destination.copy_(source + (rank * 16 + age + parameter * 8))
                rs_outputs[slot].fill_(SENTINEL)
                for destination, row in enumerate(rs_inputs[slot][:lease.size].view(WORLD_SIZE, count)):
                    row.copy_(pattern[:count] + (rank + destination + age))
            else:
                local.copy_(pattern[:count])
            copied = copy_stream.record_event()
        with torch.cuda.stream(ag_stream):
            ag_stream.wait_event(copied)
            trace_range = (
                torch.cuda.nvtx.range(f"slab_ag_{args.mode}_{lease.ordinal}_{bucket}")
                if args.nvtx else nullcontext()
            )
            if use_peer:
                if verify:
                    outputs = recyclable[bucket, slot]
                    for output in outputs:
                        output.untyped_storage().resize_(output.numel() * ELEMENT_BYTES)
                else:
                    outputs = copies[slot][:lease.size].split([width * WORLD_SIZE for width in widths])
                targets, sources, sizes = peer_copy_descriptors(
                    widths, [peer.data_ptr() for peer in peer_buffers[slot]],
                    [output.data_ptr() for output in outputs],
                )
            with trace_range:
                if use_peer:
                    window = windows[slot]
                    # All ranks publish, then read, then release in the same
                    # deterministic ordinal/slot order. Source refill waits on the
                    # final event, even if this rank finished reading early.
                    window.barrier(channel=0, timeout_ms=args.timeout_seconds)
                    result = batch_library.peer_batch_memcpy(
                        targets, sources, sizes, len(sizes), ag_stream.cuda_stream,
                    )
                    if result != 0:
                        raise RuntimeError(f"cudaMemcpyBatchAsync: {batch_library.peer_batch_error(result)}")
                    ready = ag_stream.record_event()
                    window.barrier(channel=1, timeout_ms=args.timeout_seconds)
                    released = ag_stream.record_event()
                else:
                    dist.all_gather_into_tensor(view, local, group=ag_group, async_op=True).wait()
                    outputs = None
                    ready = ag_stream.record_event()
                    released = ready
        with torch.cuda.stream(rs_stream):
            rs_stream.wait_event(copied)
            dist.reduce_scatter_tensor(
                rs_outputs[slot][:count], rs_inputs[slot][:lease.size], group=dist.group.WORLD, async_op=True,
            ).wait()
            rs_done = rs_stream.record_event()
        return lease, bucket, ready, released, rs_done, outputs

    def consume(pending, verify):
        lease, bucket, ready, released, rs_done, outputs = pending
        ledger.check(lease)
        slot = lease.slot
        widths = BUCKETS[bucket]
        count = sum(widths)
        consumer.wait_event(ready)
        slab = slabs[slot]
        if use_peer:
            outputs = [output.view(WORLD_SIZE, width) for output, width in zip(outputs, widths)]
        else:
            gathered = slab[:lease.size].view(WORLD_SIZE, count)
            packed_copies = copies[slot][:lease.size].split([width * WORLD_SIZE for width in widths])
            outputs = [output.view(WORLD_SIZE, width) for output, width in zip(packed_copies, widths)]
            layout_range = (
                torch.cuda.nvtx.range(f"slab_copyout_{args.mode}_{lease.ordinal}_{bucket}")
                if args.nvtx else nullcontext()
            )
            with layout_range:
                torch.split_with_sizes_copy(gathered, list(widths), dim=1, out=outputs)
        consumer.wait_event(rs_done)
        checks = []
        if verify:
            age = lease.ordinal % 4
            for source in range(WORLD_SIZE):
                expected = [
                    chunk + (source * 16 + age + parameter * 8)
                    for parameter, chunk in enumerate(pattern[:count].split(widths))
                ]
                if not use_peer:
                    checks.append((gathered[source] == torch.cat(expected)).all())
                checks.extend((output[source] == chunk).all()
                              for output, chunk in zip(outputs, expected, strict=True))
            reduced = (pattern[:count] + (rank + age)) * WORLD_SIZE + sum(range(WORLD_SIZE))
            used_source_elements = count if use_peer else lease.size
            checks.extend(((rs_outputs[slot][:count] == reduced).all(),
                           (slab[used_source_elements:] == SENTINEL).all(),
                           (rs_outputs[slot][count:] == SENTINEL).all()))
            if use_peer:
                # Retire only after the raw writes and all destination readers.
                # The source lease is independently fenced below.
                finished = consumer.record_event()
                ag_stream.wait_event(finished)
                with torch.cuda.stream(ag_stream):
                    for output in outputs:
                        elements = output.numel()
                        output.untyped_storage().resize_(0)
                        if output.numel() != elements or output.untyped_storage().size() != 0:
                            raise RuntimeError("Destination storage lifetime check failed")
        consumer.wait_event(released)
        ledger.release(lease, consumer.record_event())
        return checks

    statuses = []
    for _ in range(args.verify_cycles * 3):
        # Two outstanding results force both slots to be used before either ticket is released.
        tickets = [launch(ORDER[ledger.ordinal % len(ORDER)], True) for _ in range(2)]
        for ticket in tickets:
            statuses.extend(consume(ticket, True))
    # A real guard-region negative control, sequenced after the preceding consumer.
    slabs[0][-1].fill_(SENTINEL + 64)
    negative_control_caught = (slabs[0][-GUARD_ELEMENTS:] != SENTINEL).any()
    slabs[0][-1].fill_(SENTINEL)
    local_valid = bool(torch.stack(statuses).all().item() and negative_control_caught.item())
    validity = torch.tensor(int(local_valid), dtype=torch.int32, device=device)
    dist.all_reduce(validity, op=dist.ReduceOp.MIN)
    if validity.item() != 1:
        raise RuntimeError(f"Slab/copy-out/RS verification failed (rank {rank}: local_valid={local_valid})")

    def timing_pair():
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record(consumer)
        copy_stream.wait_event(start)
        tickets = [launch(ORDER[ledger.ordinal % len(ORDER)], False) for _ in range(2)]
        if args.gemm:
            torch.mm(left, right, out=gemm_out)
        for ticket in tickets:
            consume(ticket, False)
        end.record(consumer)
        return start, end

    for _ in range(args.warmup_pairs):
        timing_pair()
    timings = [timing_pair() for _ in range(args.timed_pairs)]
    torch.cuda.synchronize()
    if args.gemm and not (gemm_out == 0.25).all().item():
        raise RuntimeError("Overlapped BF16 GEMM failed its exactly representable reference")
    if ledger.active != [None, None]:
        raise RuntimeError("Outstanding receive slab lease after drain")

    local_result = {
        "rank": rank,
        "verified_collectives": args.verify_cycles * 6,
        "destination_storage_retirements": args.verify_cycles * 6 if use_peer else 0,
        "total_ag_calls": ledger.ordinal,
        "pair_ms": [start.elapsed_time(end) for start, end in timings],
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "device_free_bytes_end": torch.cuda.mem_get_info(device)[0],
    }
    result = [None] * WORLD_SIZE
    dist.all_gather_object(result, local_result)
    if rank == 0:
        slowest_pairs = [max(samples) for samples in zip(*(row["pair_ms"] for row in result))]
        report = {
            "status": "PASS_VALUES",
            "mode": args.mode,
            "with_gemm": args.gemm,
            "payload_bytes": {name: sum(widths) * WORLD_SIZE * ELEMENT_BYTES for name, widths in BUCKETS.items()},
            "slab_bytes_each": slabs[0].numel() * ELEMENT_BYTES,
            "algorithmic_peer_bytes_per_call": {
                name: (WORLD_SIZE - 1) * sum(widths) * ELEMENT_BYTES for name, widths in BUCKETS.items()
            },
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "nccl": torch.cuda.nccl.version(),
            "slowest_rank_pair_p50_ms": statistics.median(slowest_pairs),
            "slowest_rank_pair_ms": slowest_pairs,
            "ranks": result,
        }
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
    # No allocation, window, or AG process group is retired during timing.
    torch.cuda.synchronize()
    dist.barrier()
    dist.destroy_process_group(ag_group)
    dist.destroy_process_group()
    del windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--mode", choices=("native", "ce", "peer"), default="ce")
    parser.add_argument("--batch-library", type=Path, help="Path to the CUDA helper for peer mode")
    parser.add_argument("--verify-cycles", type=int, default=2)
    parser.add_argument("--warmup-pairs", type=int, default=6)
    parser.add_argument("--timed-pairs", type=int, default=30)
    parser.add_argument("--timeout-seconds", type=int, default=60)
    parser.add_argument("--gemm", action="store_true")
    parser.add_argument("--nvtx", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.mode == "peer" and (args.batch_library is None or not args.batch_library.is_file()):
        parser.error("--mode peer requires --batch-library naming the compiled CUDA helper")
    if args.output is None or args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must name a new file in an existing directory")
    if min(args.verify_cycles, args.warmup_pairs, args.timed_pairs, args.timeout_seconds) <= 0:
        parser.error("cycle, pair, and timeout counts must be positive")
    run(args)


if __name__ == "__main__":
    main()
