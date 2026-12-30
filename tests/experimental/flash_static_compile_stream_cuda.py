"""Two-rank synthetic CUDA side-stream contract for the test-only boundary.

This is not a model, training or performance test. It intentionally retains
the source tensor until the event completes, so it does not prove every
allocator-lifetime interleaving in a full distributed model.
"""
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
from megatron.core.transformer.moe import token_dispatcher, moe_utils
from flash_static_compile_moe_boundary import eager_moe_metadata_transfer


def main():
    rank, local = int(os.environ['RANK']), int(os.environ['LOCAL_RANK'])
    if int(os.environ['WORLD_SIZE']) != 2 or local not in (0, 1):
        raise RuntimeError('this synthetic contract requires two local ranks')
    out = Path(os.environ['FLASH_TINY_RUN'])
    device = torch.device('cuda', local)
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', device_id=device)
    original = token_dispatcher.maybe_move_tensor_to_cpu
    if original is not moe_utils.maybe_move_tensor_to_cpu:
        raise RuntimeError('pinned Megatron dispatcher alias differs from original helper')
    rows = []
    try:
        for enabled in (False, True):
            for as_numpy in (False, True):
                for record_stream in (False, True):
                    seen = []

                    def inspect(value, as_numpy=False, record_stream=False):
                        seen.append((torch.cuda.current_stream(device).cuda_stream,
                                     as_numpy, record_stream))
                        return original(value, as_numpy=as_numpy, record_stream=record_stream)

                    # Wrap the actual imported alias, preserving its original
                    # side-stream context and all helper arguments.
                    with patch.object(token_dispatcher, 'maybe_move_tensor_to_cpu', inspect):
                        with eager_moe_metadata_transfer(token_dispatcher, enabled=enabled):
                            source = torch.arange(262144, dtype=torch.int32, device=device)
                            side = torch.cuda.Stream(device=device)
                            side.wait_stream(torch.cuda.current_stream(device))
                            with torch.cuda.stream(side):
                                actual = token_dispatcher.maybe_move_tensor_to_cpu(
                                    source, as_numpy=as_numpy, record_stream=record_stream)
                                event = side.record_event()
                            event.synchronize()
                            actual = torch.as_tensor(actual)
                            expected = torch.arange(262144, dtype=torch.int32)
                            if not torch.equal(actual, expected):
                                raise RuntimeError('side-stream result differs')
                            if seen != [(side.cuda_stream, as_numpy, record_stream)]:
                                raise RuntimeError('helper arguments or active stream changed')
                    if token_dispatcher.maybe_move_tensor_to_cpu is not original:
                        raise RuntimeError('dispatcher alias was not restored')
                    rows.append({'enabled': enabled, 'as_numpy': as_numpy,
                                 'record_stream': record_stream, 'pass': True})
        dist.barrier()
        torch.cuda.synchronize(device)
        (out / f'rank-{rank}-stream-contract.json').write_text(json.dumps({
            'rank': rank, 'world': 2, 'rows': rows, 'status': 'PASS',
            'limitations': ['synthetic side-stream check; source kept alive until event',
                            'not a compiled model, training, allocator-lifetime proof or MFU']}, indent=2) + '\n')
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
