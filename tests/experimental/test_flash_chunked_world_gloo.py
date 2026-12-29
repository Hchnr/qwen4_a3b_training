"""Two-rank CPU check of existing diagnostic WORLD snapshot identity gate.

Separate processes emulate two nodes by assigning local_world_size=1 and
separate hostnames. This tests the actual identity hook, not actual GPUs/FSDP.
"""
import os
from pathlib import Path
import tempfile

import torch.distributed as dist
import torch.multiprocessing as mp

from qwen_sft.megatron.flash_next.chunked_ce import configured_chunk_rows
from qwen_sft.megatron.flash_next.memory_diagnostic import verify_local_diagnostic_world


def worker(rank, rendezvous, proof, variant):
    import qwen_sft.megatron.flash_next.memory_diagnostic as diagnostic
    os.environ.update(LOCAL_RANK='0', LOCAL_WORLD_SIZE='1')
    diagnostic.socket.gethostname = lambda: f'emulated-node-{rank}'
    values = {'matching': ('64', '64'), 'missing': ('64', None),
              'different': ('64', '32'), 'baseline': (None, None)}[variant]
    if values[rank] is None:
        os.environ.pop('QWEN_FLASH_CE_CHUNK_TOKENS', None)
    else:
        os.environ['QWEN_FLASH_CE_CHUNK_TOKENS'] = values[rank]
    snapshot = {'model': 'fixture'}
    rows = configured_chunk_rows()
    if rows is not None:
        snapshot['flash_chunked_ce_rows'] = rows
    dist.init_process_group('gloo', init_method=f'file://{rendezvous}', rank=rank, world_size=2)
    try:
        expected = variant in ('matching', 'baseline')
        try:
            result = verify_local_diagnostic_world(['model'], snapshot=snapshot, init=Path(proof).parent,
                proof=proof, output=Path(proof).parent / 'output')
        except RuntimeError as exc:
            if expected or 'differ across WORLD' not in str(exc): raise
        else:
            if not expected or result != ['model']: raise AssertionError('unexpected identity admission')
        dist.barrier()
        print(f'WORLD_IDENTITY_{variant.upper()}_RANK_{rank}_PASS', flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='chunked-ce-world-', dir='/tmp') as tmp:
        root = Path(tmp); (root / 'proof').write_text('identity-fixture')
        for variant in ('matching', 'missing', 'different', 'baseline'):
            mp.spawn(worker, args=(str(root / f'rdzv-{variant}'), str(root / 'proof'), variant),
                     nprocs=2, join=True)
