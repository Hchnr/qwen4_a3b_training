"""Small real Gloo/NCCL collective, never a model or an MFU measurement."""
import json
import os
import time
from pathlib import Path
from world_modes import verify_world_modes

import torch
import torch.distributed as dist

rank = int(os.environ['RANK'])
world = int(os.environ['WORLD_SIZE'])
local = int(os.environ['LOCAL_RANK'])
backend = os.environ['SIGNAL_CONTRACT_BACKEND']
out = Path(os.environ['SIGNAL_CONTRACT_OUT'])
if backend == 'nccl':
    torch.cuda.set_device(local)
    device = torch.device('cuda', local)
else:
    device = torch.device('cpu')
dist.init_process_group(backend=backend)
mode_case = os.environ.get('SIGNAL_CONTRACT_WORLD_MODE', 'consistent')
if mode_case not in ('consistent', 'mixed'):
    raise ValueError('unknown synthetic WORLD mode case')
mode = os.environ['QWEN_FLASH_QSA_PRECAST_TEACHER']
if mode not in ('0', '1'):
    raise ValueError('invalid synthetic precast environment')
# Test-only injection after rank registration: emulate one rank whose actual
# mode changed before pre-wrap. No real model or training module is entered.
if mode_case == 'mixed' and rank == 1:
    mode = '0' if mode == '1' else '1'
    os.environ['QWEN_FLASH_QSA_PRECAST_TEACHER'] = mode
try:
    verify_world_modes(dist, True, True, mode == '1')
    mode_result = 'accepted'
except ValueError:
    mode_result = 'rejected'
if mode_result != ('rejected' if mode_case == 'mixed' else 'accepted'):
    raise RuntimeError('WORLD precast agreement did not fail closed')
value = torch.tensor([rank + 1], dtype=torch.int64, device=device)
dist.all_reduce(value)
if value.item() != world * (world + 1) // 2:
    raise RuntimeError('collective value mismatch')
dist.barrier()
status = Path('/proc/self/status').read_text()
tracer_pid = int(next(line.split()[1] for line in status.splitlines() if line.startswith('TracerPid:')))
if tracer_pid != 0:
    raise RuntimeError('rank unexpectedly traced')
path = out / f'workload-rank-{rank}.json'
with path.open('x') as stream:
    json.dump({'rank': rank, 'world': world, 'sum': int(value.item()), 'backend': backend, 'tracer_pid': tracer_pid,
               'precast_actual': mode, 'mode_result': mode_result,
               'world_mode_case': mode_case, 'training_entered': False}, stream)
    stream.flush()
    os.fsync(stream.fileno())
if os.environ.get('SIGNAL_CONTRACT_HOLD') == '1':
    while True:
        time.sleep(1)
deadline = time.monotonic() + 90
while not (out / 'workload-release').exists():
    if time.monotonic() >= deadline:
        raise TimeoutError('workload release not received')
    time.sleep(.05)
dist.destroy_process_group()
