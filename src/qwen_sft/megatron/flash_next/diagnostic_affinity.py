"""Opt-in WORLD16 diagnostic: disjoint GPU-local CPU cores for each rank.

The existing Megatron initialization pins all rank threads to the GPU's NUMA
node. This optional pre-wrap hook further partitions each node's *already
allowed* physical cores. It never widens an existing thread affinity.
"""
import json
import os
from pathlib import Path
import socket

_MODE = 'rank12'
_BOUND = None


def requested_affinity(environ=None):
    env = os.environ if environ is None else environ
    value = env.get('QWEN_FLASH_DIAGNOSTIC_CPU_AFFINITY')
    if value is None:
        return None
    if value != _MODE or env.get('QWEN_FLASH_DIAGNOSTIC_OMP_THREADS') != '8' or env.get('OMP_NUM_THREADS') != '8':
        raise ValueError('CPU affinity diagnostic requires rank12 and OMP8')
    return value


def _cpu_list(text):
    cpus = set()
    for item in text.strip().split(','):
        ends = item.split('-')
        if len(ends) > 2 or not all(x.isdigit() for x in ends):
            raise ValueError('invalid sysfs CPU list')
        start, end = int(ends[0]), int(ends[-1])
        if end < start:
            raise ValueError('invalid sysfs CPU range')
        cpus.update(range(start, end + 1))
    return cpus


def local_topology(torch_module, rank, host, sysroot=Path('/sys')):
    """Read the actual current CUDA device's PCI NUMA and allowed SMT siblings."""
    device = torch_module.cuda.get_device_properties(torch_module.cuda.current_device())
    pci = f'{device.pci_domain_id:04x}:{device.pci_bus_id:02x}:{device.pci_device_id:02x}.0'
    node = int((sysroot / 'bus/pci/devices' / pci / 'numa_node').read_text())
    if node < 0:
        raise ValueError('GPU PCI device has no NUMA node')
    allowed = os.sched_getaffinity(0)
    node_cpus = _cpu_list((sysroot / f'devices/system/node/node{node}/cpulist').read_text())
    if not allowed or not allowed <= node_cpus:
        raise ValueError('Megatron has not bound rank CPUs to the GPU NUMA node')
    groups = {}
    for cpu in sorted(allowed):
        topology = sysroot / f'devices/system/cpu/cpu{cpu}/topology'
        key = (int((topology / 'physical_package_id').read_text()),
               int((topology / 'core_id').read_text()))
        groups.setdefault(key, []).append(cpu)
    # The experiment is intentionally limited to this known 48-core/SMT2 node.
    if len(groups) != 48 or any(len(siblings) != 2 for siblings in groups.values()):
        raise ValueError('rank12 requires all 48 GPU-local physical cores and both SMT siblings')
    return {'rank': rank, 'host': host, 'node': node, 'pci': pci,
            'groups': sorted((sorted(v) for v in groups.values()), key=lambda v: v[0])}


def make_plan(reports):
    """Return rank masks after a conservative WORLD16 topology validation."""
    if len(reports) != 16 or any(r.get('rank') != i for i, r in enumerate(reports)):
        raise ValueError('rank12 requires ordered WORLD16 topology reports')
    hosts = sorted({r['host'] for r in reports})
    if len(hosts) != 2 or any(sum(r['host'] == h for r in reports) != 8 for h in hosts):
        raise ValueError('rank12 requires two distinct eight-rank hosts')
    result = {}
    for host in hosts:
        local = [r for r in reports if r['host'] == host]
        if len({r['pci'] for r in local}) != 8:
            raise ValueError('rank12 requires eight distinct GPU PCI devices per host')
        nodes = sorted({r['node'] for r in local})
        if len(nodes) != 2:
            raise ValueError('rank12 requires two GPU-local NUMA nodes per host')
        masks = []
        for node in nodes:
            group = sorted((r for r in local if r['node'] == node), key=lambda r: r['pci'])
            if len(group) != 4 or any(r['groups'] != group[0]['groups'] for r in group):
                raise ValueError('rank12 requires four GPUs and identical CPU topology per NUMA node')
            cores = group[0]['groups']
            if (len(cores) != 48 or any(len(x) != 2 for x in cores)
                    or len(set(c for pair in cores for c in pair)) != 96):
                raise ValueError('rank12 requires 48 distinct SMT2 cores')
            for pos, r in enumerate(group):
                mask = sorted(c for pair in cores[pos * 12:(pos + 1) * 12] for c in pair)
                masks.append(set(mask))
                result[r['rank']] = mask
        if sum(map(len, masks)) != len(set().union(*masks)):
            raise ValueError('CPU masks overlap on a host')
    return result


def _thread_masks():
    masks = {}
    for tid in os.listdir('/proc/self/task'):
        try:
            masks[int(tid)] = os.sched_getaffinity(int(tid))
        except ProcessLookupError:
            pass
    return masks


def _errors_all_ranks(dist, error, stage):
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, None if error is None else f'{type(error).__name__}: {error}')
    if any(errors):
        raise RuntimeError(f'CPU affinity {stage} failed across WORLD: {errors}') from error


def bind_diagnostic_affinity(models, *, output):
    """Run after GPU/NUMA setup and before wrapping/optimizer state initialization."""
    global _BOUND
    import torch
    import torch.distributed as dist
    local = {'rank': dist.get_rank(), 'error': None}
    try:
        if requested_affinity() != _MODE or _BOUND is not None:
            raise ValueError('CPU affinity is disabled or already applied')
        local.update(local_topology(torch, dist.get_rank(), socket.gethostname()))
    except Exception as exc:
        local['error'] = f'{type(exc).__name__}: {exc}'
    reports = [None] * dist.get_world_size()
    dist.all_gather_object(reports, local)
    if any(not isinstance(r, dict) or r.get('error') for r in reports):
        raise RuntimeError(f'CPU affinity topology collection failed across WORLD: {reports}')
    error = None
    try:
        mask = set(make_plan(reports)[dist.get_rank()])
        before = _thread_masks()
        if not before or any(not (cpus & mask) for cpus in before.values()):
            raise ValueError('a pre-existing thread affinity has no CPUs in the selected mask')
    except Exception as exc:
        error = exc
    _errors_all_ranks(dist, error, 'preflight')
    error = None
    try:
        for tid, old in before.items():
            try:
                os.sched_setaffinity(tid, old & mask)
            except ProcessLookupError:
                pass
        after = _thread_masks()
        if os.sched_getaffinity(0) != mask or any(not cpus or not cpus <= mask for cpus in after.values()):
            raise RuntimeError('thread affinity changed or escaped the selected mask')
        report = {'rank': dist.get_rank(), 'host': local['host'], 'gpu_pci': local['pci'],
                  'numa_node': local['node'], 'cpus': sorted(mask),
                  'thread_count_before': len(before), 'thread_count_after': len(after)}
        path = Path(output) / 'cpu_affinity' / f'rank_{dist.get_rank():05d}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, sort_keys=True)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
    except Exception as exc:
        error = exc
    _errors_all_ranks(dist, error, 'application')
    _BOUND = frozenset(mask)
    return models


def verify_main_affinity():
    if requested_affinity() is not None:
        if _BOUND is None or os.sched_getaffinity(0) != _BOUND:
            raise RuntimeError('CPU affinity diagnostic mask was not applied or changed')
