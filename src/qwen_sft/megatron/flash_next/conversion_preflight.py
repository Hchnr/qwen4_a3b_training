"""Conservative host checks for an explicitly unverified 180B conversion.

These thresholds are admission estimates, not a proof against OOM. Memory
and filesystem usage can change after the check; all partial output stays
unverified and cannot be consumed by the guarded training path.
"""

from pathlib import Path


GIB = 1024 ** 3
MIN_NODE_LIMIT = 1024 * GIB
MIN_NODE_HEADROOM = 512 * GIB
MIN_GPU_FREE = 70 * GIB
MIN_GPU_TOTAL = 75 * GIB


def _read_key_values(path):
    result = {}
    for line in Path(path).read_text().splitlines():
        fields = line.split()
        if len(fields) >= 2:
            result[fields[0].rstrip(':')] = int(fields[1])
    return result


def host_memory_preflight(*, cgroup=Path('/sys/fs/cgroup'), meminfo=Path('/proc/meminfo')):
    """Reserve 512 GiB after crediting at most half inactive file cache."""
    raw_limit = (cgroup / 'memory.max').read_text().strip()
    if raw_limit == 'max':
        raise ValueError('conversion requires an explicit finite cgroup memory limit')
    limit, current = int(raw_limit), int((cgroup / 'memory.current').read_text().strip())
    inactive = _read_key_values(cgroup / 'memory.stat').get('inactive_file')
    available_kib = _read_key_values(meminfo).get('MemAvailable')
    if (limit < MIN_NODE_LIMIT or current < 0 or current > limit or inactive is None or inactive < 0
            or inactive > current or available_kib is None or available_kib < 0):
        raise ValueError('invalid or insufficient node/cgroup memory accounting')
    conservative = min(limit - current + inactive // 2, available_kib * 1024)
    if conservative < MIN_NODE_HEADROOM:
        raise ValueError('node has less than 512 GiB conservative available host memory')
    return {'cgroup_limit_bytes': limit, 'cgroup_current_bytes': current,
            'inactive_file_bytes': inactive, 'host_available_bytes': available_kib * 1024,
            'conservative_available_bytes': conservative, 'required_bytes': MIN_NODE_HEADROOM}


def validate_launch_environment(env):
    """Require exactly two nodes with eight local ranks before allocating GPU memory."""
    try:
        world, local_world = int(env['WORLD_SIZE']), int(env['LOCAL_WORLD_SIZE'])
        rank, local_rank = int(env['RANK']), int(env['LOCAL_RANK'])
    except (KeyError, ValueError) as exc:
        raise ValueError('launch must use torchrun with WORLD and local rank metadata') from exc
    if world != 16 or local_world != 8 or not 0 <= rank < 16 or not 0 <= local_rank < 8:
        raise ValueError('conversion requires WORLD16 with exactly eight ranks per node')
    return {'rank': rank, 'local_rank': local_rank, 'world': world, 'local_world': local_world}


def validate_node_inventory(reports):
    """Reject duplicate GPU UUIDs and anything other than two eight-rank hosts."""
    if len(reports) != 16 or {r['rank'] for r in reports} != set(range(16)):
        raise ValueError('conversion inventory must contain every WORLD rank exactly once')
    hosts = {}
    for item in reports:
        hosts.setdefault(item['hostname'], []).append(item)
    if len(hosts) != 2 or any(len(items) != 8 for items in hosts.values()):
        raise ValueError('conversion requires exactly two distinct eight-GPU hosts')
    if len({item['gpu_uuid'] for item in reports}) != 16 or any(not item['gpu_uuid'] for item in reports):
        raise ValueError('conversion requires sixteen unique GPU UUIDs')
    for items in hosts.values():
        if {item['local_rank'] for item in items} != set(range(8)):
            raise ValueError('conversion local ranks must cover 0 through 7 on each host')
        if any(item['rank'] % 8 != item['local_rank'] for item in items):
            raise ValueError('conversion requires contiguous eight-rank nodes for EP locality')
    if {frozenset(item['rank'] for item in items) for items in hosts.values()} != {
            frozenset(range(8)), frozenset(range(8, 16))}:
        raise ValueError('conversion EP groups must each reside within one host')


def validate_group_locality(groups, reports):
    """Require each EP8 group within one node and each EDP2 group across nodes."""
    hosts = {item['rank']: item['hostname'] for item in reports}
    try:
        ep_hosts = {hosts[rank] for rank in groups['ep']}
        edp_hosts = {hosts[rank] for rank in groups['expt_dp']}
    except (KeyError, TypeError) as exc:
        raise ValueError('missing EP/EDP membership or node inventory') from exc
    if len(groups['ep']) != 8 or len(ep_hosts) != 1 or len(groups['expt_dp']) != 2 or len(edp_hosts) != 2:
        raise ValueError('conversion requires node-local EP8 and cross-node EDP2')
