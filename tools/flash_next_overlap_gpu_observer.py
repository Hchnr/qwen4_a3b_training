"""Add device-level multi-process collision detection to the GPU observer.

This checks counts per GPU UUID, never assumes NVML host PIDs equal container
PIDs, and never signals a process. A collision or query failure exits this
observer nonzero so the existing local supervisor can stop its own launcher.
It cannot detect a competing process until two applications share a GPU.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def parse_counts(text, known_uuids):
    owners = {uuid: set() for uuid in known_uuids}
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(',')]
        if len(fields) != 2 or fields[0] not in owners:
            raise ValueError('invalid or unknown GPU UUID in compute application list')
        pid = int(fields[1])
        if pid <= 0:
            raise ValueError('invalid compute application PID')
        owners[fields[0]].add(pid)
    return {uuid: len(pids) for uuid, pids in owners.items()}


def install(observer, collision_events, query=None):
    original = observer.query_gpu
    if query is None:
        def query():
            return subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                   '--format=csv,noheader,nounits'], capture_output=True, text=True,
                                  check=True, timeout=8).stdout
    def checked():
        devices = original()
        if not isinstance(devices, list):
            return devices  # Existing health gate handles its own error.
        uuids = [entry.get('uuid') for entry in devices]
        if len(uuids) != 8 or len(set(uuids)) != 8 or any(not isinstance(x, str) or not x for x in uuids):
            raise ValueError('cannot check collision without eight distinct GPU UUIDs')
        counts = parse_counts(query(), uuids)
        collisions = {uuid: count for uuid, count in counts.items() if count > 1}
        if collisions:
            event = {'status': 'GPU_PROCESS_COLLISION', 'wall_time_ns': time.time_ns(),
                     'counts': collisions, 'scope': 'GPU-wide process counts; ownership not inferred'}
            with Path(collision_events).open('x', encoding='utf-8') as f:
                json.dump(event, f, sort_keys=True); f.write('\n'); f.flush()
            raise RuntimeError('more than one compute process on a target GPU')
        return devices
    observer.query_gpu = checked
    def uninstall():
        observer.query_gpu = original
    return uninstall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collision-events', type=Path, required=True)
    args, rest = parser.parse_known_args()
    if (not args.collision_events.is_absolute()
            or not args.collision_events.parent.resolve(strict=True).is_relative_to('/tmp')
            or args.collision_events.exists() or args.collision_events.is_symlink()):
        raise ValueError('collision evidence must be a new node-local file')
    import gpu_observer
    undo = install(gpu_observer, args.collision_events)
    try:
        sys.argv = [sys.argv[0], *rest]
        return gpu_observer.main()
    finally:
        undo()


if __name__ == '__main__':
    raise SystemExit(main())
