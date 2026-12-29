"""Experimental rank identity capture; not connected to a live supervisor.

The caller supplies the existing progress watcher's process_tree/proc_stat.
Only rank-related environment variables are retained; raw environments must
never be logged. A partial, conflicting, or failed capture cannot authorize
shutdown grace.
"""
import os
from pathlib import Path
import re
import socket


def _cmdline(pid):
    return Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')


def _selected_env(pid):
    names = {b'RANK', b'LOCAL_RANK', b'LOCAL_WORLD_SIZE', b'WORLD_SIZE', b'QWEN_DIAGNOSTIC_EXIT_RUN_ID'}
    result = {}
    for item in Path(f'/proc/{pid}/environ').read_bytes().split(b'\0'):
        key, sep, value = item.partition(b'=')
        if sep and key in names:
            if key in result:
                raise ValueError('duplicate selected environment variable')
            result[key] = value
    return result


class RankRegistry:
    def __init__(self, *, root_identity, node, output, run_id, host=None):
        if (not isinstance(root_identity, tuple) or len(root_identity) != 2
                or any(type(x) is not int or x <= 1 for x in root_identity)
                or type(node) is not int or node not in (0, 1)
                or not isinstance(run_id, str) or re.fullmatch('[0-9a-f]{32}', run_id) is None
                or not Path(output).is_absolute()):
            raise ValueError('invalid registry identity or experiment scope')
        self.root, self.node, self.output, self.run_id = root_identity, node, os.fsencode(output), run_id
        self.host = socket.gethostname() if host is None else host
        if not isinstance(self.host, str) or not self.host:
            raise ValueError('invalid host')
        self.records = {}
        self.poisoned = False

    def _marker_absent(self):
        try:
            (Path(os.fsdecode(self.output)) / 'exit_phase_world16.json').lstat()
        except FileNotFoundError:
            return True
        except OSError:
            return False
        return False

    def observe(self, *, process_tree, proc_stat, cmdline=_cmdline, selected_env=_selected_env):
        """Capture only stable target descendants from two matching tree reads."""
        if self.poisoned or not self._marker_absent():
            return False
        root, entries, errors = process_tree(self.root[0])
        if root != self.root or errors or len(entries) > 4096:
            return False
        candidates = {}
        for identity in entries:
            pid, start = identity
            if identity == self.root:
                continue
            try:
                before = proc_stat(pid)
                if before is None or before['start_ticks'] != start or before['state'] in ('Z', 'X', 'x'):
                    continue
                argv = cmdline(pid)
                if (b'qwen_sft.train' not in argv or b'--diagnostic-exit-grace' not in argv
                        or b'--out' not in argv or argv[argv.index(b'--out') + 1] != self.output):
                    continue
                env = selected_env(pid)
                rank, local_rank = int(env[b'RANK']), int(env[b'LOCAL_RANK'])
                if (env[b'WORLD_SIZE'] != b'16' or env[b'LOCAL_WORLD_SIZE'] != b'8'
                        or env[b'QWEN_DIAGNOSTIC_EXIT_RUN_ID'] != self.run_id.encode('ascii')
                        or rank not in range(self.node * 8, (self.node + 1) * 8)
                        or local_rank != rank % 8):
                    continue
                after = proc_stat(pid)
                if after is None or after['start_ticks'] != start or after['state'] in ('Z', 'X', 'x'):
                    continue
                record = (pid, start, local_rank, self.host, self.root)
                if rank in candidates and candidates[rank] != record:
                    self.poisoned = True
                    return False
                candidates[rank] = record
            except (OSError, ValueError, KeyError, IndexError):
                continue
        root2, entries2, errors2 = process_tree(self.root[0])
        if root2 != self.root or errors2 or len(entries2) > 4096 or not self._marker_absent():
            return False
        for rank, record in candidates.items():
            if (record[0], record[1]) not in entries2:
                continue
            if rank in self.records and self.records[rank] != record:
                self.poisoned = True
                return False
            self.records[rank] = record
        return len(self.records) == 8

    def snapshot(self):
        if self.poisoned or set(self.records) != set(range(self.node * 8, (self.node + 1) * 8)):
            raise RuntimeError('rank identity registry is incomplete or conflicting')
        return dict(self.records)
