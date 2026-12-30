#!/usr/bin/env python3
"""Bounded, mutually authenticated job-peer liveness; no shared-file reads."""
import argparse
import json
import os
import socket
import tempfile
import threading
import time
from pathlib import Path


def _read_sequence(path):
    try:
        raw = Path(path).read_text(encoding='ascii').strip()
    except FileNotFoundError:
        return 0
    if not raw.isascii() or not raw.isdecimal() or len(raw) > 19:
        raise ValueError('invalid activity sequence')
    result = int(raw)
    if result > 2**63 - 1:
        raise ValueError('activity sequence overflow')
    return result


def _write_sequence(path, sequence):
    path = Path(path)
    fd, name = tempfile.mkstemp(prefix='.peer-activity-', dir=path.parent, text=True)
    try:
        with os.fdopen(fd, 'w', encoding='ascii') as stream:
            stream.write(f'{sequence}\n')
        os.replace(name, path)
    finally:
        try:
            os.unlink(name)
        except FileNotFoundError:
            pass


def _valid_sequence(value):
    return type(value) is int and 0 <= value <= 2**63 - 1


def exchange(address, token, node, peer, timeout, *, local_activity_file=None, peer_activity_file=None):
    if bool(local_activity_file) != bool(peer_activity_file):
        raise ValueError('both activity files are required')
    payload = {'token': token, 'node': node}
    if local_activity_file is not None:
        payload['activity_sequence'] = _read_sequence(local_activity_file)
    request = json.dumps(payload).encode() + b'\n'
    with socket.create_connection(address, timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.sendall(request)
        raw = sock.makefile('rb').readline(4097)
    try:
        response = json.loads(raw)
        if local_activity_file is None:
            return response == {'token': token, 'node': peer}
        if (not isinstance(response, dict) or set(response) != {'token', 'node', 'activity_sequence'}
                or response['token'] != token or response['node'] != peer
                or not _valid_sequence(response['activity_sequence'])):
            return False
        sequence = response['activity_sequence']
        previous = _read_sequence(peer_activity_file)
        if sequence < previous:
            return False
        if sequence > previous:
            _write_sequence(peer_activity_file, sequence)
        return True
    except (ValueError, UnicodeDecodeError):
        return False


def serve(listener, token, node, peer, done, local_activity_file=None):
    listener.settimeout(0.5)
    while not done.is_set():
        try:
            conn, _ = listener.accept()
        except TimeoutError:
            continue
        except OSError:
            return
        try:
            with conn:
                conn.settimeout(2)
                raw = conn.makefile('rb').readline(4097)
                request = json.loads(raw)
                if local_activity_file is None and request == {'token': token, 'node': peer}:
                    conn.sendall(json.dumps({'token': token, 'node': node}).encode() + b'\n')
                elif (local_activity_file is not None and isinstance(request, dict)
                      and set(request) == {'token', 'node', 'activity_sequence'}
                      and request['token'] == token and request['node'] == peer
                      and _valid_sequence(request['activity_sequence'])):
                    response = {'token': token, 'node': node, 'activity_sequence': _read_sequence(local_activity_file)}
                    conn.sendall(json.dumps(response).encode() + b'\n')
        except (OSError, ValueError, UnicodeDecodeError):
            continue


def watch(args):
    if args.node == args.peer_node or not args.token or args.interval <= 0 or min(args.startup_timeout, args.failure_timeout, args.socket_timeout) <= 0:
        raise ValueError('invalid peer monitor configuration')
    local_activity_file = getattr(args, 'local_activity_file', None)
    peer_activity_file = getattr(args, 'peer_activity_file', None)
    if bool(local_activity_file) != bool(peer_activity_file):
        raise ValueError('both activity files are required')
    if local_activity_file and local_activity_file == peer_activity_file:
        raise ValueError('activity files must differ')
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((args.listen_host, args.listen_port))
    listener.listen(16)
    done = threading.Event()
    thread = threading.Thread(target=serve, args=(listener, args.token, args.node, args.peer_node, done,
                                                  local_activity_file), daemon=True)
    thread.start()
    started = time.monotonic()
    last_ok = None
    try:
        while True:
            if args.parent_pid and os.getppid() != args.parent_pid:
                print('parent disappeared', flush=True)
                return 2
            ok = False
            try:
                ok = exchange((args.peer_host, args.peer_port), args.token, args.node, args.peer_node, args.socket_timeout,
                              local_activity_file=local_activity_file, peer_activity_file=peer_activity_file)
            except (OSError, ValueError):
                pass
            now = time.monotonic()
            if ok:
                if last_ok is None:
                    # This file is read only by the local launcher, never by peer.
                    with Path(args.ready_file).open('x') as f:
                        f.write('peer authenticated\n')
                    print('peer authenticated', flush=True)
                last_ok = now
            elif now - (started if last_ok is None else last_ok) > (args.startup_timeout if last_ok is None else args.failure_timeout):
                print('peer authentication startup timeout' if last_ok is None else 'peer unavailable timeout', flush=True)
                return 1
            time.sleep(args.interval)
    finally:
        done.set()
        listener.close()
        thread.join(timeout=3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--node', required=True)
    p.add_argument('--peer-node', required=True)
    p.add_argument('--token', required=True)
    p.add_argument('--listen-host', default='0.0.0.0')
    p.add_argument('--listen-port', type=int, required=True)
    p.add_argument('--peer-host', required=True)
    p.add_argument('--peer-port', type=int, required=True)
    p.add_argument('--ready-file', required=True)
    p.add_argument('--local-activity-file', help='own sequence in the private node-local directory')
    p.add_argument('--peer-activity-file', help='authenticated peer sequence in the private node-local directory')
    p.add_argument('--parent-pid', type=int, default=0)
    p.add_argument('--interval', type=float, default=2)
    p.add_argument('--socket-timeout', type=float, default=3)
    p.add_argument('--startup-timeout', type=float, default=360)
    p.add_argument('--failure-timeout', type=float, default=120)
    return watch(p.parse_args())


if __name__ == '__main__':
    raise SystemExit(main())
