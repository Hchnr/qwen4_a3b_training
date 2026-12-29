"""Authenticate matching independent node-local no-save preflight results."""
import argparse
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import socket
import stat
import time


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()


def send(sock, key, payload):
    mac = hmac.new(key, canonical(payload), hashlib.sha256).hexdigest()
    sock.sendall(canonical({'payload': payload, 'mac': mac}) + b'\n')


def receive(sock, key):
    buf = bytearray()
    while b'\n' not in buf:
        part = sock.recv(4096)
        if not part or len(buf) + len(part) > 65536:
            raise ValueError('truncated or oversized authenticated frame')
        buf.extend(part)
    raw, rest = bytes(buf).split(b'\n', 1)
    if rest:
        raise ValueError('unexpected second frame')
    envelope = json.loads(raw)
    if not isinstance(envelope, dict) or set(envelope) != {'payload', 'mac'}:
        raise ValueError('invalid frame')
    expected = hmac.new(key, canonical(envelope['payload']), hashlib.sha256).hexdigest()
    if not isinstance(envelope['mac'], str) or not hmac.compare_digest(envelope['mac'], expected):
        raise ValueError('peer authentication failed')
    return envelope['payload']


def load_token(path):
    path = Path(path)
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
        raise ValueError('token file must be regular and private')
    value = path.read_text(encoding='ascii').strip()
    if not re.fullmatch(r'[0-9a-f]{64}', value):
        raise ValueError('invalid token')
    return bytes.fromhex(value)


def write_exclusive(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(canonical(data) + b'\n')
        stream.flush()
        os.fsync(stream.fileno())


def check_ready(value, expected_node, identity):
    if (not isinstance(value, dict) or set(value) != {'kind', 'node', 'identity', 'preflight_sha256', 'nonce'}
            or value['kind'] != 'ready' or value['node'] != expected_node or value['identity'] != identity
            or not re.fullmatch(r'[0-9a-f]{64}', str(value['preflight_sha256']))
            or not re.fullmatch(r'[0-9a-f]{64}', str(value['nonce']))):
        raise ValueError('peer identity, report, or nonce mismatch')


def run(node, address, token, report, directory, timeout=30):
    if node not in (0, 1) or timeout <= 0:
        raise ValueError('invalid node or timeout')
    if (report.get('status') != 'PASS' or report.get('training_authorization') is not False
            or report.get('node') != node):
        raise ValueError('local preflight did not pass')
    identity = report.get('identity')
    if not isinstance(identity, dict) or not identity:
        raise ValueError('missing run identity')
    report_hash = hashlib.sha256(canonical(report)).hexdigest()
    nonce = secrets.token_hex(32)
    ready = {'kind': 'ready', 'node': node, 'identity': identity,
             'preflight_sha256': report_hash, 'nonce': nonce}
    if node == 0:
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(address)
            listener.listen(1)
            listener.settimeout(timeout)
            conn, _ = listener.accept()
    else:
        deadline = time.monotonic() + timeout
        while True:
            try:
                conn = socket.create_connection(address, timeout=min(3, timeout))
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError('peer startup timeout')
                time.sleep(0.1)
    with conn:
        conn.settimeout(timeout)
        if node == 0:
            peer = receive(conn, token)
            check_ready(peer, 1, identity)
            send(conn, token, dict(ready, peer_nonce=peer['nonce']))
            ack = receive(conn, token)
            if ack != {'kind': 'ack', 'node': 1, 'peer_nonce': nonce}:
                raise ValueError('peer acknowledgement differs')
            send(conn, token, {'kind': 'commit', 'node': 0, 'peer_nonce': peer['nonce']})
        else:
            send(conn, token, ready)
            response = receive(conn, token)
            if not isinstance(response, dict) or response.pop('peer_nonce', None) != nonce:
                raise ValueError('peer did not acknowledge local challenge')
            check_ready(response, 0, identity)
            peer = response
            send(conn, token, {'kind': 'ack', 'node': 1, 'peer_nonce': peer['nonce']})
            commit = receive(conn, token)
            if commit != {'kind': 'commit', 'node': 0, 'peer_nonce': nonce}:
                raise ValueError('peer commit differs')
    evidence = {'status': 'AUTHENTICATED_BOTH_PREFLIGHTS', 'node': node,
                'identity': identity, 'local_preflight_sha256': report_hash,
                'peer_preflight_sha256': peer['preflight_sha256']}
    directory = Path(directory)
    for peer_node in (0, 1):
        write_exclusive(directory / f'diagnostic-admission-node{peer_node}.ok', evidence)
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return evidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--node', type=int, choices=(0, 1), required=True)
    parser.add_argument('--address', required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--token-file', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--timeout', type=float, default=360)
    args = parser.parse_args()
    print(json.dumps(run(args.node, (args.address, args.port), load_token(args.token_file),
                         json.loads(args.report.read_text()), args.directory, args.timeout), sort_keys=True))


if __name__ == '__main__':
    main()
