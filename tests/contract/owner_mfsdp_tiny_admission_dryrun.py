"""CPU-only authenticated two-node admission smoke test; no GPU imports.

Uses dummy configuration/runtime digests. It cannot authorize a real run.
"""
import argparse
import json
from pathlib import Path
from owner_mfsdp_tiny_node_guard import (PeerMonitor, authenticated_exchange, check_identity,
                                         connect_peer, private_file, read_secret)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--node', type=int, choices=(0, 1), required=True)
    parser.add_argument('--identity', type=Path, required=True)
    parser.add_argument('--secret', type=Path, required=True)
    args = parser.parse_args()
    identity = check_identity(json.loads(private_file(args.identity).read_text()))
    token = read_secret(args.secret)
    keys = ('source_sha256', 'config_sha256', 'python_sha256', 'megatron_sha256',
            'runtime_sha256', 'mapping_sha256', 'ptxas_sha256', 'cuda_headers_sha256', 'cc_sha256')
    preflight = {'status': 'PASS', 'node': args.node, 'no_checkpoint': True, 'synthetic_only': True,
                 'hashes': {key: identity[key] for key in keys}, 'final_host': {'cpu_dryrun': True}}
    with connect_peer(args.node, identity['master_addr'], identity['control_port'], timeout=90) as sock:
        admission = authenticated_exchange(sock, token, args.node, identity, preflight)
        both_done = PeerMonitor(sock, token, args.node, identity).finish(True)
    if not both_done:
        raise RuntimeError('peer did not finish')
    print(json.dumps({'status': 'PASS', 'node': args.node, 'admission': admission,
                      'scope': 'CPU-only dummy identity; no GPU or training authorization'}, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
