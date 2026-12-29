"""Authenticate both nodes' registered native-4K ranks before releasing GO.

This is an unwired experimental overlay: no GPU use, no training launch, and
no changes to the original native-4K data admission checks.
"""
import argparse
import hashlib
import os
from pathlib import Path
import re
import socket
import subprocess

import admission
from final_grace import read_marker
from final_peer import verify_registry
from local_supervisor import Identity


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run(args):
    run, activity = args.run.resolve(strict=True), args.activity.resolve(strict=True)
    if (run != args.run or activity != args.activity or not run.is_relative_to('/tmp')
            or not activity.is_relative_to('/tmp') or args.config.resolve(strict=True) != args.config
            or not args.config.is_relative_to(run)):
        raise ValueError('canonical local run, activity and config paths required')
    env = os.environ
    run_id, session = env.get('QWEN_FLASH_FINAL_GATE_RUN_ID'), env.get('QWEN_FLASH_MFU_SESSION')
    if (not re.fullmatch(r'[0-9a-f]{32}', run_id or '') or not session
            or env.get('QWEN_FLASH_CE_CHUNK_TOKENS') != '64'
            or env.get('QWEN_FLASH_MFU_INTERVAL') != '1'
            or env.get('QWEN_FLASH_MFU_WINDOW') != '10:59'):
        raise ValueError('native4K final, CE, or MFU identity differs')
    names = ('QWEN_FLASH_NATIVE4K_SOURCE_SHA256', 'QWEN_FLASH_NATIVE4K_REFERENCE_NODE0_SHA256',
             'QWEN_FLASH_NATIVE4K_REFERENCE_NODE1_SHA256', 'QWEN_FLASH_NATIVE4K_CANDIDATE_NODE0_SHA256',
             'QWEN_FLASH_NATIVE4K_CANDIDATE_NODE1_SHA256')
    audits = {name: env.get(name) for name in names}
    if any(not re.fullmatch(r'[0-9a-f]{64}', value or '') for value in audits.values()):
        raise ValueError('native4K data evidence hashes are incomplete')
    subprocess.run(['sha256sum', '-c', 'source.sha256'], cwd=run, stdout=subprocess.DEVNULL,
                   stderr=subprocess.PIPE, timeout=30, check=True)
    ready, _ = read_marker(activity/'ranks-ready.json')
    if ready.get('registered') != list(range(8)) or ready.get('qsa_mode') != 'native4k-ce64':
        raise ValueError('native4K local rank registration incomplete')
    registry, _ = read_marker(activity/'rank-identities.json')
    guard = Identity('torchrun', args.guard_pid, args.guard_start)
    verify_registry(registry, guard=guard, node=args.node, hostname=socket.gethostname())
    identity = {'phase': 'native4k-final-world16-ranks-ready-v1', 'run_id': run_id,
                'source_manifest_sha256': sha(run/'source.sha256'), 'config_sha256': sha(args.config),
                'proof_sha256': sha(args.proof), 'audit_hashes': audits, 'ce_chunk': 64,
                'mfu_window': '10:59', 'mfu_session': session, 'world_size': 16, 'local_world_size': 8}
    report = {'status': 'PASS', 'training_authorization': False, 'node': args.node, 'identity': identity}
    directory = activity/'rank-admission'; directory.mkdir(mode=0o700)
    address = ('0.0.0.0' if args.node == 0 else args.master, args.port)
    admission.run(args.node, address, admission.load_token(args.token_file), report, directory, timeout=30)
    return {'status': 'AUTHENTICATED_NATIVE4K_RANKS_READY', 'node': args.node}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--node', type=int, choices=(0, 1), required=True)
    p.add_argument('--master', required=True)
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--token-file', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--activity', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--proof', type=Path, required=True)
    p.add_argument('--guard-pid', type=int, required=True)
    p.add_argument('--guard-start', type=int, required=True)
    args = p.parse_args()
    if not 1024 <= args.port <= 65535 or args.guard_pid <= 1 or args.guard_start <= 0:
        p.error('invalid process identity or port')
    print(run(args)['status'], flush=True)


if __name__ == '__main__': main()
