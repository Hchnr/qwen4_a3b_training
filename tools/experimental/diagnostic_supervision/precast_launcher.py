"""Node-local GA4 no-save launcher; original model/proof inputs stay read-only."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import admission
import finish
import local_preflight
import outer_reaper


def launch(args):
    run = Path(args.run).resolve(strict=True)
    if not run.is_relative_to('/tmp') or run != Path(args.run):
        raise ValueError('local run must be an absolute unaliased /tmp path')
    if args.ga != 4:
        raise ValueError('this isolated performance experiment permits GA4 only')
    if not 1024 <= args.rendezvous_port <= 65530:
        raise ValueError('invalid port range')
    key = admission.load_token(args.token_file)
    report = local_preflight.run(args)
    report_path = run / f'local-preflight-node{args.node}.json'
    admission.write_exclusive(report_path, report)
    if report['status'] != 'PASS':
        raise RuntimeError('local preflight failed; see local report')
    identity = report['identity']
    first = run/'first-admission'
    first.mkdir(mode=0o700)
    address = ('0.0.0.0' if args.node == 0 else args.master_host, args.rendezvous_port + 2)
    admission.run(args.node, address, key, report, first, timeout=360)
    # Recheck resources after the first rendezvous. This is not a scheduler
    # reservation; a short second authentication bounds pre-launch staleness.
    fresh = local_preflight.run(args)
    admission.write_exclusive(run/f'fresh-preflight-node{args.node}.json', fresh)
    if fresh['status'] != 'PASS' or fresh['identity'] != identity:
        raise RuntimeError('fresh local preflight failed or identity changed')
    address = ('0.0.0.0' if args.node == 0 else args.master_host, args.rendezvous_port + 4)
    admission.run(args.node, address, key, fresh, run, timeout=30)
    if any(k.startswith(('GUARD_TEST_', 'OUTER_TEST_', 'QWEN_BARRIER_TEST_')) or k=='GUARD_ENABLE_TEST_INJECTION' for k in os.environ):
        raise RuntimeError('test injection environment forbidden for diagnostic launch')
    env = dict(os.environ, PYTHONOPTIMIZE='0', QWEN_FLASH_GA_AUDIT_ROOT=args.audit,
        QWEN_FLASH_GA_SOURCE_SHA256=args.ga_source_sha256,
        QWEN_FLASH_GA_NODE0_SHA256=args.ga_node0_sha256,
        QWEN_FLASH_GA_NODE1_SHA256=args.ga_node1_sha256,
        QWEN_FLASH_QSA_DENSE_IMPLICIT=str(args.qsa_mode),
        QWEN_FLASH_QSA_PRECAST_TEACHER=str(args.precast_mode),
        QWEN_FLASH_MFU_INTERVAL='1', QWEN_FLASH_MFU_WINDOW='10:59',
        QWEN_FLASH_MFU_SESSION=args.session)
    config = 'configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_ga4_diagnostic.toml'
    token = key.hex()
    command = ['bash', str(run/'train_node.sh'), str(run), str(args.node), 'diagnostic',
               str(args.rendezvous_port), args.init, args.proof, config, token, '60']
    rc, rescue = outer_reaper.run_guarded(
        command, env, run/f'diagnostic-node{args.node}'/'memory-identity.json',
        run/'exec_shell.py')
    admission.write_exclusive(run/f'outer-reaper-node{args.node}.json', rescue)
    if rescue['rescued'] or rescue['errors'] or rescue['timed_out']:
        rc = 1
    try:
        expected_training = (Path('/tmp') / ('flash-no-save-' + hashlib.sha256(token.encode()).hexdigest()[:24])
                             / 'training')
        local = finish.local_evidence(run, args.node, rc, expected_training)
    except Exception as exc:
        local = {'node': args.node, 'launcher_exit': rc, 'manifest_error': f'{type(exc).__name__}: {exc}'}
    peer, error = None, None
    try:
        address = ('0.0.0.0' if args.node == 0 else args.master_host, args.rendezvous_port + 3)
        peer = finish.exchange(args.node, address, key, identity, local, timeout=360)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    if 'manifest_error' in local:
        error = local['manifest_error']
    result = finish.record(run, local, peer, error)
    print(json.dumps({'status': result['status'], 'node': args.node, 'launcher_exit': rc}, sort_keys=True))
    return 0 if result['status'] == 'BOTH_LAUNCHERS_EXIT_ZERO_PENDING_INDEPENDENT_COLLECTION' else 1


def main():
    p = argparse.ArgumentParser()
    for option in ('run','audit','baseline','init','proof','python','hf-source','session',
                   'source-sha256','ga-source-sha256','ga-node0-sha256','ga-node1-sha256',
                   'baseline-sha256','proof-sha256','token-file','master-host'):
        p.add_argument('--' + option, required=True)
    p.add_argument('--node', type=int, choices=(0,1), required=True)
    p.add_argument('--ga', type=int, choices=(4,), required=True)
    p.add_argument('--qsa-mode', type=int, choices=(0,1), required=True)
    p.add_argument('--precast-mode', type=int, choices=(0,1), required=True)
    p.add_argument('--rendezvous-port', type=int, required=True)
    return launch(p.parse_args())


if __name__ == '__main__':
    raise SystemExit(main())
