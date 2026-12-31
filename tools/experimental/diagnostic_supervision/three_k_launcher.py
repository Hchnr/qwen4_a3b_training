"""Node-local 3K single-arm launcher; requires a complete pinned watchdog bundle."""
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
import three_k_preflight as local_preflight
import outer_reaper
import three_k_gpu_locks


def _launch(args):
    run = Path(args.run).resolve(strict=True)
    if not run.is_relative_to('/tmp') or run != Path(args.run):
        raise ValueError('local run must be an absolute unaliased /tmp path')
    if args.precast_mode != 0:
        raise ValueError('3K standalone mode requires precast disabled')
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
    env = dict(os.environ, PYTHONOPTIMIZE='0',
        QWEN_FLASH_QSA_DENSE_IMPLICIT=str(args.qsa_mode),
        QWEN_FLASH_QSA_PRECAST_TEACHER='0', QWEN_FLASH_MFU_INTERVAL='1',
        QWEN_THREE_K_VARIANT='B', QWEN_THREE_K_COMPARISON='single_arm',
        QWEN_THREE_K_STEPS=str(args.steps), QWEN_THREE_K_NONCE=args.nonce,
        QWEN_THREE_K_OMP_THREADS=str(args.omp_threads), QWEN_THREE_K_PRIVATE_RUN=str(run))
    if getattr(args,'prewarm_token_dp',False):
        env['QWEN_THREE_K_TOKEN_DP_PREWARM']='1'
    elif 'QWEN_THREE_K_TOKEN_DP_PREWARM' in env:
        raise ValueError('incompatible inherited token DP prewarm environment')
    placement=getattr(args,'expert_placement',None)
    if placement is not None:
        env['QWEN_THREE_K_EXPERT_PLACEMENT']=placement
        env['QWEN_THREE_K_EXPERT_PLACEMENT_SHA256']=args.expert_placement_sha256
    elif ('QWEN_THREE_K_EXPERT_PLACEMENT' in env
          or 'QWEN_THREE_K_EXPERT_PLACEMENT_SHA256' in env):
        raise ValueError('incompatible inherited expert placement environment')
    if args.phase_trace:
        env.update(QWEN_THREE_K_PHASE_TRACE='1',QWEN_THREE_K_NCCL_TIMEOUT_SECONDS='900',
            TORCH_NCCL_TRACE_BUFFER_SIZE='4096',TORCH_NCCL_DUMP_ON_TIMEOUT='1',
            TORCH_NCCL_ENABLE_MONITORING='1',TORCH_NCCL_DESYNC_DEBUG='1',
            TORCH_NCCL_ASYNC_ERROR_HANDLING='1',TORCH_NCCL_ENABLE_TIMING='0',
            TORCH_NCCL_DEBUG_INFO_TEMP_FILE=str(run.parent/'nccl-flight-rank-'))
    elif any(key in env for key in ('QWEN_THREE_K_PHASE_TRACE','QWEN_THREE_K_NCCL_TIMEOUT_SECONDS')):
        raise ValueError('incompatible inherited phase environment')
    for forbidden in ('QWEN_FLASH_DIAGNOSTIC_OMP_THREADS','QWEN_FLASH_MFU_WINDOW','QWEN_FLASH_MFU_SESSION','QWEN_THREE_K_RECEIPT_FD'):
        if forbidden in env:raise ValueError('incompatible inherited research environment')
    config = 'configs/run/flash_next_16gpu_3k_frozen_engram_bucketed_ga2_research.toml'
    token = key.hex()
    command = ['bash', str(run/'train_node.sh'), str(run), str(args.node), 'diagnostic',
               str(args.rendezvous_port), args.init, args.proof, config, token, str(args.steps)]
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


def launch(args):
    # Keep the cooperative reservations through both admission rounds and the
    # outer reaper's complete descendant cleanup. GPU inventory is still checked.
    with three_k_gpu_locks.hold():
        return _launch(args)


def main():
    p = argparse.ArgumentParser()
    for option in ('run','baseline','init','proof','python','hf-source','session','nonce',
                   'source-sha256','baseline-sha256','proof-sha256','token-file','master-host'):
        p.add_argument('--' + option, required=True)
    p.add_argument('--node', type=int, choices=(0,1), required=True)
    p.add_argument('--qsa-mode', type=int, choices=(0,1), required=True)
    p.add_argument('--precast-mode', type=int, choices=(0,), required=True)
    p.add_argument('--omp-threads', type=int, choices=(2,8), required=True)
    p.add_argument('--phase-trace',action='store_true')
    p.add_argument('--prewarm-token-dp',action='store_true')
    p.add_argument('--expert-placement')
    p.add_argument('--expert-placement-sha256')
    p.add_argument('--steps',type=int,choices=range(1,61),default=60)
    p.add_argument('--rendezvous-port', type=int, required=True)
    return launch(p.parse_args())


if __name__ == '__main__':
    raise SystemExit(main())
