"""Run explicitly allocated two-node CPU/Gloo fake-rank fault cases.

Each node must already contain the identical isolated bundle, pinned Python
and /tmp/qwen4-kickoff-megatron. This controller never queries or uses GPUs.
It sends an ephemeral per-case token over SSH stdin and never prints it.
"""
import argparse
import json
from pathlib import Path
import secrets
import shlex
import subprocess
import sys


def ssh(host, command, *, data=None, timeout=15):
    return subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', host, command],
                          input=data, capture_output=True, timeout=timeout, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--master', required=True, help='SSH address, including user')
    p.add_argument('--worker', required=True, help='SSH address, including user')
    p.add_argument('--master-ip', required=True)
    p.add_argument('--bundle', required=True, type=Path, help='same absolute node-local bundle path')
    p.add_argument('--python', required=True, help='same pinned training interpreter on both nodes')
    p.add_argument('--cpu-list', required=True, help='CPU affinity allocated on both nodes')
    p.add_argument('--port-base', required=True, type=int)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--guard-mode', choices=('0', 'native4k-ce64'), default='0')
    p.add_argument('--cases', nargs='+', default=['success', 'skip', 'nan', 'pending', 'disappear',
                                                 'bad_marker', 'bad_identity', 'term'])
    args = p.parse_args()
    if not args.bundle.is_absolute() or not args.bundle.is_relative_to('/tmp') or args.output.exists():
        p.error('bundle must be an absolute /tmp path and output must be new')
    allowed = {'success', 'skip', 'nan', 'pending', 'disappear', 'bad_marker', 'bad_identity', 'term', 'exit_abort', 'exit_gpu_dead', 'exit_marker'}
    if len(set(args.cases)) != len(args.cases) or any(x not in allowed for x in args.cases):
        p.error('unknown or duplicate test case')
    if not 1024 <= args.port_base <= 65000 or args.port_base + len(args.cases) * 10 > 65535:
        p.error('port range invalid')
    args.output.mkdir(mode=0o700)
    reports = []
    try:
        for index, case in enumerate(args.cases):
            run_id, token = secrets.token_hex(16), (secrets.token_hex(32) + '\n').encode()
            token_file = args.bundle / f'private-{case}.token'
            create = ('import os,sys; p=sys.argv[1]; '
                      'fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600); '
                      'os.write(fd,sys.stdin.buffer.read()); os.close(fd)')
            command = '/usr/bin/python3 -c ' + shlex.quote(create) + ' ' + shlex.quote(str(token_file))
            procs, created, outcomes = [], [], []
            try:
                for host in (args.master, args.worker):
                    ssh(host, command, data=token)
                    created.append(host)
                token = None
                for node, host in enumerate((args.master, args.worker)):
                    command = ['timeout', '--signal=TERM', '--kill-after=30s', '150s', 'taskset', '-c',
                        args.cpu_list, '/usr/bin/python3', str(args.bundle/'tests/experimental/final_protocol_node.py'),
                        '--node', str(node), '--master', args.master_ip, '--port', str(args.port_base + index*10),
                        '--peer-port', str(args.port_base + index*10 + 6), '--case', case, '--run-id', run_id,
                        '--token-file', str(token_file), '--work', str(args.bundle/f'case-{case}'),
                        '--python', args.python, '--guard-mode', args.guard_mode]
                    procs.append(subprocess.Popen(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', host,
                                                   shlex.join(command)], stdout=subprocess.PIPE, stderr=subprocess.PIPE))
                for proc in procs:
                    out, err = proc.communicate(timeout=190)
                    outcomes.append({'exit': proc.returncode, 'stdout': out.decode(errors='replace')[-4096:],
                                     'stderr': err.decode(errors='replace')[-4096:]})
            finally:
                token = None
                for proc in procs:
                    if proc.poll() is None: proc.terminate()
                for proc in procs:
                    try: proc.wait(timeout=5)
                    except subprocess.TimeoutExpired: proc.kill(); proc.wait(timeout=5)
                for host in created:
                    ssh(host, 'rm -- ' + shlex.quote(str(token_file)))
            reports.append({'case': case, 'nodes': outcomes})
            (args.output/'results.json').write_text(json.dumps(reports, indent=2, sort_keys=True) + '\n')
            if any(x['exit'] != 0 for x in outcomes):
                raise RuntimeError(f'{case} failed; inspect retained per-node case artifacts')
            print(f'{case}: both node fixtures passed', flush=True)
    except Exception as exc:
        print(f'INCOMPLETE: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == '__main__': sys.exit(main())
