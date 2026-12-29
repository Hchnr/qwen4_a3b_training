#!/usr/bin/env python3
"""Local no-fork liveness guard for explicitly identified training processes."""
import argparse
import json
import os
import re
import signal
import socket
import sys
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Identity:
    name: str
    pid: int
    starttime: int


@dataclass(frozen=True)
class Watch:
    identity: Identity
    path: Path


def proc_identity(pid):
    try:
        text=Path(f'/proc/{pid}/stat').read_text()
        fields=text[text.rfind(')')+2:].split()
        return int(fields[19]), fields[0]
    except (FileNotFoundError,ProcessLookupError):
        return None


def identity_alive(identity):
    current=proc_identity(identity.pid)
    return current is not None and current[0]==identity.starttime and current[1] not in ('Z','X','x')


def safe_sigterm(identity):
    # pidfd binds the signal to the opened process even if the PID is reused.
    fd=os.pidfd_open(identity.pid,0)
    try:
        if not identity_alive(identity):
            raise ProcessLookupError('identity absent or changed')
        signal.pidfd_send_signal(fd,signal.SIGTERM)
    finally:
        os.close(fd)


class Supervisor:
    def __init__(self,watches,targets,abort_file,stale_seconds,now,alive=identity_alive):
        self.watches=watches; self.targets=targets; self.abort_file=abort_file
        self.stale_ns=int(stale_seconds*1e9); self.alive=alive
        self.last={w.identity.name:(0,now) for w in watches}

    def training_done(self):
        torchrun=next(target for target in self.targets if target.name=='torchrun')
        return not self.alive(torchrun)

    def check(self,now):
        try: self.abort_file.stat()
        except FileNotFoundError: pass
        except OSError as exc: return f'local abort status unreadable: {exc}'
        else: return 'memory guard reported local abort'
        for watch in self.watches:
            name=watch.identity.name
            if not self.alive(watch.identity): return f'{name} exited or identity changed'
            previous,changed=self.last[name]
            try: size=watch.path.stat().st_size
            except FileNotFoundError: size=0
            except OSError as exc: return f'{name} sample stat failed: {exc}'
            if size<previous: return f'{name} sample file shrank'
            if size>previous: changed=now
            self.last[name]=(size,changed)
            if now-changed>=self.stale_ns: return f'{name} samples stale'
        return None

    def terminate_targets(self,send=safe_sigterm):
        results=[]
        for target in self.targets:
            # Re-check immediately before signalling; never touch a reused PID.
            if not self.alive(target):
                results.append({'name':target.name,'pid':target.pid,'sent':False,'reason':'identity absent or changed'})
                continue
            try:
                send(target)
                results.append({'name':target.name,'pid':target.pid,'sent':True})
            except OSError as exc:
                results.append({'name':target.name,'pid':target.pid,'sent':False,'reason':str(exc)})
        return results


def parse_identity(text):
    parts=text.split(':',2)
    if len(parts)!=3: raise ValueError('identity must be name:pid:starttime')
    name,pid,start=parts
    pid,start=int(pid),int(start)
    if not name or pid<=1 or start<=0: raise ValueError('invalid identity')
    return Identity(name,pid,start)


def emit_heartbeat(guard,stream):
    try:
        stream.write('healthy\n')
        stream.flush()
    except OSError:
        guard.terminate_targets()
        raise


def check_finished_evidence(peer, output, run_id, stop_step, hostname):
    """Check terminal evidence captured while rank identities were live."""
    from final_grace import read_marker, validate_marker
    marker, digest = read_marker(output/'exit_phase_world16.json')
    if not peer.verified(digest[0]):
        raise ValueError('final peer was not authenticated')
    validate_marker(marker, run_id=run_id, stop_step=stop_step,
                    hostname=hostname, rank_identity_verified=peer.rank_verified)
    release, _ = read_marker(output/'exit_phase_peer.json')
    if release != {'status':'AUTHENTICATED_FINAL_PEER', 'run_id':run_id,
                   'marker_sha256':digest[0]}:
        raise ValueError('final peer release mismatch')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--watch',action='append',required=True,help='name:pid:starttime:/tmp/.../samples.jsonl')
    p.add_argument('--target',action='append',required=True,help='name:pid:starttime')
    p.add_argument('--abort-file',type=Path,required=True)
    p.add_argument('--stop-file',type=Path,required=True)
    p.add_argument('--log',type=Path,required=True)
    p.add_argument('--stale-seconds',type=float,default=30)
    p.add_argument('--interval-seconds',type=float,default=1)
    p.add_argument('--final-run-id')
    p.add_argument('--final-output',type=Path)
    p.add_argument('--final-stop-step',type=int)
    p.add_argument('--final-node',type=int,choices=(0,1))
    p.add_argument('--final-peer-host')
    p.add_argument('--final-peer-port',type=int)
    p.add_argument('--final-token-file',type=Path)
    p.add_argument('--final-grace-seconds',type=float,default=90)
    args=p.parse_args()
    if args.stale_seconds<=0 or args.interval_seconds<=0: p.error('durations must be positive')
    try:
        watches=[]
        for raw in args.watch:
            ident,path=raw.rsplit(':',1)
            watches.append(Watch(parse_identity(ident),Path(path)))
        targets=[parse_identity(x) for x in args.target]
    except ValueError as exc: p.error(str(exc))
    if {w.identity.name for w in watches}!={'memory','gpu','progress'} or len(watches)!=3:
        p.error('exactly memory, gpu, and progress watches required')
    if {x.name for x in targets}!={'launcher','torchrun'} or len(targets)!=2:
        p.error('exactly launcher and torchrun targets required')
    ids=[x.pid for x in targets]+[x.identity.pid for x in watches]
    if len(set(ids))!=len(ids) or os.getpid() in ids: p.error('process identities must be distinct from supervisor')
    parent=args.log.parent.resolve(strict=True)
    paths=[args.abort_file,args.stop_file]+[w.path for w in watches]
    if not parent.is_relative_to(Path('/tmp').resolve()) or any(x.parent.resolve(strict=True)!=parent for x in paths):
        p.error('all paths must share a resolved directory under /tmp')
    if args.stop_file.exists() or args.abort_file.exists(): p.error('stop/abort file already exists')
    guard=Supervisor(watches,targets,args.abort_file,args.stale_seconds,time.monotonic_ns())
    options=(args.final_run_id,args.final_output,args.final_stop_step,args.final_node,
             args.final_peer_host,args.final_peer_port,args.final_token_file)
    enabled=any(value is not None for value in options)
    peer=None
    active_guard=guard
    if enabled:
        if (any(value is None for value in options) or not re.fullmatch(r'[0-9a-f]{32}',args.final_run_id)
                or args.final_stop_step<1 or not 1024<=args.final_peer_port<=65535
                or not args.final_output.is_absolute() or not args.final_output.is_relative_to('/tmp')
                or not args.final_token_file.is_absolute() or not args.final_token_file.is_relative_to('/tmp')):
            p.error('complete and valid opt-in final-gate arguments are required')
        from final_peer import FinalPeer
        from final_grace import ExitGraceSupervisor
        torchrun=next(t for t in targets if t.name=='torchrun')
        peer=FinalPeer(output=args.final_output,registry=parent/'rank-identities.json',guard=torchrun,
            node=args.final_node,run_id=args.final_run_id,stop_step=args.final_stop_step,
            token_file=args.final_token_file,
            address=('0.0.0.0' if args.final_node==0 else args.final_peer_host,args.final_peer_port),
            peer_directory=parent/'final-peer')
        active_guard=ExitGraceSupervisor(guard,marker=args.final_output/'exit_phase_world16.json',
            run_id=args.final_run_id,stop_step=args.final_stop_step,hostname=socket.gethostname(),
            grace_seconds=args.final_grace_seconds,rank_identity_verified=peer.rank_verified,
            peer_verified=peer.verified,peer_digest=lambda:peer.accepted_sha)
        peer.start()
    with args.log.open('x',buffering=1) as out:
        while not args.stop_file.exists():
            now=time.monotonic_ns()
            try:
                # Check all monitors before accepting even a simultaneous job exit.
                # An observer that exits concurrently is ambiguous and fails closed.
                reason=(peer.error if peer is not None and peer.error else active_guard.check(now))
                if not reason and guard.training_done():
                    if peer is not None:
                        # A fast exit can occur before the periodic check admits the
                        # peer result. Validate it once now against the captured,
                        # already verified rank identities and unchanged marker.
                        check_finished_evidence(peer, args.final_output, args.final_run_id,
                                                args.final_stop_step, socket.gethostname())
                    out.write(json.dumps({'monotonic_ns':now,'wall_time_ns':time.time_ns(),
                                          'status':'torchrun-exited'})+'\n')
                    return 0
            except Exception as exc:
                reason=f'supervisor check failed: {type(exc).__name__}: {exc}'
            if reason:
                # Signal before any potentially blocking diagnostic I/O.
                results=guard.terminate_targets()
                out.write(json.dumps({'monotonic_ns':now,'wall_time_ns':time.time_ns(),
                                      'reason':reason,'targets':results})+'\n')
                return 1
            try:
                out.write(json.dumps({'monotonic_ns':now,'wall_time_ns':time.time_ns(),'status':'healthy',
                                      'sample_sizes':{name:value[0] for name,value in guard.last.items()}})+'\n')
            except OSError:
                guard.terminate_targets()
                raise
            emit_heartbeat(guard,sys.stdout)
            time.sleep(args.interval_seconds)
    return 0


if __name__=='__main__': raise SystemExit(main())
