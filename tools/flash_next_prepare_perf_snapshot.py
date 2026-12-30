"""Create an isolated, not-launched CE64 diagnostic snapshot with a host probe.

Only the torchrun entry in the node launcher is changed; the audited model,
configuration, no-save options, data gate and monitoring scripts are copied
byte-for-byte. The new source manifest binds the changed launcher and probe.
Existing admission markers, peer credentials, output and process state are not
copied. Both nodes still require fresh admission and a fresh token before use.
"""
import argparse
import hashlib
from pathlib import Path
import shutil


ORIGINAL = '    -m qwen_sft.train --config "$run/$config_relative" \\\n'
REPLACEMENT = '    "$run/tools/flash_next_perf_probe.py" --config "$run/$config_relative" \\\n'
COPY_ORIGINAL = '       "$run/peer_watch.py" "$run/progress_watch.py" "$activity_dir/" || exit 2\n'
COPY_TEARDOWN = ('       "$run/peer_watch.py" "$run/progress_watch.py" \\\n'
                 '       "$run/tools/flash_next_teardown_guard.py" '
                 '"$run/tools/flash_next_teardown_supervisor.py" "$activity_dir/" || exit 2\n')
SUPERVISOR_ORIGINAL = '    coproc LOCAL_SUPERVISOR { exec "$control_python" "$activity_dir/local_supervisor.py" \\\n'
SUPERVISOR_TEARDOWN = ('    coproc LOCAL_SUPERVISOR { exec "$control_python" "$activity_dir/flash_next_teardown_supervisor.py" \\\n'
                       '      --completion-dir "$FLASH_PERF_OUTPUT/teardown" --trace-dir "$train_output/trace" \\\n'
                       '      --node "$node" --final-step "$diagnostic_steps" --teardown-grace-seconds 120 \\\n'
                       '      --teardown-events "$activity_dir/teardown-grace.jsonl" \\\n')
DIAGNOSTIC_ORIGINAL = 'diagnostic_steps=${9:-}\n'
DIAGNOSTIC_TEARDOWN = (DIAGNOSTIC_ORIGINAL +
    'if [ "$stage" != diagnostic ] || [ "$diagnostic_steps" != 12 ] '
    '|| [ "${FLASH_PERF_TEARDOWN:-0}" != 1 ] || [ -z "${FLASH_PERF_OUTPUT:-}" ] '
    '|| [ ! -d "$FLASH_PERF_OUTPUT/teardown" ]; then\n'
    "    echo 'teardown wrapper requires the explicit 12-step node-local diagnostic' >&2; exit 2\n"
    'fi\n')
STRICT_INIT_ORIGINAL = 'supervisor_pid=\nactivity_dir=\n'
STRICT_INIT = ('supervisor_pid=\nsupervisor_failed=0\nsupervisor_reaped=0\n'
               'supervisor_rc=255\nactivity_dir=\n')
STRICT_START_ORIGINAL = '    supervisor_pid=$LOCAL_SUPERVISOR_PID\n    supervisor_fd=${LOCAL_SUPERVISOR[0]}\n'
STRICT_START = ('    supervisor_pid=$LOCAL_SUPERVISOR_PID\n'
                '    supervisor_start=$(proc_start "$supervisor_pid") || { kill -TERM "$job_pid" 2>/dev/null || true; exit 2; }\n'
                '    supervisor_fd=${LOCAL_SUPERVISOR[0]}\n')
STRICT_REAP_ORIGINAL = '            supervisor_rc=$?\n            supervisor_pid=\n'
STRICT_REAP = '            supervisor_rc=$?\n            supervisor_reaped=1\n            supervisor_pid=\n'
STRICT_COPY_ORIGINAL = '''            # Keep local evidence even if the best-effort NFS archive hangs.
            cp -a -- "$activity_dir" "$node_dir/local-diagnostics" </dev/null >/dev/null 2>&1 &
            if [ -n "$local_output_parent" ]; then
                cp -a -- "$local_output_parent" "$node_dir/local-training" </dev/null >/dev/null 2>&1 &
            fi
'''
STRICT_COPY = '            # Preserve node-local evidence; collect it after the launcher exits.\n            :\n'
STRICT_FINISH_ORIGINAL = 'wait "$job_pid"\nrc=$?\njob_pid=\nexit "$rc"\n'
STRICT_FINISH = '''wait "$job_pid"
rc=$?
job_pid=
if [ "$stage" = diagnostic ]; then
    printf '%s\\n' "$rc" > "$activity_dir/torchrun-wrapper.exit" || exit 1
    if [ "$supervisor_reaped" -eq 0 ]; then
        deadline=$((SECONDS + 30))
        while proc_identity_alive "$supervisor_pid" "$supervisor_start" && [ "$SECONDS" -lt "$deadline" ]; do
            sleep 1
        done
        if proc_identity_alive "$supervisor_pid" "$supervisor_start"; then
            supervisor_failed=1
            printf '%s\\n' 'supervisor failed to finish after torchrun exit' >> "$activity_dir/launcher-events.log"
            kill -TERM "$supervisor_pid" 2>/dev/null || true
            deadline=$((SECONDS + 5))
            while proc_identity_alive "$supervisor_pid" "$supervisor_start" && [ "$SECONDS" -lt "$deadline" ]; do
                sleep 1
            done
            if proc_identity_alive "$supervisor_pid" "$supervisor_start"; then
                kill -KILL "$supervisor_pid" 2>/dev/null || true
            fi
        fi
        if proc_identity_alive "$supervisor_pid" "$supervisor_start"; then
            # Do not block forever on an uninterruptible child; the outer
            # subreaper must report whether it could drain the process tree.
            supervisor_rc=124
        else
            wait "$supervisor_pid"
            supervisor_rc=$?
        fi
        supervisor_reaped=1
        supervisor_pid=
    fi
    printf '%s\\n' "$supervisor_rc" > "$activity_dir/supervisor.exit" || exit 1
    memory_stop_state=already-exited
    if proc_identity_alive "$monitor_pid" "$monitor_start"; then
        if (set -C; : > "$activity_dir/memory.stop") 2>/dev/null; then
            memory_stop_state=requested
        else
            memory_stop_state=stop-file-failed
        fi
    fi
    gpu_stop_state=already-exited
    if proc_identity_alive "$gpu_observer_pid" "$gpu_start"; then
        if (set -C; : > "$activity_dir/gpu.stop") 2>/dev/null; then
            gpu_stop_state=requested
        else
            gpu_stop_state=stop-file-failed
        fi
    fi
    deadline=$((SECONDS + 15))
    while proc_identity_alive "$gpu_observer_pid" "$gpu_start" && [ "$SECONDS" -lt "$deadline" ]; do
        sleep 1
    done
    if proc_identity_alive "$gpu_observer_pid" "$gpu_start"; then
        # The outer subreaper will handle this child without signalling a PID
        # that could be recycled; the run cannot be accepted as successful.
        gpu_exit=124
        gpu_stop_state=timeout
    else
        wait "$gpu_observer_pid"
        gpu_exit=$?
    fi
    gpu_observer_pid=
    printf '%s\\n' "$gpu_exit" > "$activity_dir/gpu-observer.exit" || exit 1
    printf '%s\\n' "$gpu_stop_state" > "$activity_dir/gpu-observer.stop" || exit 1
    deadline=$((SECONDS + 15))
    while proc_identity_alive "$monitor_pid" "$monitor_start" && [ "$SECONDS" -lt "$deadline" ]; do
        sleep 1
    done
    if proc_identity_alive "$monitor_pid" "$monitor_start"; then
        memory_exit=124
        memory_stop_state=timeout
    else
        wait "$monitor_pid"
        memory_exit=$?
    fi
    monitor_pid=
    printf '%s\\n' "$memory_exit" > "$activity_dir/memory-observer.exit" || exit 1
    printf '%s\\n' "$memory_stop_state" > "$activity_dir/memory-observer.stop" || exit 1
    deadline=$((SECONDS + 25))
    while proc_identity_alive "$progress_watch_pid" "$progress_start" && [ "$SECONDS" -lt "$deadline" ]; do
        sleep 1
    done
    if proc_identity_alive "$progress_watch_pid" "$progress_start"; then
        progress_exit=124
    else
        wait "$progress_watch_pid"
        progress_exit=$?
    fi
    progress_watch_pid=
    printf '%s\\n' "$progress_exit" > "$activity_dir/progress-observer.exit" || exit 1
    /usr/bin/python3 "$run/tools/flash_next_terminal_evidence.py" --activity "$activity_dir" \\
        --supervisor-exit "$supervisor_rc" --child-exit "$rc" > "$activity_dir/terminal-validation.json" || supervisor_failed=1
    if [ "$supervisor_failed" -ne 0 ] && [ "$rc" -eq 0 ]; then rc=1; fi
fi
exit "$rc"
'''
GPU_OBSERVER_ORIGINAL = '    "$control_python" "$activity_dir/gpu_observer.py" --output "$activity_dir/gpu.jsonl" \\\n'
GPU_OBSERVER_OVERLAP = ('    "$control_python" "$activity_dir/flash_next_overlap_gpu_observer.py" '
                        '--collision-events "$activity_dir/gpu-collision.json" '
                        '--output "$activity_dir/gpu.jsonl" \\\n')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare(base, target, probe, expected_manifest_sha, *, teardown_guard=None, teardown_supervisor=None,
            terminal_checker=None, overlap_observer=None):
    base, target, probe = map(Path, (base, target, probe))
    if not base.is_absolute() or not target.is_absolute() or not probe.is_absolute():
        raise ValueError('all paths must be absolute')
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    if (teardown_guard is None) != (teardown_supervisor is None):
        raise ValueError('both teardown scripts are required together')
    if terminal_checker is not None and teardown_guard is None:
        raise ValueError('strict terminal checks require teardown supervision')
    if overlap_observer is not None and terminal_checker is None:
        raise ValueError('overlap observer requires strict terminal checks')
    manifest = (base / 'source.sha256').read_bytes()
    if sha(manifest) != expected_manifest_sha:
        raise ValueError('source manifest hash changed')
    entries = {}
    for line in manifest.decode().splitlines():
        digest, sep, name = line.partition('  ')
        rel = Path(name)
        if (not sep or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest)
                or rel.is_absolute() or '..' in rel.parts or name in entries):
            raise ValueError(f'invalid manifest entry: {name}')
        entries[name] = digest
    if 'tools/flash_next_perf_probe.py' in entries or 'train_node.sh' not in entries:
        raise ValueError('unexpected existing probe or missing launcher')
    probe_bytes = probe.read_bytes()
    target.mkdir(parents=True, mode=0o700)
    for name, digest in entries.items():
        source = base / name
        if source.is_symlink() or not source.is_file():
            raise ValueError(f'missing or unsafe snapshot file: {name}')
        data = source.read_bytes()
        if sha(data) != digest:
            raise ValueError(f'snapshot source hash mismatch: {name}')
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if name == 'train_node.sh':
            text = data.decode()
            if text.count(ORIGINAL) != 1:
                raise ValueError('unexpected torchrun entry')
            data = text.replace(ORIGINAL, REPLACEMENT, 1).encode()
            if teardown_guard is not None:
                text = data.decode()
                for before, after in ((COPY_ORIGINAL, COPY_TEARDOWN),
                                      (SUPERVISOR_ORIGINAL, SUPERVISOR_TEARDOWN),
                                      (DIAGNOSTIC_ORIGINAL, DIAGNOSTIC_TEARDOWN)):
                    if text.count(before) != 1:
                        raise ValueError('unexpected launcher supervision contract')
                    text = text.replace(before, after, 1)
                if terminal_checker is not None:
                    for before, after in ((STRICT_INIT_ORIGINAL, STRICT_INIT),
                                          (STRICT_START_ORIGINAL, STRICT_START),
                                          (STRICT_REAP_ORIGINAL, STRICT_REAP),
                                          (STRICT_COPY_ORIGINAL, STRICT_COPY),
                                          (STRICT_FINISH_ORIGINAL, STRICT_FINISH)):
                        if text.count(before) != 1:
                            raise ValueError('unexpected strict launcher contract')
                        text = text.replace(before, after, 1)
                    for indent, line in (('            ', "'local supervisor failed'"),
                                         ('            ', "'TCP peer watchdog exited'"),
                                         ('                ', "'invalid local supervisor heartbeat'"),
                                         ('                ', "'local supervisor heartbeat stale'")):
                        before = indent + "printf '%s\\n' " + line
                        if text.count(before) != 1:
                            raise ValueError('unexpected launcher watchdog event contract')
                        text = text.replace(before, indent + 'supervisor_failed=1\n' + before, 1)
                    if overlap_observer is not None:
                        before = '"$run/tools/flash_next_teardown_supervisor.py" "$activity_dir/"'
                        after = ('"$run/tools/flash_next_teardown_supervisor.py" '
                                 '"$run/tools/flash_next_overlap_gpu_observer.py" "$activity_dir/"')
                        if text.count(before) != 1 or text.count(GPU_OBSERVER_ORIGINAL) != 1:
                            raise ValueError('unexpected GPU observer contract')
                        text = text.replace(before, after, 1)
                        text = text.replace(GPU_OBSERVER_ORIGINAL, GPU_OBSERVER_OVERLAP, 1)
                data = text.encode()
            entries[name] = sha(data)
        destination.write_bytes(data)
        shutil.copymode(source, destination)
    name = 'tools/flash_next_perf_probe.py'
    destination = target / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(probe_bytes)
    entries[name] = sha(probe_bytes)
    for source, name in ((teardown_guard, 'tools/flash_next_teardown_guard.py'),
                         (teardown_supervisor, 'tools/flash_next_teardown_supervisor.py'),
                         (terminal_checker, 'tools/flash_next_terminal_evidence.py'),
                         (overlap_observer, 'tools/flash_next_overlap_gpu_observer.py')):
        if source is not None:
            if name in entries or not Path(source).is_absolute():
                raise ValueError('unexpected existing or non-absolute teardown script')
            contents = Path(source).read_bytes()
            (target / name).write_bytes(contents)
            entries[name] = sha(contents)
    new_manifest = ''.join(f'{digest}  {name}\n' for name, digest in sorted(entries.items())).encode()
    (target / 'source.sha256').write_bytes(new_manifest)
    # Marker written last. It proves preparation only, never resource admission.
    (target / 'PROBE_PREPARED_ONLY').write_text(
        f'base_manifest_sha256={expected_manifest_sha}\n'
        f'probe_sha256={sha(probe_bytes)}\n'
        f'new_manifest_sha256={sha(new_manifest)}\n'
        'not_authorized_to_start_without_fresh_admission\n'
    )
    return sha(new_manifest), sha(probe_bytes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True)
    parser.add_argument('--target', required=True)
    parser.add_argument('--probe', required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--teardown-guard')
    parser.add_argument('--teardown-supervisor')
    parser.add_argument('--terminal-checker')
    parser.add_argument('--overlap-observer')
    args = parser.parse_args()
    new_sha, probe_sha = prepare(args.base, args.target, args.probe, args.manifest_sha256,
                                 teardown_guard=args.teardown_guard, teardown_supervisor=args.teardown_supervisor,
                                 terminal_checker=args.terminal_checker, overlap_observer=args.overlap_observer)
    print(f'prepared_only manifest_sha256={new_sha} probe_sha256={probe_sha}')


if __name__ == '__main__':
    main()
