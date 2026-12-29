#!/usr/bin/env bash
set -u -o pipefail
proc_identity_read() {
    local line
    local -a fields
    { IFS= read -r line < "/proc/$1/stat"; } 2>/dev/null || return 1
    [[ "$line" == *") "* ]] || return 1
    read -r -a fields <<< "${line##*) }"
    (( ${#fields[@]} >= 20 )) || return 1
    [[ "${fields[19]}" =~ ^[0-9]+$ ]] || return 1
    printf '%s %s\n' "${fields[0]}" "${fields[19]}"
}
proc_start() {
    local state start
    read -r state start < <(proc_identity_read "$1") || return 1
    [[ "$state" != Z && "$state" != X && "$state" != x ]] || return 1
    printf '%s' "$start"
}
proc_identity_alive() {
    local state start
    read -r state start < <(proc_identity_read "$1") || return 1
    [[ "$state" != Z && "$state" != X && "$state" != x && "$start" == "$2" ]] || return 1
    kill -0 "$1" 2>/dev/null
}

run=$1 node=$2 peer_host=$3 port=$4
peer=$((1-node))
read -r token < "$run/token"
/usr/bin/python3 "$run/peer_watch.py" --node "$node" --peer-node "$peer" --token "$token" --listen-port "$port" --peer-host "$peer_host" --peer-port "$port" --parent-pid "$$" --ready-file "$run/ready" --interval .2 --socket-timeout .5 --startup-timeout 20 --failure-timeout 3 > "$run/peer.log" 2>&1 &
peer_pid=$!
peer_start=$(proc_start "$peer_pid") || exit 2
printf '%s %s\n' "$peer_pid" "$peer_start" > "$run/peer.identity"
target_pid=
cleanup() { if [ -n "$target_pid" ]; then kill -TERM "$target_pid" 2>/dev/null || true; wait "$target_pid" 2>/dev/null || true; fi; kill -TERM "$peer_pid" 2>/dev/null || true; wait "$peer_pid" 2>/dev/null || true; }
trap cleanup EXIT
for _ in $(seq 1 200); do
  [ -f "$run/ready" ] && break
  proc_identity_alive "$peer_pid" "$peer_start" || { echo 'peer failed before ready'; exit 2; }
  sleep .1
done
[ -f "$run/ready" ] || { echo 'peer timeout before ready'; exit 2; }
sleep 45 &
target_pid=$!
printf '%s\n' "$target_pid" > "$run/target.pid"
printf 'READY\n' > "$run/harness.ready"
while kill -0 "$target_pid" 2>/dev/null; do
  if ! proc_identity_alive "$peer_pid" "$peer_start"; then
    echo 'TCP peer watchdog exited; stopping only test-owned target'
    kill -TERM "$target_pid" 2>/dev/null || true
    wait "$target_pid"; target_rc=$?; target_pid=
    printf 'PASS target_exit=%s\n' "$target_rc"
    exit 0
  fi
  sleep .1
done
echo 'test target exited before peer incident'
exit 2
