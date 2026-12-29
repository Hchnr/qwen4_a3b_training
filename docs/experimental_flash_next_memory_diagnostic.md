# Experimental Flash-Next memory diagnostic

This separate diagnostic is for a fresh, bounded-optimizer memory investigation;
it is not a resumable training run or a production recipe. It is implemented
against local snapshot `8f09fd9` of concurrent, uncommitted shared work, based
on `0f1d110`; that snapshot is not an upstream baseline and must not be merged
or pushed as if it were the diagnostic change. Its file hashes are recorded in
`/share-mixed/project/eai_pwm/home/hcr/tmp/flash-next-memory-diag-snapshot-1229.json`.

The explicit mode requires `--memory-diagnostic --no-checkpoint`, a fresh
`--init` and independent `--import-proof`, an unused output directory and
`--stop-after-step 1` or `2`. It requires frozen-Engram Flash-Next, Megatron
FSDP and the opt-in bounded CPU optimizer. Rank zero creates the output
exclusively and writes `DIAGNOSTIC_NOT_RESUMABLE`; ordinary resume rejects that
marker. The bounded optimizer writes only per-rank progress events to
`<out>/cpu_optimizer_events/`, independent of a checkpoint path. A guarded
callback rejects checkpoint completion. Save/load/conversion and independent
parameter, activation, token-per-expert and gradient dump settings are refused;
the pinned native save and DCP entry points are also intercepted and fail
closed. Ordinary runs preserve their existing checkpoint requirement.

With the pinned native loop, an iteration-based exit runs the train-end callback
and then calls `sys.exit`; the surrounding Python `finally` closes telemetry
and the runtime. This behavior and the interception points are tied to the
pinned Megatron revision and must be re-audited if it changes. A process kill,
NCCL failure or full disk is not made recoverable by this mode. Small traces,
progress and model audits are still written, and additional I/O can affect
execution and memory pressure; do not treat the result as a throughput or MFU
measurement.

CPU tests use the pinned module with fake native training and simulated events.
They check explicit arguments, rank-zero output creation logic, the resume
marker, event path, blocked save/completion entry points, and each unsupported
save setting. They do not prove that an actual 16-rank native run writes no
checkpoint, nor validate 180B capacity, optimizer correctness, restart, or
performance. No 180B job has been started from this branch. Review, freeze the
source and run a small native distributed diagnostic before considering it for
180B; do not push the concurrent-work snapshot branch.
