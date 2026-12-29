# Flash-Next host-offset validation experiment

`QWEN_FLASH_HOST_OFFSETS=1` opts in to retaining the original CPU copy of
Action58 packed offsets for Flash-Next's per-forward metadata validation.
Default `0` preserves the existing device-to-host validation path. This does
not enable the separate packed GDN optimization.

The CPU mirror is accepted only for the original offset tensor with unchanged
tensor and mirror version counters, identity-bound metadata, matching shape,
dtype, device and token count. Modified, foreign, absent and inference metadata
falls back to the ordinary strict device read. While `torch.compile` is tracing,
the metadata helper also falls back. Both Q and KV offsets are checked, whether
they are the same tensor or separate tensors.

Tensor version counters do not detect arbitrary `.data` mutation or writes via
raw pointers; a caller able to tamper with those or forge internal metadata is
outside this experiment's trust model. The model input pipeline must own the
offsets and not mutate them through such bypasses. An accepted CPU mirror is
not a cryptographic integrity check.

`tests/experimental/test_flash_host_offsets_cpu.py` loads the actual packing
and validation functions with a minimal Megatron container stub. Its CPU tests
cover opt-out, shared/separate offsets, malformed/foreign metadata, both mirror
and tensor in-place mutation, inference, tracing fallback, a `torch.compile`
eager-backend smoke, the actual forward-step retention flag, and existing GDN
helper semantics. No CUDA, FSDP, NCCL, production graph capture, throughput,
MFU, or checkpoint/resume validation is implied. CPU compilation may graph
break and is not evidence of a full static graph.

To test against the actual QSA v6 snapshot, apply only the three-file patch
for `packing.py`, `flash_next/forward_step.py`, and `flash_next/vl_model.py`;
do not replace the latter file from a different branch because v6 uses distinct
runtime-audit hooks. Verify exact per-file source hashes, keep all other recipe
settings and data identical, and compare windowed measured throughput/MFU
only after GPU correctness, two-node distributed training, cleanup and trace
integrity checks. No end-to-end performance result is known for this candidate.
