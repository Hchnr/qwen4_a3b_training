# Experimental Transformer Engine opaque-API probe

This does **not** modify the shared venv. The pinned TE 2.22 source calls a
newer PyTorch `register_custom_class(..., typ="constant")` API. The pinned
PyTorch instead exposes `register_opaque_type(..., typ="value")` and requires
an `OpaqueBase` subclass. The builder checks source and binary SHA-256 digests,
copies the package and binary extensions to a new private directory, and
patches only its private `custom_op.py`. The probe only targets BF16. Mutable,
nested opaque, quantized, non-finite and negative-zero metadata are rejected: upstream's
cached hash combined with a nested mutable container is not a safe graph guard.
It does not enable FP8 or modify the production dependency.

CPU sanity (not a GPU or real-TE numeric proof):

    b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
    site=$b/runtime-recovery-1741/venv/lib/python3.12/site-packages
    python3 tools/te_opaque_probe/build_overlay.py --site "$site" --destination /tmp/te-overlay-unique
    CUDA_VISIBLE_DEVICES='' PYTHONPATH=/tmp/te-overlay-unique python3 tools/te_opaque_probe/cpu_gate.py --overlay /tmp/te-overlay-unique --backend inductor

GPU gate (exclusive two-H100 node; owner must check all GPUs/processes first):

    b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
    export BF16_PY=$b/runtime-recovery-1741/venv/bin/python
    bash tools/te_opaque_probe/run_gpu_gate.sh "$b/runtime-recovery-1741/te-opaque-gpu-gate-UNIQUE"

The script checks the existing benchmark lock without deleting it and verifies
that no GPU compute processes are active. It executes baseline and overlay in
separate processes, using two ranks, static TE module compilation, FSDP2,
GA4, checkpointing and three FP32-master GPU AdamW updates. Initial sharded
weights must match bitwise; each microbatch output and input gradient, and all
sharded gradients, updated parameters and Adam moments must match within 1.5%
relative L2 with a small absolute floor. The overlay must capture an actual TE
Linear custom-op graph node, not merely register the operator. Separately the
existing actual-size FlashQLA GDN projection/rematerialization/FSDP contract is
run in each lane with static TE projection compilation; it is an **intra-lane**
comparison, not cross-lane GDN parity. The SwiGLU FFN is a reduced subgraph,
and the gate does not verify the full 9B model, original input, convergence or
MFU. Failure must be investigated; no guard or tolerance may be disabled.
The baseline is allowed to have zero captured graphs because the unmodified
TE is expected to fall back to eager. The overlay must capture TE Linear.

The CPU gate uses `fullgraph=True` on a toy TE-framework custom op. Each GPU
lane separately probes real TE Linear with `fullgraph=True`, records either
PASS or the actual graph break, and checks output, input and weight gradients
if capture succeeds. The FSDP model gate uses the recipe's `fullgraph=False`
for TE modules and requires an actual TE custom-op node in the overlay graph;
it does **not** claim a whole model full graph. Performance must be evaluated
separately.
