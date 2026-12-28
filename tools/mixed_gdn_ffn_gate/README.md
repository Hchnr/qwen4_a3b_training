# Mixed GDN core / retained FFN correctness gate

This gate is a prerequisite for investigating a future mixed recipe; it does not relax any production configuration guard. It requires two idle H100 GPUs, the pinned shared venv, PyTorch 2.12.0a0+0291f960b6, Megatron 5c5da125, FlashQLA 096bcfc and causal-conv1d v1.7.

Each DP rank constructs the 64-position native HybridStack checkpoint schedule with real TE/FlashQLA GDN layers at positions 0 and 60 and real native FFNs at 1 and 61; all other positions are parameter-free placeholders. The candidate retains FFN 61 with SwiGLU and norm replay, recomputes FFN 1, and selectively recomputes the cores of both GDN layers. Reference uses the identical real layers without checkpointing. Each actual layer is an FSDP2 unit; the language root is also FSDP2, and the model uses the production static torch.compile options. Both GDNs use the native packed host-offset metadata hook and original Action58 THD metadata constructor. Two DP ranks run three optimizer updates, each with GA3, three different packed document-boundary arrangements and both input and output gradient checks.

The check compares every microbatch output, input gradient and all real FSDP parameter gradients, as well as FP32 GPU master weights, AdamW first/second moments and BF16 weights after each optimizer update. It also changes other packed documents and requires the middle document's output, input gradient and every parameter gradient to remain unchanged. Numeric comparisons are exact and nonfinite values fail closed. The optimizer uses ordinary GPU FP32 masters and PyTorch AdamW, not the production TE compact-remainder storage path; this gate alone does not prove that path, a full 64-layer model, image encoders, a 24K allocation profile, or long-run convergence.

Run CPU-only checks first (master/worker system-site environment; never interfere with an active timed run):

    cd /share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-longer-pack-1229
    CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/src:/tmp/qwen4-kickoff-megatron" \
      /share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python \
      -m pytest -q tests/contract/test_qwen35_grouped_recompute.py tests/contract/test_qwen35_gdn_core_recompute.py tests/contract/test_qwen35_mixed_gdn_ffn_cuda.py

On an idle node, acquire the existing benchmark lock without deleting it; verify no foreign CUDA processes before this example. Set the source directory to the committed snapshot and the shared runtime path. Do not bypass the explicit env, world-size, GPU capability or correctness checks:

    b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
    repo=/path/to/committed/snapshot
    exec 9>/tmp/qwen35-bf16-PXjBhe/benchmark.lock
    flock -n 9
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
    cd "$repo"
    env -u RANK -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u WORLD_SIZE \
      -u MASTER_ADDR -u MASTER_PORT -u GROUP_RANK -u ROLE_RANK \
      -u ROLE_WORLD_SIZE -u PET_NNODES -u NODE_RANK \
      QWEN35_MIXED_GDN_FFN_CUDA_GATE=1 CUDA_VISIBLE_DEVICES=0,1 \
      OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
      PYTHONPATH="$b/causalconv-v170-torch212-sm90/site:$b/flashqla-source:/tmp/qwen4-kickoff-tilelang.RXWLxo:/tmp/qwen4-kickoff-megatron:$repo/src" \
      "$b/runtime-recovery-1741/venv/bin/python" -m torch.distributed.run \
      --standalone --nnodes=1 --nproc-per-node=2 \
      -m pytest -q -s tests/contract/test_qwen35_mixed_gdn_ffn_cuda.py \
      -k native_flashqla_mixed_replay_ga3_multistep_adam

Record the full log and both ranks' exit status. The native production guard must remain until GPU parity passes and a separate full-model multimodal check validates the actual planned configuration.
