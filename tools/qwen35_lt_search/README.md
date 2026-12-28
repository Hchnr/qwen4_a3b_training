# Qwen3.5 16,128-token BF16 cuBLASLt search (research gate)

This microbenchmark compares eight simultaneously active H100 ranks using the six dense FFN matrix multiplications, each against the native Transformer Engine general_gemm call. It does not modify the model or the shared venv. The result is **not** a training MFU or an end-to-end correctness claim.

Each PyTorch input is contiguous before transposition. The logical matrices and output shapes are:

| Projection | Operation | A × B → output | TE layout |
|---|---|---|---|
| fc1 | forward | [16128,4096] × [4096,24576] → [16128,24576] | TN |
| fc1 | input grad | [16128,24576] × [24576,4096] → [16128,4096] | NN |
| fc1 | weight grad | [24576,16128] × [16128,4096] → [24576,4096] | NT |
| fc2 | forward | [16128,12288] × [12288,4096] → [16128,4096] | TN |
| fc2 | input grad | [16128,4096] × [4096,12288] → [16128,12288] | NN |
| fc2 | weight grad | [4096,16128] × [16128,12288] → [4096,12288] | NT |

The earlier te_vs_torch_gemm.py used width 12288 as an output width for all three operations; that produces the transpose of the FC2 weight gradient and reverses the FC2 forward/dX labels. This implementation builds actual FC1 and FC2 weights separately. The matrix stride/view layout and TE TN/NN/NT conventions are derived from that existing probe; the running full training has **not yet been instrumented to prove that every TE invocation uses these same input/output layouts, a non-fused no-bias epilogue, or BF16 weight-gradient outputs**. Treat these six cases as candidate-representative, verify runtime metadata before integrating. FP32 wgrad outputs can be requested with --probe-fp32-wgrad; they are explicitly diagnostic and excluded from the weighted score. The operation has FP32 accumulation/scaling, alpha=1, beta=0, default (no-bias, no activation) epilogue.

The library requests up to 128 cuBLASLt heuristic candidates (up to 512 configurable), runs AlgoCheck, rejects unsupported candidates/workspaces, records all nine algorithm configuration attributes and numerical implementation flags, and requires identical candidate lists on all eight ranks. Default mode queries only the installed library's heuristics. The optional --enumerate-ids mode calls AlgoGetIds and AlgoInit, queries tile, stage, custom-option and CTA-swizzle capabilities, enumerates those combinations with split-K fixed at 1 and reduction NONE, and deduplicates all nine reported configuration fields against the heuristic list. AlgoCheck and a 32 MiB maximum workspace are enforced before inclusion; a deterministic seeded reservoir selects from additional legal configurations, with at most 128 total algorithms per shape. Unknown capability/configuration metadata, unexpected API status, a truncated ID list, more than 200,000 combinations, no new legal non-heuristic candidate, or rank disagreement aborts without scoring. Numerical implementation flags must prove BF16 input and FP32 accumulation; FP8/TF32 and unknown flags are rejected. This is a bounded subset, not an exhaustive algorithm search, and does not test split-K > 1. All device allocations and the workspace are preallocated. Each candidate is tested for finite values over its entire output and relative L2 against the full TE output in bounded FP32 chunks, plus FP32 sampled dot products and TE output over 256 deterministic elements on every rank; nonfinite, missing metadata, numerical error above 0.008, failed launch or differing rank lists aborts without writing a score. These GEMM checks are **not** full gradient or long-term training equivalence; follow with full tensor / native A-B / optimizer update and whole-model guards.

Every candidate, including TE, is measured with CUDA events; 8 ranks start together using a Gloo barrier. Candidate order is seeded random then reversed in the following round. Recorded p50/p95 are for the slowest rank in each measurement; source and binary SHA-256, CUDA, cuBLASLt and Torch versions, workspace, per-rank samples, algorithm IDs and errors are saved. The score assumes 128 calls per operation per optimizer step: 32 FFNs × GA4, with all FFN projections retained. Selection is based on minimum p50 among legal candidates and TE independently per operation. It is an **optimistic non-NCCL microbenchmark upper-bound estimate**, not an actual step speedup; statistically verify winning candidates, performance under NCCL contention and 24-step end-to-end training. Do not treat a score below approximately 300 ms/step as a demonstrated route to the requested >0.3 s gain.

## Compile and run CPU-only contract

    b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
    r=$b/work-cublaslt-search
    cd "$r"
    /usr/local/cuda/bin/nvcc -std=c++17 -O2 -shared -Xcompiler -fPIC \
      tools/qwen35_lt_search/lt_backend.cpp -lcublasLt -o /tmp/qwen35_lt_search.so
    CUDA_VISIBLE_DEVICES='' "$b/runtime-recovery-1741/venv/bin/python" \
      tools/qwen35_lt_search/bench.py --cpu-test --library /tmp/qwen35_lt_search.so

This tests actual dimensions via meta tensors, a smaller CPU transpose calculation, the compiled C++ layout planner, invalid-stride rejection, schedules, fixed configuration count, seeded reservoir/dedup and numeric-flag filters. It does not initialize CUDA or execute cuBLASLt on GPU.

A separate CPU-only fake cuBLAS interposition test exercises enumeration, nine metadata attributes, deduplication against heuristic algorithms, bounded sampling, expected unsupported combinations, workspace rejection, unsupported numeric flags, missing metadata, unexpected errors, and the no-new-candidate failure:

    /usr/local/cuda/bin/nvcc -std=c++17 -O2 -shared -Xcompiler -fPIC \
      tools/qwen35_lt_search/fake_cublaslt.cpp -o /tmp/qwen35_lt_fake.so
    LD_PRELOAD=/tmp/qwen35_lt_fake.so CUDA_VISIBLE_DEVICES='' \
      "$b/runtime-recovery-1741/venv/bin/python" \
      tools/qwen35_lt_search/test_fake_enum.py /tmp/qwen35_lt_search.so

The fake library is for the CPU test only and must never be preloaded for GPU benchmarking.

## GPU run only after explicit scheduling on a free eight-GPU node

The process below must be run on the target node; first check its other jobs and set the existing per-node benchmark lock. The library must be compiled on the target-compatible CUDA image as above. Choose a new unique output path: an existing output is never overwritten.

    mkdir -p /tmp/qwen35-bf16-PXjBhe
    exec 9>/tmp/qwen35-bf16-PXjBhe/benchmark.lock
    flock -n 9
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
    env -u RANK -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u WORLD_SIZE \
      -u MASTER_ADDR -u MASTER_PORT -u PET_NNODES -u NODE_RANK \
      -u GROUP_RANK -u ROLE_RANK -u ROLE_WORLD_SIZE \
      OMP_NUM_THREADS=2 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
      "$b/runtime-recovery-1741/venv/bin/python" -m torch.distributed.run \
      --standalone --nnodes=1 --nproc-per-node=8 \
      tools/qwen35_lt_search/bench.py --library /tmp/qwen35_lt_search.so \
      --output /tmp/qwen35-bf16-PXjBhe/lt-search-unique.json \
      --workspace-mib 32 --algorithms 128 --warmup 2 --repeats 6 \
      --enumerate-ids --search-seed 9231

Omit --enumerate-ids to reproduce the earlier heuristic-only 32 MiB screen; each shape then returned eight ID=66 / split-K=1 heuristics and the optimistic aggregate was 58.307 ms/step, not an end-to-end result. Inspect search_stats for returned IDs, combinations checked, legal candidates, duplicates, and sampled count. Different CUDA/cuBLASLt releases, hardware, or rank enumeration order are not assumed equivalent.

The CPU launch/barrier and 8-rank error checks are outside event times. This intentionally avoids silent single-rank failures but does not recreate training's concurrent NCCL streams or its launch/power behavior. More samples and independent repeated runs are needed before selecting any candidate.

## ID66 BF16 dynamic-range diagnostic (not a benchmark)

The H100 reports raw ID66's CUDA_R_16BF matrix descriptors with numerical flags 0x10202: HMMA, FP32 accumulator and INPUT_16F. NVIDIA's [CUDA 13.2 documentation](https://docs.nvidia.com/cuda/archive/13.2.0/cublas/index.html) describes INPUT_16F and INPUT_16BF separately as inner dot-product input types. The flag alone does not resolve the actual behavior of a particular dtype/configuration. The accepted BF16-only scoring filter remains unchanged.

The diagnostic constructs small synthetic BF16 forward matrices with both signs, including powers 2^16, 2^30, minimum BF16 normal 2^-126, and a signed cancellation case, scaled so the exact FP32 outputs remain finite. It compares all original AlgoCheck-passing ID66 heuristics to the exact analytical FP32 output and separately to the native TE output, across every output element, checking finite values. It does not time operations, exercise gradients or optimizer updates, or establish training equivalence. If ID66 is not a valid heuristic for any of the small shapes, it records INCONCLUSIVE rather than substituting an algorithm. The narrowly scoped backend entrypoint rejects normal scoring contexts, non-ID66 or wrong numerical flags, non-BF16 outputs, K other than 4096, M>1024, N>4096, unexpected strides and workspace >32 MiB.

CPU-only test: run bench.py --cpu-test and diagnose_id66_bf16_range.py --cpu-test with CUDA_VISIBLE_DEVICES empty; the fake-cuBLAS test additionally checks that normal/oversized contexts and FP8-flagged candidates cannot call the range probe. Schedule any GPU diagnostic separately under the node benchmark lock, with a unique output file, and record its result as a diagnostic only.
