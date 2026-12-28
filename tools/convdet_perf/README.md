# Causal-conv deterministic performance cost

This is a same-node, sequential OFF→ON 24-step diagnostic using the original core22/attn4 recipe, same source, init, and input configuration. OFF strictly unsets `CAUSAL_CONV1D_DETERMINISTIC`; ON sets it to `1` before ranks launch. Both keep PyTorch global deterministic disabled, checked at startup and each step boundary, and all other runner settings match. Do not mutate environment mid-process. The outer controller holds the shared node lock across both lanes and checks for CUDA compute processes before each. A failed lane or audit stops the pair; outputs and logs stay node-local. Coordinate GPU and shared-storage activity before launch.

Each lane checks source and extension hashes, performs the existing training integrity audit and trace-based 24-step effective-MFU audit (steps 5–24, 989.4 BF16 TFLOP/s per H100). The pair comparison rejects different source/config, packages, initial parameter **probes**, or any recorded original-pack trace fingerprint. These performance traces do not prove byte-exact equality of all image pixels or every initial parameter; the separate full-capture diagnostic is required for that stronger claim. The pair is a timing observation and is not a numerical-equivalence gate. Record zero/nonzero per-rank allocation retries and any competing I/O, and repeat isolated if necessary.

```bash
b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
rev=FULL_COMMIT_HASH
export BF16_PY="$b/runtime-recovery-1741/venv/bin/python"
export QWEN35_GATE_GIT_REPO=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-convdet-performance-1229
bash "$b/src-$rev/tools/convdet_perf/run_pair.sh" "$rev" UNIQUE_PREFIX
```
