# Strict router audit: isolated GA4 v6 candidate

Prepared only; do not start before the already queued 4K job completes and the
resource-owning launcher assigns both nodes. This candidate is based on the
actual GA4 QSA v6 snapshot, not the older serial or double-buffer source. Each
node has `/tmp/flash-router-ga4-v6-strict-e97a634`, with no pre-existing token,
admission, or diagnostic-node output. The entire source-manifest comparison to
v6 has exactly one changed file: `src/qwen_sft/megatron/callbacks.py`, patched
with `/tmp/flash-router-strict-methods.patch` (SHA256
`83eb23b84e31ce730b72bdde6208e562fab2c14dc38c910a922243d648a383e6`).

| Artifact | SHA256 |
| --- | --- |
| v6 baseline source manifest | `05f91ec96b7e22dfb02cc5f32b5d00597f970477bc26586c68e2822dcfa4bf51` |
| candidate source manifest | `d89bd61f15be95980242954f37078256ecc71d482e650c5a3694e637ddbf20a3` |
| candidate callbacks | `974811c3d0bcf7b78fcecf92dfdb5b4a5d0a014e7380c767389276a0b6d26a72` |
| GA4 config, identical to v6 | `684d7a240945abfeeb9958f15119e26ae797eacd0568f1057966a713bdfd108b` |
| node-local external snapshot helper | `80170097c269b936fc4ab206a9bc4f86e0ef54d1b2308af13adeed3187780a4d` |

Both nodes passed `sha256sum -c`, GA data admission and CPU model import proof,
including QSA implicit-dense mode 1 and the 10–59 window. On master, pinned
Megatron callback/Gloo tests passed 8, with 3 skips: one fixed-width compact
compensation is mathematically impossible and two legacy tests require an
extra opt-in; the standalone actual-method CPU contract passed 10. No GPU,
real torchrun, gradient-equivalence, or throughput result has been tested for
this candidate. Each QSA run remains 2K, GA4/GBS64/MBS1, EP8/EDP2, BF16,
Action58 sources 27/30/52, frozen Engram, full router and per-step MFU audit.
The v6 baseline itself and this candidate use QSA mode 1. Use fresh runs with
matching initial weights, data and total horizon; compare complete successful
steps and both-node identities. A/B may be affected by numerical nondeterminism.

After the other jobs finish, recheck both nodes, identity, GPU/memory resources,
free ports and fresh baseline/audit paths. The launcher independently repeats
resource, source, data, model proof and authenticated peer admission twice.
Use a *new*, identical 64-lowercase-hex peer token in two node-local regular
files mode 0600; do not print it or reuse the v6 token. The commands below are
run separately on the corresponding nodes under a process owner that collects
both exit codes. Node 0 must enter before node 1. Select another free port if
39517 through 39521 is occupied. Do not modify safety guards or interpret a
local output as two-node success.

```sh
run=/tmp/flash-router-ga4-v6-strict-e97a634
initial=/share-mixed/project/eai_pwm/home/hcr/repos/qwen4_a3b_training/outputs/flash-next.bbCEKuZ4/runs/flash-next-180b-unverified.8Xvj5GX3
python=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python
# node is 0 on master, 1 on worker. Set this explicitly before execution.
/usr/bin/python3 "$run/launcher.py" \
  --run "$run" \
  --audit /tmp/flash-integrated-ga4-qsa-v6/ga-audit \
  --baseline /tmp/flash-integrated-ga4-qsa-v6/baseline-audit \
  --init "$initial/checkpoint" --proof "$initial/verified-import-proof.json" \
  --python "$python" --hf-source /share-mixed/project/eai_pwm/models/Qwen3.8-Flash-Next--de4b8e4 \
  --session ga4-routerstrict-v1 --source-sha256 d89bd61f15be95980242954f37078256ecc71d482e650c5a3694e637ddbf20a3 \
  --ga-source-sha256 685a8c16a2dc0ee4f5e23420dcce72477a09b69c4d3402942cc410890d391eb2 \
  --ga-node0-sha256 50698765c25be89e0dc239606efa408c8a924c40b072413bf61ec25deea38c75 \
  --ga-node1-sha256 c95581be049af76c1b614caa4c87236420209d19066b9281130629a4f252ad35 \
  --baseline-sha256 bbdf76cd5fb89602ed2ac0d7c355d41c4fc64765a890ec0c8d9258787c72ca88 \
  --proof-sha256 ebe3a413a2a9410cd8caa89b7f97622c8f6bab86f75625f09622743eef5fee0b \
  --token-file "$run/diagnostic-peer-token" \
  --master-host job-7c3019b9-453e-4d8b-8cf6-21aa25efb70a-master-0 \
  --node "$node" --ga 4 --qsa-mode 1 --rendezvous-port 39517
```

From the controller, after starting both admitted nodes, run the read-only
step-2–5 collector; it never launches or signals training. It waits for all 16
ranks' trace, router and runtime audit records, validates their identities and
SHA, and invokes the existing estimator with no physical-token substitution.
Output is exclusive and timestamps are not a synchronized 50-step window.

```sh
/opt/venv/bin/python /tmp/flash-next-router-audit-1230/tools/flash_router_early_collect.py \
  --run /tmp/flash-router-ga4-v6-strict-e97a634 \
  --snapshot-script /tmp/flash-router-ga4-strict-e97a634/tools/flash_router_early_snapshot.py \
  --host root@172.24.142.49 --host root@172.24.245.158 \
  --model-config /share-mixed/project/eai_pwm/home/hcr/tmp/flash-mfu-est-1230.fJwdwuIq/inputs/model/config.json \
  --weight-shapes /share-mixed/project/eai_pwm/home/hcr/tmp/flash-mfu-est-1230.fJwdwuIq/inputs/model/weight_shapes.json \
  --estimator /tmp/flash-mfu-window-git-1230/tools/estimate_flash_mfu_window.py \
  --estimator-src /tmp/flash-mfu-window-git-1230/src \
  --expected-manifest-sha256 d89bd61f15be95980242954f37078256ecc71d482e650c5a3694e637ddbf20a3 \
  --output /tmp/flash-router-v6-strict-step2-5 --timeout 1200
```

The collector passed an offline end-to-end test using preserved 16-rank GA4
traces and simulated SSH. Step 2–5 MFU is an assumption-based early estimate;
only a completed, authenticated 50-update 10–59 window supports comparison
with v6's corresponding provisional figure. A completed window is not proof of
normal exit or checkpoint validity. Retain per-rank logs, hashes, peer and
watchdog evidence; report failures and do not silently retry.
