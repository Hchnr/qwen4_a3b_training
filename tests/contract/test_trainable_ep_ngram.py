"""Compare distributed lookup and owner gradients to an unsharded Engram table."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_trainable_ep_lookup_matches_unsharded_embedding():
    pytest.importorskip("torch")
    subprocess.run([
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
        str(Path(__file__).resolve()),
    ], env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}, check=True, timeout=90)


def _run_distributed():
    import torch
    import torch.distributed as dist

    from qwen4_train.megatron.ep_ngram import trainable_lookup

    dist.init_process_group("gloo")
    try:
        rank = dist.get_rank()
        weights = torch.arange(24, dtype=torch.float32).view(8, 3) / 10
        observed_rows = []
        embedding = SimpleNamespace(
            ep_group=dist.group.WORLD, ep_size=2, local_num_embeddings=4, embedding_dim=3,
            weight=torch.nn.Parameter(weights[4 * rank:4 * (rank + 1)].clone()),
            _observe_training_rows=lambda rows: observed_rows.append(rows.tolist()),
        )
        # Rank 0 receives no requests in the first microbatch. The second includes repeats and both owners.
        batches = [
            [torch.tensor([[4, 7, 7]]), torch.tensor([[6, 4]])],
            [torch.tensor([[3, 7]]), torch.tensor([[0, 3, 2]])],
        ]
        reference = weights.clone().requires_grad_()
        for request_by_rank in batches:
            actual = trainable_lookup(embedding, request_by_rank[rank])
            torch.testing.assert_close(actual, reference[request_by_rank[rank]])
            (actual.square().sum() * (rank + 1)).backward()
            sum(reference[ids].square().sum() * (owner + 1)
                for owner, ids in enumerate(request_by_rank)).backward()
            expected = [row % 4 for ids in request_by_rank for row in ids.flatten().tolist()
                        if row // 4 == rank]
            assert observed_rows[-1] == expected
        torch.testing.assert_close(embedding.weight.grad, reference.grad[4 * rank:4 * (rank + 1)])
        torch.optim.AdamW([embedding.weight], lr=0.1).step()
        torch.optim.AdamW([reference], lr=0.1).step()
        torch.testing.assert_close(embedding.weight, reference[4 * rank:4 * (rank + 1)])
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    _run_distributed()
