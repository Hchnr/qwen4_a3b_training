"""Compare distributed lookup and owner gradients to an unsharded Engram table."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def _distributed_env(**settings):
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
           'STABLE_ENGRAM_BACKWARD': '0', **settings}
    for key in tuple(env):
        if key.startswith(('PET_', 'TORCHELASTIC_')) or key in {
            'RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE', 'GROUP_RANK',
            'ROLE_RANK', 'ROLE_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT',
        }:
            env.pop(key)
    return env


@pytest.mark.parametrize("deduplicate", (False, True))
@pytest.mark.parametrize("prefetch", (False, True))
def test_trainable_ep_lookup_matches_unsharded_embedding(deduplicate, prefetch):
    pytest.importorskip("torch")
    subprocess.run([
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
        str(Path(__file__).resolve()),
    ], env=_distributed_env(DEDUPLICATE_ENGRAM_REQUESTS=str(int(deduplicate)),
                           PREFETCH_ENGRAM_COUNTS=str(int(prefetch))), check=True, timeout=90)


@pytest.mark.parametrize("prefetch", (False, True))
def test_stable_deduplicated_ep_lookup_matches_unsharded_embedding(prefetch):
    pytest.importorskip("torch")
    subprocess.run([
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
        str(Path(__file__).resolve()),
    ], env=_distributed_env(DEDUPLICATE_ENGRAM_REQUESTS="1", STABLE_ENGRAM_BACKWARD="1",
                           PREFETCH_ENGRAM_COUNTS=str(int(prefetch))), check=True, timeout=90)


@pytest.mark.parametrize("deduplicate, count", [(True, 9), (True, -1), (False, -1)])
def test_invalid_engram_count_rejected_before_receive_allocation(deduplicate, count):
    torch = pytest.importorskip("torch")
    from qwen_sft.megatron.ep_ngram import _LookupPlan, trainable_lookup

    rows = torch.tensor([0, 1])
    plan = _LookupPlan(rows, rows, rows if deduplicate else None, torch.tensor([2, 0]),
                       torch.tensor([2, count]), None)
    embedding = SimpleNamespace(ep_size=2, local_num_embeddings=8,
                                _qwen_sft_prefetched_lookup=(rows, plan))
    with pytest.raises(RuntimeError, match=f"Invalid Engram receive count from peer 1: {count}"):
        trainable_lookup(embedding, rows)


@pytest.mark.parametrize("ineligible", ("missing_ddp", "zero_out_wgrad", "__fsdp_param__"))
def test_compact_wgrad_uses_ordinary_autograd_for_ineligible_weights(ineligible):
    torch = pytest.importorskip("torch")
    from qwen_sft.megatron.ep_ngram import trainable_lookup

    weight = torch.nn.Parameter(torch.arange(24).reshape(8, 3).bfloat16())
    if ineligible != "missing_ddp":
        weight.main_grad = torch.zeros_like(weight, dtype=torch.float32)
        weight.grad_added_to_main_grad = False
        setattr(weight, ineligible, True)
    embedding = SimpleNamespace(ep_size=1, weight=weight, _qwen_sft_fused_wgrad=True)
    requests = torch.tensor([[1, 7, 1]])
    output = trainable_lookup(embedding, requests)
    output.sum().backward()
    reference = weight.detach().clone().requires_grad_()
    torch.nn.functional.embedding(requests, reference).sum().backward()
    assert torch.equal(weight.grad, reference.grad)
    assert not getattr(weight, "grad_added_to_main_grad", False)
    if ineligible != "missing_ddp":
        assert not torch.count_nonzero(weight.main_grad)


def _check_compact_ddp_grad(rank):
    import torch
    import torch.distributed as dist

    from qwen_sft.megatron.ep_ngram import trainable_lookup

    def embedding(fused_wgrad):
        weight = torch.nn.Parameter(torch.arange(-12, 12).reshape(8, 3).bfloat16() / 10)
        weight.main_grad = torch.zeros_like(weight, dtype=torch.float32)
        weight.grad_added_to_main_grad = False
        result = SimpleNamespace(
            ep_group=dist.group.WORLD, ep_size=2, local_num_embeddings=8, embedding_dim=3,
            weight=weight, _qwen_sft_fused_wgrad=fused_wgrad, ddp_hook_calls=0,
        )

        def accumulate(*_):
            result.ddp_hook_calls += 1
            if weight.grad is not None and not weight.grad_added_to_main_grad:
                weight.main_grad.add_(weight.grad)
            weight.grad = None

        # Megatron DDP registers its post-hook on this AccumulateGrad node.
        result.accumulator = weight.expand_as(weight).grad_fn.next_functions[0][0]
        result.accumulator.register_hook(accumulate)
        return result

    dense, compact = embedding(False), embedding(True)
    # Both ranks send only to owner 1 in the first microbatch. The next sends
    # more than 8K requests and repeats several rows across both ranks.
    first = torch.tensor([[8, 9, 8]] if rank == 0 else [[11, 15, 11]])
    second = torch.tensor([[2, 7, 8, 1, 8], [6, 1, 4, 8, 10]]).repeat(1000, 1)
    third = torch.tensor([[1, 2, 2, 7], [9, 1, 6, 2]]).t()
    random = torch.Generator().manual_seed(58 + rank)
    for step, ids in enumerate((first, second, third), start=1):
        baseline = trainable_lookup(dense, ids)
        result = trainable_lookup(compact, ids)
        assert torch.equal(result, baseline)
        grad = torch.randn(result.shape, generator=random).bfloat16()
        baseline.backward(grad)
        result.backward(grad)
        assert dense.ddp_hook_calls == compact.ddp_hook_calls == step
        assert compact.weight.grad_added_to_main_grad
        assert not dense.weight.grad_added_to_main_grad
        assert compact.weight.grad is None and dense.weight.grad is None
        assert torch.equal(compact.weight.main_grad, dense.weight.main_grad)


def _run_distributed():
    import torch
    import torch.distributed as dist

    from qwen_sft.megatron.ep_ngram import prefetch_engram_counts, trainable_lookup

    dist.init_process_group("gloo")
    try:
        rank = dist.get_rank()
        deduplicate = os.environ.get("DEDUPLICATE_ENGRAM_REQUESTS") == "1"
        prefetch = os.environ.get("PREFETCH_ENGRAM_COUNTS") == "1"
        weights = torch.arange(24, dtype=torch.float32).view(8, 3) / 10
        observed_rows = []
        embedding = SimpleNamespace(
            ep_group=dist.group.WORLD, ep_size=2, local_num_embeddings=4, embedding_dim=3,
            weight=torch.nn.Parameter(weights[4 * rank:4 * (rank + 1)].clone()),
            _observe_training_rows=lambda rows: observed_rows.append(rows.tolist()),
            _qwen_sft_deduplicate_requests=deduplicate,
        )
        if os.environ.get("STABLE_ENGRAM_BACKWARD") == "1":
            from qwen_sft.megatron.stable_engram_select import set_stable_engram_reduction

            set_stable_engram_reduction(embedding, True)
        boundaries = torch.tensor([0, 1])
        packed = SimpleNamespace(qkv_format="thd", cu_seqlens_q_padded=None, cu_seqlens_q=boundaries)
        ple = SimpleNamespace(ple_embedding=SimpleNamespace(ngram_embedding=embedding))

        def prepare(ids, cu_seqlens):
            assert cu_seqlens is boundaries
            ple._ngram_ids = ids.clone()

        ple.prepare = prepare

        class PackedVisionLanguageModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.language_model = SimpleNamespace(
                    decoder=SimpleNamespace(layers=[SimpleNamespace(per_layer_embedding=ple)]),
                )

            def forward(self, input_ids, *, packed_seq_params):
                prepared = ple._ngram_ids
                plan = embedding._qwen_sft_prefetched_lookup[1]
                assert plan.work is not None
                ple.prepare(input_ids, packed_seq_params.cu_seqlens_q)
                assert ple._ngram_ids is prepared
                with torch.no_grad():
                    first = trainable_lookup(embedding, prepared)
                actual = trainable_lookup(embedding, prepared)
                assert embedding._qwen_sft_prefetched_lookup[1] is plan
                torch.testing.assert_close(first, actual)
                return actual

        model = PackedVisionLanguageModel()
        if prefetch:
            prefetch_engram_counts([model])
        # Rank 0 receives no requests in the first microbatch. The second includes repeats and both owners.
        batches = [
            [torch.tensor([[4, 7, 7]]), torch.tensor([[6, 4]])],
            [torch.tensor([[3, 7]]), torch.tensor([[0, 3, 2]])],
        ]
        reference = weights.clone().requires_grad_()
        for request_by_rank in batches:
            ids = request_by_rank[rank]
            if prefetch:
                actual = model(input_ids=ids, packed_seq_params=packed)
            else:
                actual = trainable_lookup(embedding, ids)
            torch.testing.assert_close(actual, reference[ids])
            (actual.square().sum() * (rank + 1)).backward()
            sum(reference[ids].square().sum() * (owner + 1)
                for owner, ids in enumerate(request_by_rank)).backward()
            requested = [ids.unique().tolist() if deduplicate else ids.flatten().tolist()
                         for ids in request_by_rank]
            expected = [row % 4 for ids in requested for row in ids
                        if row // 4 == rank]
            assert observed_rows[-1] == expected
        torch.testing.assert_close(embedding.weight.grad, reference.grad[4 * rank:4 * (rank + 1)])
        torch.optim.AdamW([embedding.weight], lr=0.1).step()
        torch.optim.AdamW([reference], lr=0.1).step()
        torch.testing.assert_close(embedding.weight, reference[4 * rank:4 * (rank + 1)])
        _check_compact_ddp_grad(rank)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    _run_distributed()
