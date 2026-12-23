import pytest


torch = pytest.importorskip("torch")

from qwen4_train.fsdp_model import _BucketedEmbedding


def test_ple_bucket_selection_is_bitwise_equal_at_all_boundaries():
    reference = torch.nn.Embedding(37, 3, dtype=torch.bfloat16).requires_grad_(False)
    reference.weight.copy_(torch.arange(111, dtype=torch.bfloat16).reshape(37, 3))
    reference.weight[0, 0] = -0.0
    buckets = _BucketedEmbedding(reference)
    for index, bucket in enumerate(buckets.buckets):
        start, stop = buckets.boundaries[index:index + 2]
        bucket.weight.copy_(reference.weight[start:stop])

    assert buckets.weight is buckets.buckets[0].weight
    assert all(not parameter.requires_grad for parameter in buckets.parameters())
    indices = torch.arange(36, -1, -1)
    assert torch.equal(buckets(indices).view(torch.int16), reference(indices).view(torch.int16))


def test_ple_calls_all_buckets_when_indices_cover_only_one():
    reference = torch.nn.Embedding(37, 3, dtype=torch.bfloat16).requires_grad_(False)
    buckets = _BucketedEmbedding(reference)
    called = []
    hooks = []
    for index, bucket in enumerate(buckets.buckets):
        hooks.append(bucket.register_forward_pre_hook(lambda *_, index=index: called.append(index)))
    try:
        assert buckets(torch.zeros((2, 4), dtype=torch.long)).shape == (2, 4, 3)
    finally:
        for hook in hooks:
            hook.remove()

    assert called == list(range(8))
