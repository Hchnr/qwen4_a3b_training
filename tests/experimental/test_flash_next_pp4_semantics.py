"""Check the research contract against pinned production loss/shift helpers."""
import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch
import qwen_sft.megatron.flash_next.mtp as mtp_module
import qwen_sft.megatron.flash_next.objective as objective_module
import qwen_sft.megatron.flash_next.update_batch as counts_module
from tools.experimental.flash_next_pp4_autograd_gloo import batches, counts, query_mask, shift

REFERENCE = {
    mtp_module: '958c3b82b3f48ecc9c406785a6bbf73cf4496e25c4412ecb791c62f748e8f48b',
    objective_module: 'c5254182c895f119f3041eb83fd4500ecd4cecf152104d900f458fb6b748bae8',
    counts_module: '3cd15902c41ca9ac64b908d8439c0b60442f83e41daf221bbbc1f6deb360b54f',
}


def test_packed_shift_and_query_counts_match_project_helpers():
    for module, expected in REFERENCE.items():
        assert hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() == expected
    items = batches()
    project_counts = []
    for batch in items:
        embeddings = torch.arange(30, dtype=torch.float64).reshape(10, 3)
        expected = mtp_module.shift_mtp_inputs(embeddings, batch.labels, batch.mask,
                                               batch.lengths, valid_lengths=batch.valid)
        assert torch.equal(shift(embeddings, batch), expected.embeddings)
        assert torch.equal(shift(batch.labels, batch), expected.labels)
        assert torch.equal(shift(batch.mask, batch), expected.loss_mask)
        shape = SimpleNamespace(input_ids=batch.ids.unsqueeze(0), loss_mask=batch.mask.unsqueeze(0),
                                lengths=SimpleNamespace(physical=sum(batch.valid)),
                                segment_lengths=batch.lengths)
        actual = counts_module.batch_loss_counts(shape)
        assert (int(batch.mask.sum()), int(shift(batch.mask, batch).sum()),
                *([int(query_mask(batch).sum())] * 12), int(query_mask(batch, mtp=True).sum())) == (
                    actual.ce, actual.mtp, *actual.qsa)
        project_counts.append(actual)
    expected_global = (sum(x.ce for x in project_counts), sum(x.mtp for x in project_counts),
                       *(sum(x.qsa[i] for x in project_counts) for i in range(13)))
    assert counts(items) == expected_global


def test_update_loss_denominators_match_project_numerator_and_gradients():
    C, M, *K = counts(batches())
    values_a = [torch.tensor(float(i + 1) / 7, dtype=torch.float64, requires_grad=True) for i in range(15)]
    values_b = [x.detach().clone().requires_grad_() for x in values_a]
    ce, mtp, *ks = values_a
    local = ce / C + 0.1 * mtp / M + sum(0.01 / 13 * k / n for k, n in zip(ks, K, strict=True))
    expected = objective_module.mixed_loss_numerator(values_b[0], values_b[1], values_b[2:],
                                                      ce_tokens=C, mtp_tokens=M, kl_tokens=K) / C
    local.backward()
    expected.backward()
    assert torch.allclose(local, expected, rtol=1e-14, atol=1e-14)
    assert all(torch.allclose(a.grad, b.grad, rtol=1e-14, atol=1e-14)
               for a, b in zip(values_a, values_b, strict=True))


if __name__ == '__main__':
    test_packed_shift_and_query_counts_match_project_helpers()
    test_update_loss_denominators_match_project_numerator_and_gradients()
    print('project shift, count and objective contracts PASS')
