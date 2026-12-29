"""CPU contracts only; no Megatron FSDP, CUDA peak or throughput claims."""

from types import SimpleNamespace
from contextlib import contextmanager, nullcontext
import weakref

import pytest
import torch
import torch.nn.functional as F

from qwen_sft.megatron.flash_next.chunked_ce import chunked_native_ce
from qwen_sft.megatron.flash_next.head_checkpoint import (
    checkpoint_native_head,
    configured_head_checkpoint,
    reject_unverified_training,
)
from qwen_sft.megatron.flash_next.mfu_runtime import FlashRuntimeAudit, capture_forward, record_checkpoint_heads


class Language(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = torch.nn.Parameter(weight.clone())
        self.config = SimpleNamespace(tensor_model_parallel_size=1)
        self.calls = 0
        self.logit_refs = []

    @staticmethod
    def compute_language_model_loss(labels, logits):
        return F.cross_entropy(logits.float().permute(1, 2, 0), labels, reduction='none')


def project(language, hidden, _weight, _gather):
    language.calls += 1
    logits = F.linear(hidden, language.weight)
    language.logit_refs.append(weakref.ref(logits))
    return logits


def cpu_contexts():
    return nullcontext(), nullcontext()


def run_pair(initial, main0, mtp0, labels, shifted, *, use_checkpoint, audit=None):
    language = Language(initial)
    main = main0.clone().requires_grad_()
    mtp = mtp0.clone().requires_grad_()
    optimizer = torch.optim.AdamW(language.parameters(), lr=0.001)
    weights = torch.tensor([[0., 1., 1., 0., 2., 1., 0., .5]])
    mtp_weights = torch.tensor([[1., 0., 1., 1., 0., .5, 0., 0.]])
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(
            lambda t: saved.append((str(t.dtype), tuple(t.shape))) or t, lambda t: t):
        if use_checkpoint:
            with capture_forward(audit):
                ce, main_events = checkpoint_native_head(language, main, labels, 3, project_logits=project,
                                                         context_fn=cpu_contexts)
                mtp_ce, mtp_events = checkpoint_native_head(language, mtp, shifted, 3, project_logits=project,
                                                           context_fn=cpu_contexts)
                record_checkpoint_heads(main_events, mtp_events)
        else:
            ce = chunked_native_ce(language, labels, project(language, main, None, None), 3)
            mtp_ce = chunked_native_ce(language, shifted, project(language, mtp, None, None), 3)
            main_events = mtp_events = None
        loss = (ce * weights).sum() + (mtp_ce * mtp_weights).sum() * .1
    live_logits_after_forward = sum(ref() is not None for ref in language.logit_refs)
    loss.backward()
    grads = (main.grad.clone(), mtp.grad.clone(), language.weight.grad.clone())
    optimizer.step()
    adam = {key: value.clone() for key, value in optimizer.state[language.weight].items()}
    return (ce.detach(), mtp_ce.detach(), loss.detach(), grads,
            language.weight.detach().clone(), language.calls, saved, main_events, mtp_events, adam,
            live_logits_after_forward)


def test_checkpoint_shared_head_masked_loss_and_adam_update_match():
    torch.manual_seed(524)
    weight = torch.randn(23, 6, dtype=torch.bfloat16)
    main = torch.randn(8, 1, 6, dtype=torch.bfloat16)
    mtp = torch.randn(8, 1, 6, dtype=torch.bfloat16)
    labels = torch.randint(0, 23, (1, 8))
    shifted = torch.roll(labels, -1, dims=1)
    audit = FlashRuntimeAudit('/tmp/unused-head-checkpoint', 1, rank=0, world_size=1,
                              dp_rank=0, dp_size=1, synchronize=lambda: None)
    audit.begin(1)
    baseline = run_pair(weight, main, mtp, labels, shifted, use_checkpoint=False)
    candidate = run_pair(weight, main, mtp, labels, shifted, use_checkpoint=True, audit=audit)
    for original, replay in zip(baseline[:3], candidate[:3], strict=True):
        torch.testing.assert_close(original, replay, rtol=0, atol=0)
    for original, replay in zip(baseline[3], candidate[3], strict=True):
        torch.testing.assert_close(original, replay, rtol=0, atol=0)
    torch.testing.assert_close(baseline[4], candidate[4], rtol=0, atol=0)
    assert baseline[5] == 2 and candidate[5] == 4
    for events in candidate[7:9]:
        assert [event['phase'] for event in events] == ['forward', 'recompute']
        assert all(event['grad_enabled'] and event['logits']['requires_grad'] for event in events)
        assert all(event['logits']['shape'] == [8, 1, 23] for event in events)
    assert len(audit.heads) == 1
    assert audit.heads[0]['checkpoint_events']['main'] == candidate[7]
    assert audit.heads[0]['checkpoint_events']['mtp'] == candidate[8]
    assert sum(shape == (8, 1, 23) for _, shape in baseline[6]) == 2
    assert not any(shape == (8, 1, 23) for _, shape in candidate[6])
    assert baseline[10] == 2 and candidate[10] == 0
    assert baseline[9].keys() == candidate[9].keys()
    for key in baseline[9]:
        torch.testing.assert_close(baseline[9][key], candidate[9][key], rtol=0, atol=0)


def test_flag_is_opt_in_and_invalid_states_fail_closed():
    assert not configured_head_checkpoint({})
    assert configured_head_checkpoint({'QWEN_FLASH_CE_HEAD_CHECKPOINT': '1'})
    for value in ('', '0', 'true', '2'):
        with pytest.raises(ValueError):
            configured_head_checkpoint({'QWEN_FLASH_CE_HEAD_CHECKPOINT': value})
    language = Language(torch.randn(3, 2, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match='grad-enabled'):
        checkpoint_native_head(language, torch.ones(4, 1, 2, dtype=torch.bfloat16),
                               torch.zeros(1, 4, dtype=torch.long), 2, project_logits=project)


def test_compile_mode_fails_closed(monkeypatch):
    language = Language(torch.randn(3, 2, dtype=torch.bfloat16))
    monkeypatch.setattr(torch.compiler, 'is_compiling', lambda: True)
    with pytest.raises(RuntimeError, match='torch.compile'):
        checkpoint_native_head(language, torch.ones(4, 1, 2, dtype=torch.bfloat16, requires_grad=True),
                               torch.zeros(1, 4, dtype=torch.long), 2, project_logits=project,
                               context_fn=cpu_contexts)


def test_training_entry_rejects_unverified_parameter_version_identity():
    reject_unverified_training(False)
    with pytest.raises(RuntimeError, match='parameter version identity'):
        reject_unverified_training(True)


def test_weight_mutation_during_checkpoint_can_silently_change_gradient():
    """Document why the training gate stays closed; not an acceptable model update."""
    torch.manual_seed(694)
    initial = torch.randn(7, 3, dtype=torch.bfloat16)
    hidden0 = torch.randn(4, 1, 3, dtype=torch.bfloat16)
    labels = torch.tensor([[0, 1, 0, 2]])
    gradients = []
    for mutate in (False, True):
        language = Language(initial)
        hidden = hidden0.clone().requires_grad_()
        loss, _ = checkpoint_native_head(language, hidden, labels, 2, project_logits=project,
                                         context_fn=cpu_contexts)
        if mutate:
            with torch.no_grad():
                language.weight[0, 0].add_(3.)
        loss.sum().backward()
        gradients.append(hidden.grad.clone())
    # Unlike saved hidden/labels, model parameters are captured by the
    # checkpointed function and are not PyTorch checkpoint input tensors.
    assert not torch.equal(*gradients)


@pytest.mark.parametrize('mutate', ['labels', 'hidden'])
def test_mutated_checkpoint_input_fails_closed(mutate):
    language = Language(torch.randn(7, 3, dtype=torch.bfloat16))
    hidden = torch.randn(4, 1, 3, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(0, 7, (1, 4))
    loss, _ = checkpoint_native_head(language, hidden, labels, 2, project_logits=project,
                                     context_fn=cpu_contexts)
    with torch.no_grad():
        if mutate == 'labels':
            labels[0, 0] = (labels[0, 0] + 1) % 7
        else:
            hidden[0, 0, 0] += 1
    with pytest.raises(RuntimeError, match='modified by an inplace operation'):
        loss.sum().backward()


def test_checkpoint_preserves_torch_rng_for_recomputation():
    torch.manual_seed(901)
    weight = torch.randn(13, 5, dtype=torch.bfloat16)
    hidden0 = torch.randn(8, 1, 5, dtype=torch.bfloat16)
    labels = torch.randint(0, 13, (1, 8))

    def dropout_project(language, hidden, _weight, _gather):
        return F.dropout(F.linear(hidden, language.weight), p=.25, training=True)

    results = []
    for use_checkpoint in (False, True):
        torch.manual_seed(902)
        language = Language(weight)
        hidden = hidden0.clone().requires_grad_()
        if use_checkpoint:
            loss, events = checkpoint_native_head(language, hidden, labels, 3, project_logits=dropout_project,
                                                  context_fn=cpu_contexts)
        else:
            loss = chunked_native_ce(language, labels, dropout_project(language, hidden, None, None), 3)
        loss.sum().backward()
        results.append((loss.detach(), hidden.grad, language.weight.grad, torch.get_rng_state()))
    for original, candidate in zip(*results, strict=True):
        torch.testing.assert_close(original, candidate, rtol=0, atol=0)
    assert [event['phase'] for event in events] == ['forward', 'recompute']


def test_recompute_context_runs_only_during_actual_replay():
    phases, replay = [], {'active': False}

    @contextmanager
    def mark_replay():
        replay['active'] = True
        try:
            yield
        finally:
            replay['active'] = False

    def contexts():
        return nullcontext(), mark_replay()

    def observed_project(language, hidden, weight, gather):
        phases.append(replay['active'])
        return project(language, hidden, weight, gather)

    language = Language(torch.randn(7, 3, dtype=torch.bfloat16))
    hidden = torch.randn(4, 1, 3, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(0, 7, (1, 4))
    loss, events = checkpoint_native_head(language, hidden, labels, 2, project_logits=observed_project,
                                          context_fn=contexts)
    assert phases == [False]
    loss.sum().backward()
    assert phases == [False, True] and not replay['active']
    assert [event['phase'] for event in events] == ['forward', 'recompute']
