from types import SimpleNamespace as NS
from contextvars import copy_context
import threading

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from qwen_sft.megatron.flash_next.mfu_runtime import FlashRuntimeAudit, capture_forward, capture_module_calls


def _audit(tmp_path):
    ticks = iter((1., 2.))
    audit = FlashRuntimeAudit(tmp_path, 1, rank=0, world_size=1, dp_rank=0, dp_size=1,
                              synchronize=lambda: None, clock=lambda: next(ticks))
    audit.begin(1)
    return audit


def test_default_off_installs_no_hooks_or_records(tmp_path):
    module = torch.nn.Linear(3, 4)
    owner = NS(output_layer=module)
    x = torch.ones((2, 3), requires_grad=True)
    with capture_module_calls(owner, (('output_layer', 'lm_head'),)):
        assert not module._forward_hooks and not module._forward_pre_hooks
        y = module(x)
    y.sum().backward()
    assert x.grad is not None and not module._forward_hooks


def test_missing_module_is_reported_without_faking_observation(tmp_path):
    audit = _audit(tmp_path)
    with capture_forward(audit), capture_module_calls(NS(), (('patch_embed', 'vision_patch'),)):
        value = torch.tensor(7.) + 1
    assert value.item() == 8
    assert audit.module_calls == []
    assert audit.module_observation_errors == [{'path': 'vision_patch', 'error_type': 'AttributeError'}]


def test_head_tuple_output_and_path_are_captured_and_hooks_removed(tmp_path):
    class Head(torch.nn.Module):
        def forward(self, hidden):
            return hidden * 2, None
    head, x, audit = Head(), torch.ones((5, 1, 7)), _audit(tmp_path)
    with capture_forward(audit), capture_module_calls(NS(output_layer=head), (('output_layer', 'mtp_head'),)):
        result = head(x)
    assert torch.equal(result[0], x * 2) and result[1] is None
    call, = audit.module_calls
    assert call['path'] == 'mtp_head' and call['input_shape'] == call['output_shape'] == [5, 1, 7]
    assert call['head_input_rows_from_call_shape'] == 5
    assert call['recompute'] == 'unknown' and call['capture_scope'] == 'sampled_model_forward'
    assert not head._forward_hooks and not head._forward_pre_hooks


def test_reentrant_checkpoint_grad_mode_is_not_misclassified_as_recompute(tmp_path):
    torch.manual_seed(10)
    head, x, audit = torch.nn.Linear(3, 4), torch.randn(2, 3, requires_grad=True), _audit(tmp_path)
    owner = NS(output_layer=head)
    with capture_forward(audit), capture_module_calls(owner, (('output_layer', 'lm_head'),)):
        output = checkpoint(lambda value: head(value), x, use_reentrant=True)
    output.sum().backward()
    call, = audit.module_calls
    assert call['grad_enabled'] is False
    assert call['recompute'] == 'unknown'
    assert x.grad is not None and head.weight.grad is not None and not head._forward_hooks


def test_exception_does_not_leave_hooks_installed(tmp_path):
    audit, head = _audit(tmp_path), torch.nn.Linear(2, 2)
    with pytest.raises(RuntimeError, match='forward failure'):
        with capture_forward(audit), capture_module_calls(NS(output_layer=head), (('output_layer', 'lm_head'),)):
            raise RuntimeError('forward failure')
    assert not head._forward_hooks


def test_missing_vision_call_stays_missing_in_incomplete_payload(tmp_path):
    audit = _audit(tmp_path)
    with capture_forward(audit), capture_module_calls(NS(), (('patch_embed', 'vision_patch'),)):
        pass
    batch = NS(input_ids=torch.ones((1, 4)), loss_mask=torch.tensor([[0., 1., 1., 0.]]),
               lengths=NS(physical=3), segment_lengths=(3, 1), pixel_values=torch.ones((4, 8)),
               image_grid_thw=torch.tensor([[1, 2, 2]]))
    audit.observe(batch, NS(ce=torch.ones((1, 4)), mtp=torch.ones((1, 4)), qsa_queries=(0,) * 13))
    audit.end()
    payload = audit.commit([NS(to_record=lambda: {'global_id': 0, 'sequence_length': 3, 'supervised_tokens': 2})], None)
    assert payload['status'] == 'INCOMPLETE' and 'vision_executed_geometry' in payload['missing']
    assert payload['module_calls'] == [] and payload['module_observation_errors'][0]['path'] == 'vision_patch'


def test_copied_context_in_another_thread_does_not_contaminate_scope(tmp_path):
    audit, head = _audit(tmp_path), torch.nn.Linear(3, 4)
    owner = NS(output_layer=head)
    with capture_forward(audit), capture_module_calls(owner, (('output_layer', 'lm_head'),)):
        copied = copy_context()
        thread = threading.Thread(target=lambda: copied.run(head, torch.ones((9, 3))))
        thread.start()
        thread.join()
        head(torch.ones((2, 3)))
    call, = audit.module_calls
    assert call['input_shape'] == [2, 3] and call['head_input_rows_from_call_shape'] == 2
    assert not audit.module_observation_errors


def test_reentrant_same_module_is_marked_ambiguous_and_not_counted(tmp_path):
    class Recursive(torch.nn.Module):
        def forward(self, x, depth):
            return self(x, depth - 1) if depth else x * 2
    audit, head = _audit(tmp_path), Recursive()
    with capture_forward(audit), capture_module_calls(NS(output_layer=head), (('output_layer', 'lm_head'),)):
        assert torch.equal(head(torch.ones((2, 3)), 1), torch.full((2, 3), 2.))
    assert audit.module_calls == []
    assert audit.module_observation_errors == [{'path': 'lm_head', 'error_type': 'ReentrantInvocation'}]
    assert not head._forward_hooks and not head._forward_pre_hooks


def test_valid_call_after_reentrant_call_is_counted(tmp_path):
    class Recursive(torch.nn.Module):
        def forward(self, x, depth):
            return self(x, depth - 1) if depth else x * 2
    audit, head = _audit(tmp_path), Recursive()
    with capture_forward(audit), capture_module_calls(NS(output_layer=head), (('output_layer', 'lm_head'),)):
        head(torch.ones((2, 3)), 1)
        head(torch.ones((5, 3)), 0)
    assert audit.module_observation_errors == [{'path': 'lm_head', 'error_type': 'ReentrantInvocation'}]
    call, = audit.module_calls
    assert call['path'] == 'lm_head' and call['input_shape'] == [5, 3]


def test_aliased_vision_modules_are_not_double_counted(tmp_path):
    audit = _audit(tmp_path)
    shared, independent = torch.nn.Identity(), torch.nn.Linear(3, 4)
    owner = NS(patch_embed=shared, merger=shared, output_layer=independent)
    with capture_forward(audit), capture_module_calls(
            owner, (('patch_embed', 'vision_patch'), ('merger', 'vision_merger'), ('output_layer', 'lm_head'))):
        shared(torch.ones((2, 3)))
        independent(torch.ones((5, 3)))
    assert audit.module_observation_errors == [
        {'path': 'vision_patch', 'error_type': 'AliasedModule'},
        {'path': 'vision_merger', 'error_type': 'AliasedModule'}]
    call, = audit.module_calls
    assert call['path'] == 'lm_head' and call['input_shape'] == [5, 3]
    assert not shared._forward_pre_hooks and not shared._forward_hooks
    batch = NS(input_ids=torch.ones((1, 4)), loss_mask=torch.tensor([[0., 1., 1., 0.]]),
               lengths=NS(physical=3), segment_lengths=(3, 1), pixel_values=torch.ones((4, 8)),
               image_grid_thw=torch.tensor([[1, 2, 2]]))
    audit.observe(batch, NS(ce=torch.ones((1, 4)), mtp=torch.ones((1, 4)), qsa_queries=(0,) * 13))
    audit.end()
    payload = audit.commit([NS(to_record=lambda: {'global_id': 0, 'sequence_length': 3, 'supervised_tokens': 2})], None)
    assert payload['status'] == 'INCOMPLETE' and 'vision_executed_geometry' in payload['missing']
    assert len(payload['module_observation_errors']) == 2


def test_duplicate_labels_on_distinct_modules_are_rejected(tmp_path):
    audit = _audit(tmp_path)
    owner = NS(first=torch.nn.Identity(), second=torch.nn.Identity())
    with capture_forward(audit), capture_module_calls(owner, (('first', 'lm_head'), ('second', 'lm_head'))):
        owner.first(torch.ones((2, 3)))
        owner.second(torch.ones((5, 3)))
    assert not audit.module_calls
    assert audit.module_observation_errors == [
        {'path': 'lm_head', 'error_type': 'AmbiguousLabel'},
        {'path': 'lm_head', 'error_type': 'AmbiguousLabel'}]


def test_nested_capture_scopes_do_not_cross_label_shared_head(tmp_path):
    audit, head = _audit(tmp_path), torch.nn.Linear(3, 4)
    owner = NS(output_layer=head)
    with capture_forward(audit), capture_module_calls(owner, (('output_layer', 'lm_head'),)):
        with capture_module_calls(owner, (('output_layer', 'mtp_head'),)):
            head(torch.ones((5, 3)))
        head(torch.ones((2, 3)))
    assert [(c['path'], c['input_shape']) for c in audit.module_calls] == [
        ('mtp_head', [5, 3]), ('lm_head', [2, 3])]
    assert not audit.module_observation_errors
