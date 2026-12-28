from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from qwen_sft.megatron.loss_validation import MaskedLossValidation, capture_masked_loss_validation


@pytest.mark.parametrize("failure", [None, "forward/backward", "validation"])
def test_masked_loss_context_replays_checks_and_clears_on_failure(monkeypatch, failure):
    rerun_module = pytest.importorskip("megatron.core.rerun_state_machine")
    rerun = Mock()
    rerun.get_mode.return_value = rerun_module.RerunMode.DISABLED
    rerun.capture_deferred_validations.return_value = nullcontext()
    if failure == "validation":
        rerun.run_deferred_validations.side_effect = RuntimeError(failure)
    monkeypatch.setattr(rerun_module, "get_rerun_state_machine", lambda: rerun)

    def run_forward_backward():
        with MaskedLossValidation().observe_forward_backward(model=None, iteration=3, pg_collection=None):
            for _ in range(4):
                with capture_masked_loss_validation():
                    rerun.run_deferred_validations.assert_not_called()
            if failure == "forward/backward":
                raise RuntimeError(failure)

    if failure is not None:
        with pytest.raises(RuntimeError, match=failure):
            run_forward_backward()
    else:
        run_forward_backward()

    keys = [call(f"action58-masked-loss-{microbatch}") for microbatch in range(4)]
    assert rerun.capture_deferred_validations.call_args_list == keys
    assert rerun.clear_deferred_validations.call_args_list == keys
    if failure is None:
        assert rerun.run_deferred_validations.call_args_list == keys
    elif failure == "validation":
        assert rerun.run_deferred_validations.call_args_list == keys[:1]
    else:
        rerun.run_deferred_validations.assert_not_called()
    with capture_masked_loss_validation():
        pass
    assert rerun.capture_deferred_validations.call_args_list == keys


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Native validation snapshots require CUDA")
@pytest.mark.parametrize(("value", "rejection"), [(1.5, None), (float("nan"), "NaN"), (float("inf"), "Inf")])
def test_native_cuda_loss_checks_precede_optimizer(monkeypatch, value, rejection):
    from megatron.core import rerun_state_machine
    from megatron.training.forward_steps import llm_step

    rerun = rerun_state_machine.RerunStateMachine(mode=rerun_state_machine.RerunMode.DISABLED)
    config = SimpleNamespace(check_for_nan_in_loss=True, check_for_spiky_loss=False)
    monkeypatch.setattr(rerun_state_machine, "get_rerun_state_machine", lambda: rerun)
    monkeypatch.setattr(llm_step, "get_rerun_state_machine", lambda: rerun)
    monkeypatch.setattr(llm_step, "get_run_config", lambda: SimpleNamespace(rerun_state_machine=config))
    completed = []

    def run_iteration():
        with MaskedLossValidation().observe_forward_backward(model=None, iteration=0, pg_collection=None):
            weights = torch.tensor([1.0, 0.0], device="cuda")
            for first in (1.5, value):
                rows = torch.tensor([first, 2.0], device="cuda", requires_grad=True)
                with capture_masked_loss_validation():
                    loss, count, metrics = llm_step.masked_next_token_loss(weights, rows)
                loss.backward()
                completed.append((count, metrics["lm loss"], loss.detach(), rows.grad))
        return "optimizer"

    if rejection is None:
        assert run_iteration() == "optimizer"
    else:
        with pytest.raises(RuntimeError, match=f"found {rejection} in local forward loss"):
            run_iteration()
    assert len(completed) == 2
    for count, report, loss, grad in completed:
        assert count.item() == 1
        torch.testing.assert_close(report[0], loss, equal_nan=True)
        torch.testing.assert_close(grad, grad.new_tensor([1.0, 0.0]))
    assert not rerun._deferred_validations
