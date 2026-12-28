import torch

from tools.attention_ga4_gate.capture import BoundaryCapture


def test_boundary_capture_records_only_enabled_differentiable_passes():
    module = torch.nn.Linear(2, 2, bias=False)
    capture = BoundaryCapture()
    capture.attach("baseline_a", module, "projection")
    x = torch.tensor([[1., 2.]], requires_grad=True)
    module(x).sum().backward()
    assert not capture.snapshots
    capture.enabled = True
    module(x).sum().backward()
    assert ("baseline_a", "projection", "forward") in capture.snapshots
    assert ("baseline_a", "projection", "backward") in capture.snapshots
    assert capture.difference("baseline_b", "projection", "forward") == {"missing": ["actual"]}
    capture.close()
    assert not capture.snapshots and not capture.handles
