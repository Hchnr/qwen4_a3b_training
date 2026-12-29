"""Check that scoped vision routing leaves every native forward invocation intact."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from qwen_sft.megatron.vision_fa3_backward import _NativeForwardFA3Backward, _forward


def test_native_vision_route_is_scoped_to_grad_enabled_calls():
    class Native:
        @staticmethod
        def apply(x):
            return x + 1

    backends = SimpleNamespace(FusedAttnFunc=Native)
    vision = SimpleNamespace(training=True)
    routes = []

    def replacement(x, original, fa3):
        assert original is Native
        routes.append(fa3)
        return original.apply(x)

    def native(x):
        return backends.FusedAttnFunc.apply(x)

    with patch.object(_NativeForwardFA3Backward, "apply", replacement):
        x = torch.tensor(0.0, requires_grad=True)
        with torch.no_grad():
            assert _forward(vision, "fa3", backends, native, x) == 1
        assert routes == []
        assert _forward(vision, "fa3", backends, native, x) == 1
        assert routes == ["fa3"]
        assert backends.FusedAttnFunc is Native
        assert native(x) == 1
        vision.training = False
        assert _forward(vision, "fa3", backends, native, x) == 1
        assert routes == ["fa3"]
        vision.training = True
        with pytest.raises(RuntimeError, match="Expected one cuDNN vision forward"):
            _forward(vision, "fa3", backends, lambda data: data, x)
        assert backends.FusedAttnFunc is Native
