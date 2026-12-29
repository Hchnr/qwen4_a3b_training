"""The packed FlashQLA adapter accepts both supported dense model geometries."""
import sys
from types import SimpleNamespace

import pytest
import torch

from qwen_sft.megatron.gdn_flashqla import FlashQLAGatedDeltaNetAttention


class TensorShape:
    def __init__(self, shape, *, dtype=torch.bfloat16):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.device = "cuda:0"
        self.is_cuda = True

    def size(self, dimension):
        return self.shape[dimension]

    def numel(self):
        return self.shape[0]

    def float(self):
        return self


@pytest.mark.parametrize("heads", [32, 48])
def test_packed_forward_accepts_qwen35_and_qwen38_heads(monkeypatch, heads):
    received = []
    monkeypatch.setitem(sys.modules, "flash_qla", SimpleNamespace(
        chunk_gated_delta_rule=lambda *args, **kwargs: received.append((args, kwargs)) or "ok"
    ))
    q = TensorShape((1, 17, 16, 128))
    v = TensorShape((1, 17, heads, 128))
    gate = TensorShape((1, 17, heads))
    offsets = TensorShape((3,), dtype=torch.int32)
    assert FlashQLAGatedDeltaNetAttention()(q, q, v, gate, gate, cu_seqlens=offsets) == "ok"
    assert len(received) == 1


@pytest.mark.parametrize("shape", [(1, 18, 32, 128), (2, 17, 32, 128), (1, 17, 16, 128), (1, 17, 32, 64)])
def test_packed_forward_rejects_inconsistent_value_shape(shape):
    q = TensorShape((1, 17, 16, 128))
    v = TensorShape(shape)
    gate = TensorShape(shape[:3])
    offsets = TensorShape((3,), dtype=torch.int32)
    with pytest.raises(ValueError, match="packed BF16"):
        FlashQLAGatedDeltaNetAttention()(q, q, v, gate, gate, cu_seqlens=offsets)
