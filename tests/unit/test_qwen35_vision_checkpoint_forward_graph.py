"""CPU contracts for the separately owned no-grad vision capture candidate."""

from dataclasses import dataclass
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from tools.vision_group_recompute_gate import forward_graph as graph


def test_snapshot_uses_fresh_unsharded_parameters_once_per_generation():
    original = nn.ModuleList([nn.ParameterList([torch.ones(2, dtype=torch.bfloat16) for _ in range(12)])])
    donor = nn.ModuleList([nn.ParameterList([torch.zeros(2, dtype=torch.bfloat16) for _ in range(12)])])
    snapshot = graph.ParameterSnapshot(donor, layers=1)
    pointers = tuple(p.data_ptr() for p in donor.parameters())
    snapshot.refresh(original, 0)
    assert snapshot.refreshes == 1 and all(torch.equal(p, q) for p,q in zip(original.parameters(), donor.parameters()))
    with torch.no_grad():
        original[0][0] = nn.Parameter(torch.full((2,), 3, dtype=torch.bfloat16))
    snapshot.refresh(original, 0)
    assert donor[0][0].tolist() == [1, 1]
    snapshot.refresh(original, 1)
    assert donor[0][0].tolist() == [3, 3]
    assert pointers == tuple(p.data_ptr() for p in donor.parameters())
    with pytest.raises(RuntimeError, match="stale optimizer iteration"):
        snapshot.refresh(original, 0)
    with pytest.raises(RuntimeError, match="independent BF16 FSDP parameter"):
        snapshot.refresh(donor, 2)


@dataclass
class Pack:
    cu_seqlens_q: torch.Tensor
    cu_seqlens_kv: torch.Tensor
    max_seqlen_q: int = 3
    max_seqlen_kv: int = 3
    cu_seqlens_q_padded: torch.Tensor | None = None
    cu_seqlens_kv_padded: torch.Tensor | None = None
    qkv_format: str = "thd"
    pad_between_seqs: bool = False


def test_layout_key_requires_native_packed_boundaries():
    x = torch.empty(5, 1, 1152, dtype=torch.bfloat16)
    r = torch.empty(5, 1, 1, 72)
    cu = torch.tensor([0, 3, 5], dtype=torch.int32)
    pack = Pack(cu, cu)
    assert graph._layout_key(x, r, pack, (3, 2)) != graph._layout_key(x, r, pack, (2, 3))
    assert graph._layout_key(x, r, pack, (1, 4)) is None
    pack.cu_seqlens_kv = cu.clone()
    assert graph._layout_key(x, r, pack, (3, 2)) is None


def test_only_no_grad_checkpoint_forward_dispatches(monkeypatch):
    phase_log = []
    tensor_parallel = SimpleNamespace(checkpoint=lambda f, _, *args: torch_checkpoint(f, *args, use_reentrant=True))
    monkeypatch.setitem(sys.modules, "megatron.core", SimpleNamespace(tensor_parallel=tensor_parallel))
    monkeypatch.setattr(graph, "_layout_key", lambda *_: "shape")

    class Pool:
        def __init__(self, hidden, *_):
            self.output = hidden.detach().clone()

        def replay(self, group, _layers, hidden, *_):
            phase_log.append(("captured", group))
            self.output.copy_(hidden + 1)
            return self.output.clone(), None

    class Owner:
        layers = [None] * 27
        deepstack_visual_indexes = ()
        config = SimpleNamespace(recompute_num_layers=3, hidden_dropout=0, attention_dropout=0, fp8=None,
                                 cuda_graph_impl="none", sequence_parallel=False,
                                 recompute_granularity="full", recompute_method="uniform")

        def _checkpointed_forward(self, hidden_states, rotary_pos_emb, **_):
            x = hidden_states
            for group in range(9):
                def native(y, *_, index=group):
                    phase_log.append(("grad" if torch.is_grad_enabled() else "no_grad", index))
                    return y + 1, None
                x, _ = tensor_parallel.checkpoint(native, False, x, None, None, None, rotary_pos_emb, None, None)
            return x

        def _get_fsdp_state(self):
            return SimpleNamespace(_fsdp_param_groups=[SimpleNamespace(is_unsharded=True)])

    monkeypatch.setattr(graph, "_LayoutGraphs", Pool)
    monkeypatch.setattr(graph, "ParameterSnapshot", lambda *a: SimpleNamespace(refresh=lambda *_: None))
    owner = Owner()
    controller = graph.VisionForwardGraphs(owner, [None] * 27, generation=lambda: 0, frames=lambda: (1,))
    x = torch.tensor(4., requires_grad=True)
    with controller.install():
        y = owner._checkpointed_forward(hidden_states=x, rotary_pos_emb=None, packed_seq_params=None)
        y.backward()
    assert y.item() == 13 and x.grad.item() == 1
    assert phase_log == [("captured", i) for i in range(9)] + [("grad", i) for i in range(8, -1, -1)]
    assert controller.hits == 9 and not controller.fallbacks


def test_graph_staging_does_not_leak_storage_to_checkpoints(monkeypatch):
    pool = object.__new__(graph._LayoutGraphs)
    pool.hidden = torch.empty(2)
    pool.rope = torch.empty(2)
    pool.offsets = torch.empty(2, dtype=torch.int32)
    pool.result = torch.empty(2)
    pool.graphs = []
    def capture(layers):
        def replay():
            pool.result.copy_(pool.hidden + pool.rope * layers)
        pool.graphs.append(SimpleNamespace(replay=replay))
    monkeypatch.setattr(pool, "_capture", capture)
    packed = SimpleNamespace(cu_seqlens_q=torch.tensor([0, 2], dtype=torch.int32))
    a, _ = pool.replay(0, 3, torch.tensor([1., 2.]), torch.tensor([5., 7.]), packed)
    b, _ = pool.replay(1, 4, torch.tensor([2., 3.]), torch.tensor([17., 19.]), packed)
    c, _ = pool.replay(0, 3, torch.tensor([2., 4.]), torch.tensor([1., 2.]), packed)
    assert torch.equal(a, torch.tensor([16., 23.])) and torch.equal(b, torch.tensor([22., 31.]))
    assert torch.equal(c, torch.tensor([5., 10.])) and len(pool.graphs) == 2
    assert not any(torch._C._is_alias_of(y, pool.result) for y in (a, b, c))
