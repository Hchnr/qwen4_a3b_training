import copy
import importlib.util
import sys
import types
from types import SimpleNamespace

import pytest
import torch
from torch.utils._pytree import tree_flatten

from qwen_sft.megatron.flash_next.objective import mixed_loss_numerator
from qwen_sft.megatron.flash_next.pp2_boundary import (
    PP2Boundary,
    PP2Stage0Output,
    adjust_pp2_tensor_shapes,
    flatten_pp2_forward_result,
    make_pp2_boundary,
    pp2_backward_step,
    qsa_numerator_coefficients,
)
from qwen_sft.megatron.flash_next.pp2_layout import check_pp2_local_layers, make_pp2_layout
from qwen_sft.megatron.flash_next.pp2_language import PP2Stage1Output, pp2_last_stage_loss
from qwen_sft.megatron.flash_next.loss_step import FlashNextLossOutput, flash_next_loss
from qwen_sft.megatron.flash_next.update_batch import LossCounts, batch_loss_counts


def config(**changes):
    values = dict(deallocate_pipeline_outputs=False, grad_scale_func=None, timers=None,
                  calculate_per_token_loss=True)
    values.update(changes)
    return SimpleNamespace(**values)


def test_two_stage_local_layers_use_global_numbers_and_correct_qsa():
    class QSA:
        pass

    class GDN:
        pass

    for stage in (0, 1):
        layout = make_pp2_layout(stage=stage, num_layers=48, linear_attention_freq=4,
                                 ple_layer_ids=[2])
        layers = [(QSA() if (i + 1) % 4 == 0 else GDN()) for i in range(layout.start, layout.stop)]
        for i, layer in enumerate(layers, start=layout.start + 1):
            layer.layer_number = i
        assert check_pp2_local_layers(layers, layout=layout, qsa_layer_type=QSA) == (3, 7, 11, 15, 19, 23)
        layers[0].layer_number += 1
        with pytest.raises(ValueError, match='global checkpoint'):
            check_pp2_local_layers(layers, layout=layout, qsa_layer_type=QSA)
    with pytest.raises(ValueError, match='PLE'):
        make_pp2_layout(stage=1, num_layers=48, linear_attention_freq=4, ple_layer_ids=[25])
    with pytest.raises(ValueError, match='six QSA'):
        make_pp2_layout(stage=0, num_layers=48, linear_attention_freq=3, ple_layer_ids=[2])


def test_stage0_output_exposes_all_graph_tensors_to_fsdp_pytree():
    x = torch.randn(2, 1, 3, requires_grad=True)
    output = PP2Stage0Output(x.repeat(1, 1, 4), x, *(x.sum() for _ in range(6)))
    leaves, _ = tree_flatten(output)
    assert len(leaves) == 8 and all(isinstance(x, torch.Tensor) for x in leaves)
    boundary = make_pp2_boundary(output, ce_tokens=17, qsa_tokens=[5] * 13)
    assert isinstance(boundary, list) and len(boundary) == 2 and boundary.device == x.device
    unrelated = [[boundary]]
    assert flatten_pp2_forward_result(lambda: (unrelated, 17))[0] is unrelated
    assert flatten_pp2_forward_result(lambda: ([boundary], 17))[0] is boundary


def test_qsa_numerator_zero_counts_and_invalid_indices():
    counts = [4] * 13
    counts[3] = 0
    coeff = qsa_numerator_coefficients(ce_tokens=8, qsa_tokens=counts, indices=range(6))
    assert coeff[3] == 0 and coeff[0] == pytest.approx(0.01 / 13 * 2)
    with pytest.raises(ValueError):
        qsa_numerator_coefficients(ce_tokens=8, qsa_tokens=counts, indices=(0, 0))
    with pytest.raises(ValueError):
        qsa_numerator_coefficients(ce_tokens=0, qsa_tokens=counts, indices=(0,))


def test_pipeline_shapes_keep_hidden_and_original_embedding_distinct():
    recv, send = adjust_pp2_tensor_shapes([(3072, 1, 2560)], [(3072, 1, 2560)], hidden_size=2560)
    assert recv == send == [(3072, 1, 10240), (3072, 1, 2560)] and recv is not send
    for bad in ([()], [(3072, 2, 2560)], [(3072, 1, 10240)]):
        with pytest.raises(ValueError):
            adjust_pp2_tensor_shapes(bad, bad, hidden_size=2560)


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Linear(3, 3, bias=False, dtype=torch.float64)
        self.trunk = torch.nn.Linear(12, 12, bias=False, dtype=torch.float64)
        self.tail = torch.nn.Linear(12, 3, bias=False, dtype=torch.float64)
        self.mtp = torch.nn.Linear(6, 3, bias=False, dtype=torch.float64)
        self.head = torch.nn.Linear(3, 2, bias=False, dtype=torch.float64)
        self.qsa = torch.nn.ModuleList(torch.nn.Linear(3, 1, bias=False, dtype=torch.float64)
                                       for _ in range(13))

    def stage0(self, x):
        emb = self.embed(x)
        hidden = torch.tanh(self.trunk(emb.repeat(1, 1, 4)))
        early = tuple(self.qsa[i](hidden[..., :3]).square().sum() for i in range(6))
        return PP2Stage0Output(hidden, emb, *early)

    def stage1(self, hidden, emb):
        tail = torch.tanh(self.tail(hidden))
        mtp = torch.tanh(self.mtp(torch.cat((tail, emb), -1)))
        ce = self.head(tail).square().sum()
        mtp_ce = self.head(mtp).square().sum()
        late = tuple(self.qsa[i](tail if i < 12 else mtp).square().sum() for i in range(6, 13))
        return ce, mtp_ce, late


def test_boundary_two_gradients_and_all_thirteen_qsa_match_serial_two_microbatches():
    torch.manual_seed(913)
    serial = Toy()
    pipeline = copy.deepcopy(serial)
    ce_count, mtp_count = 19, 11
    counts = tuple(range(4, 17))
    samples = [torch.randn(3, 1, 3, dtype=torch.float64) for _ in range(2)]

    for sample in samples:
        out = serial.stage0(sample)
        ce, mtp, late = serial.stage1(out.hidden, out.embedding)
        numerator = mixed_loss_numerator(ce, mtp, (*out.qsa_sums, *late),
                                         ce_tokens=ce_count, mtp_tokens=mtp_count,
                                         kl_tokens=counts)
        numerator.backward()

    # Stage 1 receives two independent tensors, as after P2P.  The two
    # backward messages and all six graph-local QSA losses must be applied to
    # the stage-zero graph in one autograd call for each microbatch.
    pending = []
    for sample in samples:
        out = pipeline.stage0(sample)
        boundary = make_pp2_boundary(out, ce_tokens=ce_count, qsa_tokens=counts)
        h = boundary[0].detach().requires_grad_()
        e = boundary[1].detach().requires_grad_()
        ce, mtp, late = pipeline.stage1(h, e)
        later_coefficients = qsa_numerator_coefficients(ce_tokens=ce_count, qsa_tokens=counts,
                                                         indices=range(6, 13))
        tail_loss = ce + 0.1 * ce_count / mtp_count * mtp
        tail_loss = tail_loss + sum(c * value for c, value in zip(later_coefficients, late, strict=True))
        tail_loss.backward()
        pending.append((boundary, (h.grad, e.grad)))
    for boundary, grads in pending:
        pp2_backward_step(None, boundary, list(grads), config())

    for (name, expected), (other_name, actual) in zip(serial.named_parameters(), pipeline.named_parameters(), strict=True):
        assert name == other_name and expected.grad is not None and actual.grad is not None
        torch.testing.assert_close(actual.grad, expected.grad, atol=2e-14, rtol=2e-14)
    with pytest.raises(RuntimeError, match='already consumed'):
        pp2_backward_step(None, pending[0][0], list(pending[0][1]), config())


def test_rejects_unsafe_pipeline_scaling_and_missing_skip_gradient():
    x = torch.randn(2, 1, 3, requires_grad=True)
    output = PP2Stage0Output(x.repeat(1, 1, 4), x, *(x.sum() for _ in range(6)))
    b = make_pp2_boundary(output, ce_tokens=1, qsa_tokens=[1] * 13)
    with pytest.raises(ValueError, match='both PP2'):
        pp2_backward_step(None, b, [torch.ones_like(b[0]), None], config())
    with pytest.raises(ValueError, match='unsupported'):
        pp2_backward_step(None, b, [torch.ones_like(v) for v in b], config(calculate_per_token_loss=False))


def test_pp2_actual_final_loss_and_stage0_qsa_equal_original_callback():
    batch = SimpleNamespace(input_ids=torch.arange(11).reshape(1, 11),
                            loss_mask=torch.tensor([[0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0]]),
                            lengths=SimpleNamespace(physical=9), segment_lengths=(5, 4, 2))
    local = batch_loss_counts(batch)
    counts = LossCounts(local.ce * 2, local.mtp * 2, tuple(x * 2 for x in local.qsa))
    torch.manual_seed(18)
    parts = [torch.randn(1, 11, requires_grad=True) for _ in range(2)]
    parts += [torch.randn((), requires_grad=True) for _ in range(13)]
    other = [x.detach().clone().requires_grad_() for x in parts]
    full = FlashNextLossOutput.create(parts[0], parts[1], parts[2:], local.qsa)
    loss, ntok, _ = flash_next_loss(full, batch=batch, global_counts=counts)
    loss.backward()

    output = PP2Stage1Output(other[0], other[1], *other[8:], local.qsa[6:])
    last, last_ntok, _ = pp2_last_stage_loss(output, batch=batch, global_counts=counts)
    coefficients = qsa_numerator_coefficients(ce_tokens=counts.ce, qsa_tokens=counts.qsa,
                                               indices=range(6))
    total = last + sum(c * x for c, x in zip(coefficients, other[2:8], strict=True))
    total.backward()
    torch.testing.assert_close(total, loss)
    assert ntok.item() == last_ntok.item() == local.ce
    for first, second in zip(parts, other, strict=True):
        torch.testing.assert_close(first.grad, second.grad)


def test_real_pp2_layer_adapter_selects_global_spec_without_double_offset(monkeypatch):
    """Model the pinned HyperConnection constructor's implicit stage offset."""
    name = 'megatron.bridge.models.qwen.qwen4_exp.modeling.model'
    parts = name.split('.')
    for i in range(1, len(parts)):
        part = '.'.join(parts[:i])
        if part not in sys.modules:
            module = types.ModuleType(part)
            module.__path__ = []
            monkeypatch.setitem(sys.modules, part, module)
    native = types.ModuleType(name)

    class NativeLayer:
        def __init__(self, *, config, submodules, layer_number, pg_collection, name):
            self.layer_number = layer_number + pg_collection.stage * 24
            self.submodules = submodules

    native.Qwen4ExpTransformerLayer = NativeLayer
    monkeypatch.setitem(sys.modules, name, native)
    qsa_name = 'qwen_sft.megatron.flash_next.qsa_layer'
    qsa = types.ModuleType(qsa_name)
    qsa._FlashNextQSAForward = type('_FlashNextQSAForward', (), {})
    monkeypatch.setitem(sys.modules, qsa_name, qsa)
    source = __import__('pathlib').Path(__file__).parents[2] / 'src/qwen_sft/megatron/flash_next/pp2_layers.py'
    spec = importlib.util.spec_from_file_location('qwen_sft.megatron.flash_next._test_pp2_layers', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    specs = [SimpleNamespace(submodules=f'global-{i + 1}') for i in range(48)]
    for stage in (0, 1):
        for local in (1, 4, 24):
            global_no = local + stage * 24
            layer = module.PP2HybridLayer(None, layer_specs=specs, layer_number=global_no,
                                          pg_collection=SimpleNamespace(stage=stage),
                                          add_layer_offset=False, pp_layer_offset=stage * 24)
            assert layer.layer_number == global_no and layer.submodules == f'global-{global_no}'
    with pytest.raises(ValueError, match='does not belong'):
        module.PP2HybridLayer(None, layer_specs=specs, layer_number=24,
                              pg_collection=SimpleNamespace(stage=1), pp_layer_offset=24)
