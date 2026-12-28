import sys
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from qwen_sft.megatron.linear_ce import enable_chunked_head, enable_cut_cross_entropy, enable_masked_head


def _language():
    modeling = pytest.importorskip("megatron.bridge.models.qwen.qwen35.modeling.hybrid_model")

    class Decoder(torch.nn.Module):
        def forward(self, *, hidden_states, **_):
            return hidden_states

    class Head(torch.nn.Linear):
        gather_output = False

        def forward(self, hidden_states, **_):
            return super().forward(hidden_states), None

    cls = modeling.Qwen35VLHybridLanguageModel
    language = cls.__new__(cls)
    torch.nn.Module.__init__(language)
    language.config = SimpleNamespace(
        mtp_num_layers=None, context_parallel_size=1, sequence_parallel=False, moe_num_hash_layers=0,
        fine_grained_activation_offloading=False, moe_paged_stash=False, use_mup=False,
        freeze_base_model_for_mtp=False, mhc_num_residual_streams=1,
    )
    language.tp_group = None
    language.position_embedding_type = "none"
    language.rotary_pos_emb = None
    language._has_custom_layers = False
    language.hybrid_layer_config_list = None
    language.mtp_process = False
    language.post_process = True
    language.share_embeddings_and_output_weights = False
    language.decoder = Decoder()
    language.output_layer = Head(4, 12, bias=False)
    language.vocab_parallel_cross_entropy = lambda x, y, _pg: F.cross_entropy(
        x.flatten(0, 1), y.flatten(), reduction="none",
    ).view_as(y)
    return language


@pytest.mark.parametrize("enable", [enable_cut_cross_entropy, partial(enable_chunked_head, chunk_rows=2)])
def test_linear_ce_preserves_shifted_rows_gradients_and_output_hooks(monkeypatch, enable):
    language = _language()
    def reference_kernel(hidden, weight, labels, *, shift, reduction, impl):
        assert (shift, reduction, impl) == (0, "none", "cce_exact")
        logits = F.linear(hidden, weight).flatten(0, 1)
        return F.cross_entropy(logits, labels.flatten(), reduction="none").view_as(labels)

    monkeypatch.setitem(sys.modules, "cut_cross_entropy", SimpleNamespace(linear_cross_entropy=reference_kernel))
    labels = torch.tensor([[7, 2, 0, 3, 1, 9, 10, 5]])
    hidden = torch.randn(8, 1, 4, requires_grad=True)
    mask = torch.tensor([[1, 0, 0, 1, 1, 0, 1, 0]])
    params = (hidden, language.output_layer.weight)
    kwargs = dict(decoder_input=hidden, labels=labels)
    before = language(labels, None, None, **kwargs)
    expected = torch.autograd.grad((before * mask).sum(), params)

    entries = []
    language.output_layer.register_forward_pre_hook(lambda _m, _args: entries.append(True))
    enable([SimpleNamespace(language_model=language)])
    after = language(labels, None, None, **kwargs)
    actual = torch.autograd.grad((after * mask).sum(), params)
    untargeted = language(labels, None, None, decoder_input=hidden)

    torch.testing.assert_close(after, before)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b)
    assert entries == [True, True]
    assert untargeted.shape == (1, 8, 12)


def test_masked_head_uses_action58_sum_native_count_and_reporting(monkeypatch):
    from megatron.core.pipeline_parallel.schedules import forward_step_calc_loss
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.training.forward_steps import llm_step
    from qwen_sft.megatron.step import action_vl_forward_step

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = _language()
            self.hidden = torch.nn.Parameter(torch.randn(8, 1, 4))
            self.config = TransformerConfig(num_layers=1, hidden_size=8, num_attention_heads=2,
                                            calculate_per_token_loss=True)

        def forward(self, *, input_ids, labels, packed_seq_params, **_):
            return self.language_model(input_ids, None, None, labels=labels, decoder_input=self.hidden,
                                       packed_seq_params=packed_seq_params)

    rerun = Mock()
    safety = SimpleNamespace(check_for_nan_in_loss=True, check_for_spiky_loss=False)
    monkeypatch.setattr(llm_step, "get_rerun_state_machine", lambda: rerun)
    monkeypatch.setattr(llm_step, "get_run_config", lambda: SimpleNamespace(rerun_state_machine=safety))
    torch.manual_seed(7)
    model = Model()
    mask = torch.tensor([[0., 1.5, -.25, .75, 1., 0., 1., 0.]])
    batch = SimpleNamespace(input_ids=torch.arange(8)[None, :], labels=torch.tensor([[0, 5, 7, 7, 3, 0, 11, 2]]),
                            loss_mask=mask, position_ids=None, segment_lengths=(3, 5),
                            pixel_values=torch.empty(0), image_grid_thw=torch.empty(0, 3, dtype=torch.long))

    def run(enabled):
        observed, reports = [], []
        output, loss_fn = action_vl_forward_step(iter([batch]), model, loss_reports=observed, masked_head=enabled)
        loss, count = forward_step_calc_loss(model, output, loss_fn, model.config, None, False, 4, reports,
                                             cp_group_size=1, is_last_stage=True)
        assert output.shape == (() if enabled else batch.labels.shape)
        assert count.item() == int(mask.sum())
        torch.testing.assert_close(reports[0]["lm loss"], observed[0], rtol=0, atol=0)
        torch.testing.assert_close(observed[0], torch.stack((loss.detach(), count)), rtol=0, atol=0)
        return loss.detach(), count, *torch.autograd.grad(loss, tuple(model.parameters()))

    expected = run(False)
    enable_masked_head([model], chunk_rows=3)
    actual = run(True)
    assert rerun.validate_result.call_count == 4
    for result, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, ref)
