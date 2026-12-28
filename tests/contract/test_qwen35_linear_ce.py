import sys
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from qwen_sft.megatron.linear_ce import enable_chunked_head, enable_cut_cross_entropy


@pytest.mark.parametrize("enable", [enable_cut_cross_entropy, partial(enable_chunked_head, chunk_rows=2)])
def test_linear_ce_preserves_shifted_rows_gradients_and_output_hooks(monkeypatch, enable):
    modeling = pytest.importorskip("megatron.bridge.models.qwen.qwen35.modeling.hybrid_model")

    class Decoder(torch.nn.Module):
        def forward(self, *, hidden_states, **_):
            return hidden_states

    class Head(torch.nn.Linear):
        gather_output = False

        def forward(self, hidden_states, **_):
            return super().forward(hidden_states), None

    def reference_kernel(hidden, weight, labels, *, shift, reduction, impl):
        assert (shift, reduction, impl) == (0, "none", "cce_exact")
        logits = F.linear(hidden, weight).flatten(0, 1)
        return F.cross_entropy(logits, labels.flatten(), reduction="none").view_as(labels)

    monkeypatch.setitem(sys.modules, "cut_cross_entropy", SimpleNamespace(linear_cross_entropy=reference_kernel))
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
