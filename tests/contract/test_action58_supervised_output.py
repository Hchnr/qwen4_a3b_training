from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from qwen_sft.megatron.supervised_output import enable_supervised_output, prepare_supervised_output


@pytest.mark.parametrize(("module", "cls"), [
    ("megatron.bridge.models.qwen.qwen4_exp.modeling.model", "Qwen4ExpHybridModel"),
    ("megatron.bridge.models.qwen.qwen35.modeling.hybrid_model", "Qwen35VLHybridLanguageModel"),
])
def test_hybrid_forward_projects_only_supervised_rows(module, cls):
    model_type = getattr(pytest.importorskip(module), cls)
    from qwen_sft.megatron.packing import action58_packed_seq_params

    class Decoder(torch.nn.Module):
        def forward(self, *, hidden_states, **kwargs):
            return hidden_states

    class OutputLayer(torch.nn.Linear):
        gather_output = False

        def __init__(self):
            super().__init__(4, 12, bias=False, dtype=torch.float64)
            self.row_counts = []

        def forward(self, hidden_states, *, weight, runtime_gather_output, output_dtype=None):
            assert weight is None and runtime_gather_output is None and output_dtype is None
            self.row_counts.append(hidden_states.shape[0])
            return super().forward(hidden_states), None

    # Bypass parameter construction while exercising each model's real forward and
    # the inherited HybridModel projection and cross-entropy control flow.
    language = model_type.__new__(model_type)
    torch.nn.Module.__init__(language)
    language.config = SimpleNamespace(
        mtp_num_layers=None, context_parallel_size=1, ple_layer_ids=(),
        mhc_num_residual_streams=1, moe_num_hash_layers=0, sequence_parallel=False,
        fine_grained_activation_offloading=False, moe_paged_stash=False, use_mup=False,
        freeze_base_model_for_mtp=False,
    )
    language.pg_collection = SimpleNamespace(tp=None)
    language.tp_group = None
    language.position_embedding_type = "none"
    language.rotary_pos_emb = None
    language._has_custom_layers = False
    language.hybrid_layer_config_list = None
    language.mtp_process = False
    language.post_process = True
    language.share_embeddings_and_output_weights = False
    language.decoder = Decoder()
    language.output_layer = OutputLayer()

    def cpu_cross_entropy(logits, labels, _tp_group):
        return F.cross_entropy(logits.squeeze(1), labels.squeeze(1), reduction="none").unsqueeze(1)

    language.vocab_parallel_cross_entropy = cpu_cross_entropy
    input_ids = torch.arange(8).unsqueeze(0)
    hidden = torch.arange(32, dtype=torch.float64).reshape(8, 1, 4).div(16).requires_grad_()
    mask = torch.tensor([[0, 1, 1, 0, 0, 1, 0, 0]], dtype=torch.bool)
    packed = action58_packed_seq_params(input_ids, (3, 5))
    packed.supervised_output = prepare_supervised_output(mask, tp_size=1, device="cpu")

    call = dict(decoder_input=hidden, labels=input_ids, packed_seq_params=packed)
    expected = language(input_ids, None, None, **call) * mask
    params = (hidden, language.output_layer.weight)
    expected_grads = torch.autograd.grad(expected.sum(), params)
    enable_supervised_output([SimpleNamespace(language_model=language)])
    actual = language(input_ids, None, None, **call)
    actual_grads = torch.autograd.grad(actual.sum(), params)
    unlabeled = language(input_ids, None, None, **{**call, "labels": None})

    assert language.output_layer.row_counts == [8, 3, 8]
    assert unlabeled.shape == (1, 8, 12)
    torch.testing.assert_close(expected, actual)
    for reference, result in zip(expected_grads, actual_grads, strict=True):
        torch.testing.assert_close(reference, result)
