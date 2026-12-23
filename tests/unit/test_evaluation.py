import math
from types import SimpleNamespace

import numpy as np
import pytest

from qwen_sft.evaluation.generate import HFGenerator
from qwen_sft.evaluation.metrics import score_answer, summarize_answers
from qwen_sft.sft.action_text import ActionChunk, CHAT_END_ID
from qwen_sft.sft.conversation import EncodedPrompt, IMAGE_TOKEN_ID


def test_metrics_keep_invalid_answers_and_missed_dimensions_in_the_denominator():
    reference = ActionChunk("d=0-1\n0@0 1000,200\n1@33333 -200,150", 0, 1)
    first = score_answer(reference, "d=0,2\n0@8 900,10", end_token_id=CHAT_END_ID)
    assert first.error is None
    assert first.normalized.report() == pytest.approx({"elements": 1, "mae": 0.1, "rmse": 0.1})
    assert first.missing_rows == 1 and not first.structure_exact
    second = score_answer(reference, reference.body, end_token_id=None)
    assert second.error == "TERMINATION" and second.missing_rows == 2
    aggregate = summarize_answers([("eef", first), ("joint", second)])
    assert aggregate["parseable_rate"] == 0.5
    assert aggregate["structure_exact_rate"] == 0
    assert aggregate["reference_elements"] == 8
    assert aggregate["generated_elements"] == 2
    assert aggregate["dimension_recall"] == 1 / 8
    assert aggregate["dimension_precision"] == 1 / 2
    assert aggregate["absolute_time_error_us"]["p95"] == 8


def test_unquantized_and_physical_error_report_only_matching_dimensions():
    reference = ActionChunk("d=1-2\n0@0 1000,123", 0, 0)
    raw_normalized = np.zeros((1, 128))
    raw_normalized[0, (1, 2)] = (1.0, 0.1234)
    transform = {
        "normalization_mask": [dimension == 1 for dimension in range(128)],
        "scale": [2.0] * 128,
        "bias": [5.0] * 128,
        "clip_min": -1.0,
        "clip_max": 1.0,
    }
    score = score_answer(
        reference, "d=1-2\n0@0 900,123", end_token_id=CHAT_END_ID, truth_actions=raw_normalized, transform=transform,
    )
    assert score.structure_exact and not score.values_exact
    assert score.reference_at_clip_bound == 1 and score.quantization.count == 2
    assert score.quantization.report()["mae"] == pytest.approx(0.0002)
    assert score.physical_by_dim[1].report()["mae"] == pytest.approx(0.05)
    assert score.physical_by_dim[2].report()["mae"] == pytest.approx(0.0004)
    assert score.normalized.report()["rmse"] == pytest.approx(math.sqrt((0.1**2 + 0.0004**2) / 2))


@pytest.mark.parametrize(("model_type", "model_class", "mtp_layers"), [
    ("qwen4_moe", "Qwen4MoeForConditionalGeneration", "num_mtp_layers"),
    ("qwen3_5", "Qwen3_5ForConditionalGeneration", "mtp_num_hidden_layers"),
])
def test_offline_hf_loading_disables_hub_kernels(monkeypatch, tmp_path, model_type, model_class, mtp_layers):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    module = pytest.importorskip(f"transformers.models.{model_type}.modeling_{model_type}")
    config = SimpleNamespace(
        model_type=model_type, architectures=[model_class],
        vision_config=object(), text_config=SimpleNamespace(**{mtp_layers: 1}),
    )
    model = SimpleNamespace(eval=lambda: model)
    weights = {"model.weight": SimpleNamespace(dtype="BF16", shape=(2, 2))}
    monkeypatch.setattr("qwen_sft.evaluation.generate.inspect_weights", lambda path: weights)
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *args, **kwargs: config)

    def load_checkpoint(path, **kwargs):
        assert path == tmp_path
        assert kwargs["local_files_only"] and not kwargs["use_kernels"]
        assert getattr(kwargs["config"].text_config, mtp_layers) == 0
        assert kwargs["dtype"] == torch.bfloat16
        return model, {}

    monkeypatch.setattr(getattr(module, model_class), "from_pretrained", staticmethod(load_checkpoint))

    generator = HFGenerator.from_pretrained(tmp_path, reference=tmp_path, processor=object())

    assert generator.model is model


@pytest.mark.parametrize("ends", [True, False])
def test_hf_greedy_generation_uses_prompt_only_and_observes_exact_end_id(ends):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    class Model:
        def get_input_embeddings(self):
            return SimpleNamespace(weight=torch.zeros(1))

        def generate(self, *, input_ids, mm_token_type_ids, generation_config, streamer, **kwargs):
            assert input_ids.tolist() == [[37, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 48]]
            assert mm_token_type_ids.tolist() == [[0, 1, 1, 0]]
            assert (kwargs["image_grid_thw"] == torch.tensor([[1, 2, 4]])).all()
            assert not generation_config.do_sample and generation_config.num_beams == 1
            assert generation_config.max_new_tokens == 2
            assert generation_config.eos_token_id == CHAT_END_ID
            streamer.put(input_ids.cpu())
            streamer.put(torch.tensor(123))
            return torch.cat([input_ids, torch.tensor([[123, CHAT_END_ID if ends else 124]])], dim=1)

    processor = SimpleNamespace(
        create_mm_token_type_ids=lambda rows: [[int(token == IMAGE_TOKEN_ID) for token in row] for row in rows],
        tokenizer=SimpleNamespace(decode=lambda ids: " ".join(map(str, ids))),
    )
    prompt = EncodedPrompt((37, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 48), torch.zeros((8, 1536)),
                           torch.tensor([[1, 2, 4]]), (32, 64), 2)
    result = HFGenerator(Model(), processor).generate(prompt, answer_tokens=2)
    assert result.tokens == 2
    assert result.first_token_s is not None and 0 <= result.first_token_s <= result.total_s
    if ends:
        assert result.end_token_id == CHAT_END_ID and result.body == "123" and result.finish_reason == "eos"
    else:
        assert result.end_token_id is None and result.body == "123 124" and result.finish_reason == "answer_budget"
