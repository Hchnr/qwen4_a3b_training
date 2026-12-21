from types import SimpleNamespace

import pytest

from qwen4_train.sft.conversation import IMAGE_TOKEN_ID
from qwen4_train.train_fsdp import _answer_loss, learning_rate


def test_fsdp_loss_uses_action58_shifted_labels_and_only_answer_positions():
    torch = pytest.importorskip("torch")
    logits = torch.tensor([[[7.0, 0.0], [0.0, 2.0], [3.0, 0.0], [0.0, 7.0]]])
    batch = SimpleNamespace(input_ids=torch.tensor([[1, IMAGE_TOKEN_ID, 2, 3]]), labels=torch.tensor([[1, 1, 0, 0]]),
                            loss_mask=torch.tensor([[0, 1, 1, 0]]), pixel_values=torch.zeros((1, 3)),
                            image_grid_thw=torch.tensor([[1, 1, 1]]))

    def model(**values):
        assert torch.equal(values["input_ids"], batch.input_ids)
        assert values["mm_token_type_ids"].tolist() == [[0, 1, 0, 0]]
        assert values["pixel_values"].dtype == torch.bfloat16
        assert not values["use_cache"] and "labels" not in values
        return SimpleNamespace(logits=logits)

    expected = torch.nn.functional.cross_entropy(logits[0, 1:3], torch.tensor([1, 0]), reduction="sum")
    assert torch.equal(_answer_loss(model, batch, "cpu", torch), expected)


def test_fsdp_learning_rate_preserves_update_index_at_warmup_and_cosine_end():
    train = SimpleNamespace(warmup_iters=4, train_iters=20, lr=1e-5, min_lr=1e-6)
    assert learning_rate(train, 0) == 0
    assert learning_rate(train, 2) == pytest.approx(5e-6)
    assert learning_rate(train, 4) == pytest.approx(1e-5)
    assert learning_rate(train, 12) == pytest.approx(5.5e-6)
    assert learning_rate(train, 20) == pytest.approx(1e-6)
