import numpy as np
import pytest

torch = pytest.importorskip("torch")

from qwen_sft.data.tulu import pack_text, text_sample
from qwen_sft.sft.conversation import PAD_ID


def test_text_packing_resets_positions_and_excludes_prompt_and_padding():
    first = text_sample(np.array([[1, -100], [2, 3], [3, -100], [4, 5]]))
    second = text_sample(np.array([[6, -100], [7, 8]]))
    batch = pack_text([first, second], 10, 4)
    assert batch.input_ids.tolist() == [[1, 2, 3, 4, 6, 7] + [PAD_ID] * 4]
    assert batch.labels.tolist() == [[0, 3, 0, 5, 0, 8, 0, 0, 0, 0]]
    assert batch.loss_mask.tolist() == [[0, 1, 0, 1, 0, 1, 0, 0, 0, 0]]
    assert batch.segment_lengths == (4, 2, 2, 2)
    assert batch.position_ids.tolist() == [[[0, 1, 2, 3, 0, 1, 0, 1, 0, 1]]] * 3
    assert batch.lengths.answer == 3 and batch.padding_tokens == 4
    assert not batch.pixel_values.numel() and not batch.image_grid_thw.numel()


def test_text_requires_assistant_tokens_and_complete_documents():
    with pytest.raises(ValueError):
        text_sample(np.array([[1, -100]]))
    sample = text_sample(np.array([[1, 2], [2, 3]]))
    with pytest.raises(ValueError):
        pack_text([sample, sample], 3, 3)
    assert pack_text([sample], 2, 2).segment_lengths == (2,)
