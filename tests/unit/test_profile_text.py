from types import SimpleNamespace

import numpy as np

from qwen4_train.data.windows import WindowKey
from qwen4_train.sft.conversation import SequenceLengths
from tools import profile_text


def test_compact_episode_spans_keep_the_previous_sample_order():
    spans = [(0, 3), (3, 19), (22, 5), (27, 7)]
    for count in (1, 8, 39):
        expected = list(profile_text._sample_indices(spans, count, seed=42))
        actual = list(profile_text._sample_indices(np.asarray(spans, dtype=np.int64), count, seed=42))
        assert actual == expected
        assert all(type(index) is int for index in actual)


def test_failed_window_does_not_contribute_to_profile(monkeypatch):
    actions = np.zeros((4, 128), dtype=np.float32)
    mask = actions == 0
    spec = SimpleNamespace(position=0, ratio=100)
    domain = SimpleNamespace(action={"normalization_mask": [False] * 128, "scale": [1.0] * 128,
                                     "clip_policy": "none"})

    def window(index):
        return SimpleNamespace(
            key=WindowKey("fixture", 0, index, 0, 0), domain="fixture", actions=actions,
            loss_mask=mask, control_mask=mask, temporal=mask.any(axis=1), time_s=np.arange(4) / 2,
            state=None, state_mask=None,
        )

    reader = SimpleNamespace(
        compact_episode_spans=lambda _spec: np.array([[0, 2]], dtype=np.int64),
        fetch=lambda source, index, epoch, **options: window(index),
        registry=SimpleNamespace(domains={"fixture": domain}),
    )

    def unexpanded_lengths(window, chunk):
        if window.key.episode_index == 0 and chunk.row_start == 2:
            raise ValueError("late failure after the first chunk")
        return (1000 if window.key.episode_index == 0 else 10), 4, 2

    encoder = SimpleNamespace(
        unexpanded_lengths=unexpanded_lengths,
        encode=lambda window, chunk, **options: SimpleNamespace(
            input_ids=(1, 2), targets=(-100, 2), pixel_values=np.zeros((1, 1)),
            image_grid_thw=np.array([[1, 2, 2]]), resized_hw=(32, 32), lengths=SequenceLengths(1, 1, 1, 1),
        ),
    )
    monkeypatch.setattr(profile_text, "_body_token_counts", lambda encoder, body: (1, 2))
    args = SimpleNamespace(
        windows_per_source=2, seed=42, real_images=True, chunk_rows=[2], include_whole=False,
        vision_token_budget=256, max_sequence_length=32, reserved_answer_tokens=16,
    )
    (summary,), weighted, traces, vision, failures = profile_text._scan(reader, [spec], encoder, args)
    key = window(1).key.digest()
    assert (summary["sampled_windows"], summary["completed_windows"], summary["questions"]) == (2, 1, 2)
    assert summary["physical_max"] == 14 and summary["sequence_overflow"] == 0
    assert weighted["2"]["physical"] == {14: 100.0}
    assert traces[0]["key"] == key and vision[0]["key"] == key and len(traces) == len(vision) == 1
    assert failures == [{"source": 0, "sample_index": 0, "error": "ValueError"}]
