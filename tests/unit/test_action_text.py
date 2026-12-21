import numpy as np
import pytest

from qwen4_train.sft.action_text import (
    ActionTextError,
    CHAT_END_ID,
    encode_actions,
    encode_state,
    enumerate_chunks,
    merge_chunks,
    parse_actions,
    select_chunk,
)


def _parse(body, **kwargs):
    return parse_actions(body, end_token_id=CHAT_END_ID, **kwargs)


def test_canonical_format_keeps_zero_missing_rows_and_full_width_tail():
    values = np.zeros((5, 128), dtype=np.float32)
    valid = np.zeros_like(values, dtype=bool)
    values[1, [0, 1, 7]] = [0.0625, -0.1875, 1.002]
    valid[1, [0, 1, 7]] = True
    valid[2, [0, 1, 7]] = True
    valid[3, [1, 9]] = True
    valid[4, :] = True
    time = np.array([0, -1e-9, 0.0000005, 0.0000015, 1.9])
    assert encode_state(values[1], valid[1]) == "state_d=0-1,7\nstate=62,-188,1002"
    assert encode_state(values[0], valid[0]) == "state=none"
    assert encode_state(None, None) == "state=none"
    chunks = enumerate_chunks(values, valid, time)
    assert chunks[0].body == "d=0-1,7\n1@0 62,-188,1002"
    assert chunks[1].body == "d=0-1,7\n2@0 0,0,0\nd=1,9\n3@2 0,0"
    assert chunks[2].request == "4..5"
    assert chunks[2].body == "d=0-127\n4@1900000 " + ",".join(["0"] * 128)
    whole = encode_actions(values, valid, time)
    assert whole.count("d=0-1,7") == 1


def test_random_windows_keep_all_supervised_elements_and_times():
    rng = np.random.default_rng(2419)
    for iteration in range(1000):
        count = int(rng.integers(1, 25))
        values = rng.uniform(-2.4, 2.4, size=(count, 128)).astype(np.float32)
        valid = rng.random(values.shape) < (iteration % 11) / 12
        valid[-1, 127] = True
        time = np.linspace(0, 1.99, count) + rng.random(count) * 1e-6
        values[~valid] = np.nan
        chunks = enumerate_chunks(values, valid, time, rows_per_chunk=1 + iteration % 4)
        decoded = merge_chunks(
            *(_parse(chunk.body, row_start=chunk.row_start, row_end=chunk.row_end, padded_rows=count) for chunk in chunks)
        )
        restored, mask, decoded_time = decoded.densify(count)
        assert np.array_equal(mask, valid)
        assert np.max(np.abs(restored[valid] - values[valid])) <= 0.0005001
        real_rows = valid.any(axis=1)
        assert np.max(np.abs(decoded_time[real_rows] - time[real_rows])) <= 0.500001e-6
        assert np.isnan(decoded_time[~real_rows]).all()


@pytest.mark.parametrize(("body", "code"), [
    ("d=128\n0@0 0", "DIMENSIONS"),
    ("d=0-3,3\n0@0 0", "DIMENSIONS"),
    ("d=0,1\n0@0 0,0", "DIMENSIONS"),
    ("d=6-2\n0@0 0", "DIMENSIONS"),
    ("d=0\n-1@0 0", "ROW_RANGE"),
    ("d=0\n2@0 0\n1@1 0", "ROW_ORDER"),
    ("d=0\n1@0 0\n1@0 0", "ROW_ORDER"),
    ("d=0\n0@1000 0\n1@0 0", "TIME_ORDER"),
    ("d=0\n0@2000001 0", "TIME_RANGE"),
    ("d=0-1\n0@0 1", "VALUE_COUNT"),
    ("d=0\n0@0 ", "INTEGER"),
    ("d=0\n0@0 01", "INTEGER"),
    ("d=0\n0@0 -0", "INTEGER"),
    ("d=0\n0@0 +1", "INTEGER"),
    ("d=0\n0@0 1e-3", "INTEGER"),
    ("d=0\n0@0 000000000000000000000000000000", "INTEGER_LENGTH"),
    ("d=0\n0@0 0\n<|im_end|>", "SYNTAX"),
    ("d=0\n0@0 0\n", "SYNTAX"),
    ("d=0\n0@0 0\narbitrary comment", "SYNTAX"),
    ("0@0 0", "HEADER"),
    ("d=0\n0@0 0\nd=0\n1@1 0", "HEADER"),
    ("d=0\n0@0 0\nd=1", "HEADER"),
    ("d=0\nd=1\n0@0 1", "HEADER"),
    ("", "EMPTY"),
])
def test_rejects_malformed_output(body, code):
    with pytest.raises(ActionTextError) as error:
        _parse(body)
    assert error.value.code == code


def test_rejects_missing_termination_and_profile_limits():
    body = "d=0-1\n1@0 1,2"
    for kwargs, code in [
        ({"end_token_id": None}, "TERMINATION"),
        ({"end_token_id": 248044}, "TERMINATION"),
        ({"row_start": 2, "row_end": 3}, "ROW_RANGE"),
        ({"padded_rows": 1}, "ROW_RANGE"),
        ({"max_bytes": 9}, "BYTE_LIMIT"),
        ({"max_elements": 1}, "ELEMENT_LIMIT"),
    ]:
        with pytest.raises(ActionTextError) as error:
            parse_actions(body, **({"end_token_id": CHAT_END_ID} | kwargs))
        assert error.value.code == code
    with pytest.raises(ActionTextError, match="ROW_ORDER"):
        merge_chunks(_parse(body), _parse(body))


def test_chunk_selection_rotates_only_nonempty_segments():
    values = np.zeros((9, 128), dtype=np.float32)
    valid = np.zeros_like(values, dtype=bool)
    valid[[1, 5, 8], 1] = True
    time = np.arange(9) * 0.1
    identity = dict(seed=42, source_position=5, episode_index=100, window_index=0)
    chosen = [select_chunk(values, valid, time, epoch=epoch, **identity) for epoch in range(4)]
    assert {chunk.request for chunk in chosen[:3]} == {"0..1", "4..5", "8..9"}
    assert chosen[-1] == chosen[0]
    assert select_chunk(values, valid, time, epoch=0, **identity) == chosen[0]
    assert [select_chunk(values, valid, time, epoch=0, **(identity | {"source_position": i})).row_start for i in range(8)] == [
        4, 0, 8, 4, 4, 8, 8, 4
    ]
    with pytest.raises(ActionTextError, match="DROP_SAMPLE"):
        enumerate_chunks(values, np.zeros_like(valid), time)
