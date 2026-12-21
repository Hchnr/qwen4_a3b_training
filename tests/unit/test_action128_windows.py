import math
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from qwen4_train.data import catalogs
from qwen4_train.data._cosmos.episode_metadata_cache import load_episode_metadata
from qwen4_train.data._cosmos.media_timeline import MediaTimeline, causal_indices, nearest_indices
from qwen4_train.data._cosmos.rows import BoundedRows
from qwen4_train.data.catalogs import Domain, Registry
from qwen4_train.data.errors import CatalogSchemaError
from qwen4_train.data.windows import Drop, WindowKey, WindowReader, _action_window, select_state


def transform(*, clip=True):
    return {
        "normalization_mask": [True] + [False] * 127,
        "scale": [2] + [1] * 127,
        "bias": [-1] + [0] * 127,
        "clip_min": -1 if clip else None,
        "clip_max": 1 if clip else None,
        "clip_policy": "clip" if clip else "none",
    }


def rows(timestamps, state_present, *, valid=None, control=None):
    count = len(timestamps)
    values = [[2.0, 0.0] + [9.0] * 126 for _ in timestamps]
    dim_masks = [[True, True] + [False] * 126] * count
    vector = pa.list_(pa.float32(), 128)
    mask = pa.list_(pa.bool_(), 128)
    return pa.table({
        "index": np.arange(102, 102 + count, dtype=np.int64),
        "episode_index": [14] * count,
        "timestamp": timestamps,
        "action": pa.array(values, type=vector),
        "action_dim_mask": pa.array(dim_masks, type=mask),
        "action_control_mask": pa.array(control or [[False] * 128] * count, type=mask),
        "action_valid": valid or [True] * count,
        "observation.state": pa.array(values, type=vector),
        "observation.state_mask": pa.array([[yes] + [False] * 127 for yes in state_present], type=mask),
    })


def test_current_state_uses_latest_only_and_tolerates_float32_boundary():
    observations = rows([0.0, 1.0, 2.0000001, 2.1], [True, True, False, True])
    assert select_state(observations, -1.0, transform()) == (None, None, None)
    assert select_state(observations, 2.0, transform()) == (None, None, None)
    state, mask, dt = select_state(observations, 1.5, transform())
    assert state.tolist() == [1] + [0] * 127
    assert int(mask.sum()) == 1
    assert dt == -0.5


def test_action_preserves_invalid_rows_zero_dimensions_and_tail_padding():
    observations = rows([0.0, 1.0, 1.7, 2.0], [True] * 4, valid=[True, False, True, True])
    domain = Domain(0, "robot/eef", "robot", "eef20", transform(clip=False), transform(), 0, 32)
    action, dims, control, times, temporal, valid, loss = _action_window(
        observations, 0.0, 1.8, 2.0, domain, WindowKey("digest", 0, 14, 0, 0),
    )
    assert temporal.tolist() == [True, True, True, False]
    assert valid.tolist() == [True, False, True, False]
    assert times.tolist() == [0.0, 1.0, 1.7, 2.2]
    assert action[:, 0].tolist() == [3.0, 3.0, 3.0, 0.0]
    assert not action[:, 1:].any()
    assert dims[:, 1].tolist() == [True, True, True, False]
    assert not control.any()
    assert loss[:, 1].tolist() == [True, False, True, False]


def test_action_rejects_bad_time_control_and_no_target():
    domain = Domain(0, "robot/eef", "robot", "eef20", transform(), transform(), 0, 32)
    key = WindowKey("digest", 0, 14, 0, 0)
    with pytest.raises(CatalogSchemaError, match="strictly increasing"):
        _action_window(rows([0.0, 0.0], [True] * 2), 0, 2, 1, domain, key)
    with pytest.raises(CatalogSchemaError, match="control mask"):
        _action_window(rows([0.0], [True], control=[[True] * 128]), 0, 2, 1, domain, key)
    assert _action_window(rows([0.0], [True], valid=[False]), 0, 2, 1, domain, key) == Drop(
        "all_action_invalid", key, {"rows": 1},
    )


def test_episode_reader_checks_boundaries_and_uncompressed_group_limit(tmp_path):
    path = tmp_path / "rows.parquet"
    pq.write_table(rows([0.0, 0.5, 1.0], [True] * 3), path, row_group_size=2)
    episode = {"episode_index": 14, "dataset_from_index": 102, "dataset_to_index": 105, "length": 3}
    assert BoundedRows().episode_rows(path, episode, use_state=True).num_rows == 3
    with pytest.raises(CatalogSchemaError, match="oversized"):
        BoundedRows(max_row_group_bytes=1).episode_rows(path, episode, use_state=True)
    with pytest.raises(CatalogSchemaError, match="episode boundary"):
        BoundedRows().episode_rows(path, {**episode, "episode_index": 999}, use_state=True)


def test_episode_reader_uses_scalar_index_leaf_for_row_group_pruning(tmp_path):
    observations = rows([0.0, 0.5, 1.0, 1.5], [True] * 4)
    observations = observations.add_column(0, "provenance", pa.array([{"a": 100, "b": 200}] * 4))
    path = tmp_path / "reordered.parquet"
    pq.write_table(observations, path, row_group_size=2)
    episode = {"episode_index": 14, "dataset_from_index": 104, "dataset_to_index": 106, "length": 2}

    reader = BoundedRows()
    visited = []
    read_tables = reader._episode_tables

    def track_tables(path, index, columns):
        visited.append(index)
        return read_tables(path, index, columns)

    reader._episode_tables = track_tables
    result = reader.episode_rows(path, episode, use_state=True)
    assert visited == [1]
    assert result["index"].to_pylist() == [104, 105]


def test_caption_index_cannot_alias_an_unrelated_episode(tmp_path):
    path = tmp_path / "captions.jsonl"
    path.write_text('{"source_task_description":"first"}\n{"source_task_description":"last"}\n')
    reader = BoundedRows()
    assert reader.caption(path, 0)["source_task_description"] == "first"
    assert reader.caption(path, 1)["source_task_description"] == "last"
    for invalid in (-1, 2, None, True, 0.0):
        with pytest.raises(CatalogSchemaError, match="caption_index"):
            reader.caption(path, invalid)


def test_alias_resolution_maps_broken_absolute_symlinks(tmp_path, monkeypatch):
    alias = tmp_path / "share/mixed"
    canonical = tmp_path / "share-mixed"
    monkeypatch.setattr(catalogs, "ALIAS_ROOT", alias)
    monkeypatch.setattr(catalogs, "CANONICAL_ROOT", canonical)
    canonical.mkdir()
    output = canonical / "payload"
    output.write_text("abc")
    root = tmp_path / "dataset"
    root.mkdir()
    (root / "link").symlink_to(alias / "payload")
    assert catalogs.resolve_path(root, "link") == output
    assert catalogs.resolve_path(root, alias / "payload") == output
    with pytest.raises(CatalogSchemaError, match="local paths"):
        catalogs.resolve_path(root, "https://example.com/asset")


def test_causal_clock_does_not_choose_future_nearest_or_slow_motion_frame(tmp_path):
    keys = np.array([0.0, 1.0, 2.0])
    assert nearest_indices(keys, np.array([1.5])).tolist() == [2]
    assert causal_indices(keys, np.array([1.5])).tolist() == [1]
    with pytest.raises(CatalogSchemaError, match="no observation"):
        causal_indices(keys, np.array([-0.25]))
    np.savez(tmp_path / "times.npz", main=np.arange(0, 3, 0.25))
    episode = {"source_times_path": "times.npz"}
    view = {"role": "main", "from_timestamp": 0.5, "to_timestamp": 2.0,
            "time_scale": 0.5, "source_fps": 4.0, "timeline_key": "main"}
    table = pa.table({"timestamp": [0.0, 1.0, 2.1]})
    query, index, info = MediaTimeline().resolve(tmp_path, episode, view, [1.9], table, causal=True)
    assert query.tolist() == [1.0] and index.tolist() == [4]
    assert info["selected_row_timestamps_sec"] == [1.0]


def test_episode_cache_cold_hit_filter_and_invalidation(tmp_path):
    publication = tmp_path / "published"
    episode_dir = publication / "meta/episodes/chunk-000"
    episode_dir.mkdir(parents=True)
    path = episode_dir / "file-000.parquet"
    example = {
        "episode_index": 7,
        "action_domain": "robot/eef",
        "action_space": "eef20",
        "embodiment_name": "robot",
        "duration_seconds": 2.03,
        "fps": 30.0,
        "length": 61,
        "data_path": "data.parquet",
        "dataset_from_index": 0,
        "dataset_to_index": 61,
        "caption_path": "caption.jsonl",
        "caption_index": 0,
        "video_views": [{"role": "main", "storage": "video_file"}],
        "view_mapping": {"main": "head"},
        "data_role": "training",
        "training_eligible": True,
        "split": "val",
    }
    table = pa.Table.from_pylist([
        {**example, "episode_index": 3, "training_eligible": False},
        example,
        {**example, "episode_index": 8, "data_role": "test"},
    ])
    pq.write_table(table, path)
    fresh = load_episode_metadata(publication, cache_dir="")
    cold = load_episode_metadata(publication, cache_dir=tmp_path / "cache")
    hit = load_episode_metadata(publication, cache_dir=tmp_path / "cache")
    assert not fresh.cache_hit and not cold.cache_hit and hit.cache_hit
    assert fresh.episodes.equals(cold.episodes) and fresh.episodes.equals(hit.episodes)
    assert fresh.summary == cold.summary == hit.summary
    assert hit.counts.tolist() == [math.ceil(example["duration_seconds"] / 2)]
    assert hit.episodes["episode_index"].to_pylist() == [7]
    pq.write_table(table.slice(1, 1), path)
    invalidated = load_episode_metadata(publication, cache_dir=tmp_path / "cache")
    assert invalidated.cache_path != hit.cache_path
    assert invalidated.episodes.equals(hit.episodes)


def test_worker_reader_forks_episode_snapshot_and_compact_spans(monkeypatch, tmp_path):
    spec = SimpleNamespace(position=1, root=tmp_path, identity="fixture:1")
    snapshot = SimpleNamespace(
        episodes=pa.table({"episode_index": [10, 34, 51]}),
        summary={"storages": [], "domain_embodiments": []},
        counts=np.array([2, 3, 2], dtype=np.int64),
        ends=np.array([2, 5, 7], dtype=np.int64),
    )
    calls = []

    def load(root, **options):
        calls.append(root)
        return snapshot

    monkeypatch.setattr("qwen4_train.data.windows.load_episode_metadata", load)
    with WindowReader([spec], Registry({}, {}, "fixture", {})) as parent:
        spans = parent.compact_episode_spans(spec)
        assert spans.tolist() == [[0, 2], [2, 3], [5, 2]]
        assert spans.dtype == np.int64
        assert not spans.flags.writeable
        first, second = parent.fork(), parent.fork()
    with first, second:
        assert first.metadata(spec) is second.metadata(spec) is snapshot
        assert not snapshot.ends.flags.writeable and not snapshot.counts.flags.writeable
    assert calls == [tmp_path]
