# Adapted from cosmos-framework-pwm at e41e0ad0218b0ca80d8dbaf2213d02853e08da01.
# License and source paths: third_party/cosmos_data/.
"""Bounded Action128 episode frame and caption reads from Cosmos."""

import json
import logging
import os
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ..errors import CatalogSchemaError

log = logging.getLogger(__name__)


class BoundedRows:
    """PID-aware handles, bounded frame caches, and bounded JSONL indexes."""

    def __init__(self, capacity: int = 8, max_row_group_bytes: int = 256 * 1024**2):
        if (
            isinstance(max_row_group_bytes, bool)
            or not isinstance(max_row_group_bytes, int)
            or max_row_group_bytes <= 0
        ):
            raise ValueError("max_row_group_bytes must be a positive integer")
        self.capacity = capacity
        self.max_row_group_bytes = max_row_group_bytes
        self._reset()

    def _reset(self):
        self.pid = os.getpid()
        self.handles = OrderedDict()
        self.offsets = OrderedDict()
        self.group_key = None
        self.group = None
        self.episode_key = None
        self.episode = None

    def __getstate__(self):
        return {
            "capacity": self.capacity,
            "max_row_group_bytes": self.max_row_group_bytes,
        }

    def __setstate__(self, state):
        self.capacity = state["capacity"]
        self.max_row_group_bytes = state.get("max_row_group_bytes", 256 * 1024**2)
        self._reset()

    def parquet(self, path: Path):
        if self.pid != os.getpid():
            self._reset()
        key = str(path)
        if key not in self.handles:
            self.handles[key] = pq.ParquetFile(path)
        self.handles.move_to_end(key)
        while len(self.handles) > self.capacity:
            _, old = self.handles.popitem(last=False)
            old.close()
        return self.handles[key]

    def row_group(self, path: Path, index: int, columns=None):
        handle = self.parquet(path)
        size = handle.metadata.row_group(index).total_byte_size
        if size > self.max_row_group_bytes:
            raise CatalogSchemaError(
                f"oversized Action128 row group: {path}:{index}; "
                f"uncompressed_bytes={size}, limit_bytes={self.max_row_group_bytes} "
                "(dataloader_train.media.action_max_row_group_bytes)"
            )
        key = (str(path), index, tuple(columns) if columns else None)
        if key != self.group_key:
            # Drop our old Arrow buffers before decoding the next group. RHS
            # evaluation otherwise keeps both groups resident during the read.
            # Invalidate the key too so a failed read cannot return a stale hit.
            self.group = None
            self.group_key = None
            # Physical loader processes already provide parallel reads. Avoid
            # invoking Arrow's column thread pool inside a forked worker.
            # faulthandler shows native read stacks but cannot include frame
            # locals. Record the exact file if an individual read is slow.
            warning = threading.Timer(
                30.0,
                log.warning,
                args=(
                    f"Action128 Parquet read still running after 30s: pid={os.getpid()}, "
                    f"path={path}, row_group={index}, uncompressed_bytes={size}, columns={columns}",
                ),
            )
            warning.daemon = True
            warning.start()
            try:
                self.group = handle.read_row_group(index, columns=columns, use_threads=False)
            finally:
                warning.cancel()
            self.group_key = key
        return self.group

    def _episode_tables(self, path: Path, index: int, columns):
        handle = self.parquet(path)
        size = handle.metadata.row_group(index).total_byte_size
        if (
            size < 64 * 1024**2 and handle.metadata.row_group(index).num_rows < 65536
        ) or size > self.max_row_group_bytes:
            # Preserve the existing size-limit error and small-group cache.
            yield self.row_group(path, index, columns)
            return
        self.group = None
        self.group_key = None
        warning = threading.Timer(
            30.0,
            log.warning,
            args=(
                f"Action128 Parquet read still running after 30s: pid={os.getpid()}, "
                f"path={path}, row_group={index}, uncompressed_bytes={size}, columns={columns}, mode=streaming",
            ),
        )
        warning.daemon = True
        warning.start()
        try:
            for batch in handle.iter_batches(batch_size=8192, row_groups=[index], columns=columns, use_threads=False):
                yield pa.Table.from_batches([batch])
        finally:
            warning.cancel()

    def episode_rows(self, path: Path, episode: dict, *, use_state=False, video_only=False):
        # Published files may include nullable provenance/eligibility columns.
        # Read and validate only the frame fields consumed by Action128 training.
        columns = (
            "index",
            "episode_index",
            "timestamp",
            "action",
            "action_dim_mask",
            "action_control_mask",
            "action_valid",
        )
        if use_state:
            columns += ("observation.state", "observation.state_mask")
        if video_only:
            columns = ("index", "episode_index", "timestamp")
        handle = self.parquet(path)
        from .media_timeline import episode_views

        views = episode_views(episode) if "video_views" in episode else []
        mapping_columns = {v["pts_column"] for v in views if v.get("pts_column")}
        for key in mapping_columns:
            if key not in handle.schema_arrow.names:
                raise CatalogSchemaError(f"missing declared video PTS column {key}: {path}")
        mapping_columns.update(k for k in ("source_media_pts", "source_frame_id") if k in handle.schema_arrow.names)
        columns += tuple(sorted(mapping_columns))
        episode_key = (
            str(path),
            episode["episode_index"],
            episode["dataset_from_index"],
            episode["dataset_to_index"],
            episode["length"],
            use_state,
            tuple(columns),
            self.max_row_group_bytes,
        )
        if self.episode_key == episode_key:
            return self.episode
        self.episode_key = None
        self.episode = None
        typed_fields = [
            ("action", pa.float32()),
            ("action_dim_mask", pa.bool_()),
            ("action_control_mask", pa.bool_()),
        ]
        if use_state:
            typed_fields += [
                ("observation.state", pa.float32()),
                ("observation.state_mask", pa.bool_()),
            ]
        if video_only:
            typed_fields = []
        for key, dtype in typed_fields:
            if key not in handle.schema_arrow.names:
                raise CatalogSchemaError(f"missing Action128 field {key}: {path}")
            actual = handle.schema_arrow.field(key).type
            if not pa.types.is_fixed_size_list(actual) or actual.list_size != 128 or actual.value_type != dtype:
                raise CatalogSchemaError(f"{key} must be fixed-size {dtype}[128], got {actual}: {path}")
        for key in (
            ("index", "episode_index", "timestamp")
            if video_only
            else ("index", "episode_index", "timestamp", "action_valid")
        ):
            if key not in handle.schema_arrow.names:
                raise CatalogSchemaError(f"missing Action128 field {key}: {path}")
        if not video_only and handle.schema_arrow.field("action_valid").type != pa.bool_():
            raise CatalogSchemaError("action_valid must be boolean")
        # Row-group metadata is indexed by Parquet leaves. Leading nested
        # fields can make the Arrow top-level ordinal select another column.
        index_col = next(
            (i for i in range(handle.metadata.num_columns) if handle.schema.column(i).path == "index"),
            None,
        )
        if index_col is None:
            raise CatalogSchemaError(f"expected a scalar Action128 index field: {path}")
        start, end = episode["dataset_from_index"], episode["dataset_to_index"]
        parts = []
        largest_group_bytes = 0
        for i in range(handle.num_row_groups):
            stats = handle.metadata.row_group(i).column(index_col).statistics
            if stats and stats.has_min_max and (stats.max < start or stats.min >= end):
                continue
            largest_group_bytes = max(largest_group_bytes, handle.metadata.row_group(i).total_byte_size)
            for table in self._episode_tables(path, i, columns):
                largest_group_bytes = max(largest_group_bytes, table.nbytes)
                keep = pc.and_(
                    pc.greater_equal(table["index"], start),
                    pc.less(table["index"], end),
                )
                part = table.filter(keep)
                if part.num_rows:
                    parts.append(part)
        if not parts:
            raise CatalogSchemaError(f"episode {episode['episode_index']} has no rows in {path}")
        result = pa.concat_tables(parts)
        null_columns = [key for key in columns if result[key].null_count]
        if null_columns:
            raise CatalogSchemaError(f"nulls in Action128 frame rows: {path}; fields={null_columns}")
        if result.num_rows != episode["length"]:
            raise CatalogSchemaError(f"episode {episode['episode_index']}: metadata/data length mismatch")
        indexes = result["index"].to_numpy()
        if not np.array_equal(indexes, np.arange(start, end)):
            raise CatalogSchemaError("episode frame indexes must be ordered, contiguous and unique")
        if (
            "episode_index" in result.column_names
            and not pc.all(pc.equal(result["episode_index"], episode["episode_index"])).as_py()
        ):
            raise CatalogSchemaError("episode frame rows cross an episode boundary")
        if result.nbytes <= self.max_row_group_bytes:
            # Windows revisit the same episode. Retain its filtered frame rows
            # rather than a potentially GiB-sized group containing many other
            # episodes, once for every active source in every training rank.
            self.group = None
            self.group_key = None
            del table
            if largest_group_bytes >= 64 * 1024**2 or any(
                handle.metadata.row_group(i).num_rows >= 65536 for i in range(handle.num_row_groups)
            ):
                # Arrow's allocator can retain GiB of freed decode buffers.
                # Return unused pages after large reads, once per episode;
                # live episode tables and other live buffers remain valid.
                pa.default_memory_pool().release_unused()
            self.episode = result
            self.episode_key = episode_key
        return result

    def caption(self, path: Path, index: int):
        if not isinstance(index, (int, np.integer)) or isinstance(index, bool) or index < 0:
            raise CatalogSchemaError("caption_index must be a nonnegative integer")
        if self.pid != os.getpid():
            self._reset()
        key = str(path)
        if key not in self.offsets:
            positions = []
            with path.open("rb") as stream:
                while True:
                    offset = stream.tell()
                    if not stream.readline():
                        break
                    positions.append(offset)
            self.offsets[key] = np.asarray(positions, dtype=np.int64)
        self.offsets.move_to_end(key)
        while len(self.offsets) > self.capacity:
            self.offsets.popitem(last=False)
        if index >= len(self.offsets[key]):
            raise CatalogSchemaError(f"caption_index outside the published caption file: {path}")
        with path.open("rb") as stream:
            stream.seek(int(self.offsets[key][index]))
            return json.loads(stream.readline())
