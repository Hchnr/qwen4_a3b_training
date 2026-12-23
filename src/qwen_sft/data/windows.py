"""Direct Action128 parquet reads with separately aligned state and action arrays."""

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ._cosmos.episode_metadata_cache import load_episode_metadata
from ._cosmos.rows import BoundedRows
from .catalogs import Domain, Registry, SourceSpec, build_registry, resolve_path
from .errors import CatalogSchemaError

DURATION = 2.0


@dataclass(frozen=True)
class WindowKey:
    manifest_digest: str
    source_position: int
    episode_index: int
    window_index: int
    epoch: int

    def digest(self) -> str:
        payload = (
            self.manifest_digest, self.source_position, self.episode_index, self.window_index, self.epoch,
        )
        return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Drop:
    reason: str
    key: WindowKey
    details: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Window:
    key: WindowKey
    command: str
    embodiment: str
    domain: str
    hz: float
    state: np.ndarray | None
    state_mask: np.ndarray | None
    state_dt: float | None
    actions: np.ndarray
    dim_mask: np.ndarray
    control_mask: np.ndarray
    time_s: np.ndarray
    temporal: np.ndarray
    valid: np.ndarray
    loss_mask: np.ndarray
    norm_id: int
    spec_hash: str
    image: np.ndarray | None = None
    camera_valid: tuple[bool, ...] = ()
    layout: tuple = ()
    loader_meta: dict = field(default_factory=dict)


def apply_affine(values: np.ndarray, transform: dict) -> np.ndarray:
    mask = np.asarray(transform["normalization_mask"], dtype=np.bool_)
    scale = np.asarray(transform["scale"], dtype=np.float32)
    bias = np.asarray(transform["bias"], dtype=np.float32)
    result = values[..., mask] * scale[mask] + bias[mask]
    if transform.get("clip_policy") != "none":
        np.clip(result, transform["clip_min"], transform["clip_max"], out=result)
    values[..., mask] = result
    return values


def select_state(rows, t0: float, state_transform: dict) -> tuple:
    """Use the last timestamp at or before the boundary within float32 tolerance."""
    timestamps = rows["timestamp"].to_numpy()
    tolerance = max(1e-8, abs(t0) * np.finfo(np.float32).eps)
    index = int(np.searchsorted(timestamps, t0 + tolerance, side="right")) - 1
    if index < 0:
        return None, None, None
    observed_mask = rows["observation.state_mask"][index].as_py()
    observed_values = rows["observation.state"][index].as_py()
    if None in observed_mask or None in observed_values:
        raise CatalogSchemaError("null value in State128 observation")
    mask = np.asarray(observed_mask, dtype=np.bool_)
    if not mask.any():
        return None, None, None
    values = np.asarray(observed_values, dtype=np.float32)
    if values.shape != (128,) or mask.shape != (128,) or not np.isfinite(values[mask]).all():
        raise CatalogSchemaError("invalid current State128 observation")
    apply_affine(values, state_transform)
    values[~mask] = 0
    if not np.isfinite(values[mask]).all():
        raise CatalogSchemaError("non-finite transformed State128 observation")
    return values, mask, min(0.0, float(timestamps[index]) - t0)


def _array(column, dtype, width: int) -> np.ndarray:
    values = column.combine_chunks().flatten()
    if values.null_count:
        raise CatalogSchemaError("null value in Action128 vector")
    return values.to_numpy(zero_copy_only=False).astype(dtype, copy=False).reshape(-1, width)


def _action_window(rows, start: float, end: float, fps: float, domain: Domain, key: WindowKey):
    times = rows["timestamp"].to_numpy().astype(np.float64, copy=False)
    if not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise CatalogSchemaError("episode timestamps must be finite and strictly increasing")
    first, stop = np.searchsorted(times, [start - 1e-8, end - 1e-8])
    n = int(stop - first)
    if n == 0:
        return Drop("no_rows", key)
    steps = max(n, math.ceil(DURATION * fps - 1e-8))
    selected = rows.slice(int(first), n)
    action = np.zeros((steps, 128), dtype=np.float32)
    dim_mask = np.zeros_like(action, dtype=np.bool_)
    control_mask = np.zeros_like(dim_mask)
    valid = np.zeros(steps, dtype=np.bool_)
    action[:n] = _array(selected["action"], np.float32, 128)
    dim_mask[:n] = _array(selected["action_dim_mask"], np.bool_, 128)
    control_mask[:n] = _array(selected["action_control_mask"], np.bool_, 128)
    valid[:n] = selected["action_valid"].to_numpy()
    if (control_mask & ~dim_mask).any() or not np.isfinite(action).all():
        raise CatalogSchemaError("invalid Action128 values/control mask")
    temporal = np.arange(steps) < n
    loss_mask = temporal[:, None] & valid[:, None] & dim_mask
    if not loss_mask.any():
        reason = "no_valid_action_dimensions" if valid.any() else "all_action_invalid"
        return Drop(reason, key, {"rows": n})
    apply_affine(action, domain.action)
    action[~dim_mask] = 0
    if not np.isfinite(action[loss_mask]).all():
        raise CatalogSchemaError("non-finite supervised Action128 value")
    relative_times = np.empty(steps, dtype=np.float64)
    relative_times[:n] = times[first:stop]
    relative_times[n:] = relative_times[n - 1] + np.arange(1, steps - n + 1, dtype=np.float64) / fps
    relative_times -= start
    return action, dim_mask, control_mask, relative_times, temporal, valid, loss_mask


class WindowReader:
    """Build global IDs once and lazily open per-source metadata and episode files."""

    def __init__(
        self, sources: list[SourceSpec], registry: Registry | None = None, cache_dir: str | Path | None = None,
    ):
        self.sources = {spec.position: spec for spec in sources}
        self.registry = registry if registry is not None else build_registry(sources)
        self.cache_dir = cache_dir
        self._metadata = {}
        self._by_limits = {}
        self._media = None

    def metadata(self, spec: SourceSpec):
        if spec.position not in self._metadata:
            data = load_episode_metadata(spec.root, stride=DURATION, cache_dir=self.cache_dir)
            if not len(data.episodes):
                raise CatalogSchemaError(f"source {spec.identity} has no eligible training episodes")
            if (
                "indexed_jpeg_tar_v1" in data.summary["storages"]
                and "image_storage" not in self.registry.source_specs[spec.position]
            ):
                raise CatalogSchemaError(f"source {spec.identity}: indexed JPEG publication sidecars are missing")
            for name, embodiment in data.summary["domain_embodiments"]:
                if name not in self.registry.domains or embodiment != self.registry.domains[name].embodiment:
                    raise CatalogSchemaError(f"source {spec.identity}: inconsistent domain {name}/{embodiment}")
            data.counts.setflags(write=False)
            data.ends.setflags(write=False)
            self._metadata[spec.position] = data
        return self._metadata[spec.position]

    def fork(self) -> "WindowReader":
        """Create a worker reader pinned to the episode metadata already validated here."""
        worker = WindowReader(list(self.sources.values()), registry=self.registry, cache_dir=self.cache_dir)
        worker._metadata = self._metadata.copy()
        return worker

    def episodes(self, spec: SourceSpec):
        return self.metadata(spec).episodes

    def window_count(self, spec: SourceSpec) -> int:
        return int(self.metadata(spec).ends[-1])

    def episode_spans(self, spec: SourceSpec) -> tuple[tuple[int, int], ...]:
        data = self.metadata(spec)
        return tuple((int(end - count), int(count)) for end, count in zip(data.ends, data.counts, strict=True))

    def compact_episode_spans(self, spec: SourceSpec) -> np.ndarray:
        """Return one int64 row per episode with its first window and window count."""
        data = self.metadata(spec)
        spans = np.empty((len(data.counts), 2), dtype=np.int64)
        np.subtract(data.ends, data.counts, out=spans[:, 0])
        spans[:, 1] = data.counts
        spans.setflags(write=False)
        return spans

    def first_storage_episode(self, spec: SourceSpec, storage: str) -> tuple[int, int, dict]:
        """Return the first window index, exclusive end and episode for a media storage type."""
        import pyarrow.compute as pc

        data = self.metadata(spec)
        index = 0
        for chunk in data.episodes["video_views"].chunks:
            values = pc.struct_field(pc.list_flatten(chunk), "storage")
            match = pc.index(values, storage).as_py()
            if match >= 0:
                slot = index + pc.list_parent_indices(chunk)[match].as_py()
                return (
                    int(data.ends[slot] - data.counts[slot]),
                    int(data.ends[slot]),
                    data.episodes.slice(slot, 1).to_pylist()[0],
                )
            index += len(chunk)
        raise CatalogSchemaError(f"source {spec.identity} has no {storage} camera episode")

    def fetch(self, source_position: int, index: int, epoch: int, **options) -> Window | Drop:
        spec = self.sources[source_position]
        data = self.metadata(spec)
        if not 0 <= index < self.window_count(spec):
            raise IndexError(index)
        slot = int(np.searchsorted(data.ends, index, side="right"))
        episode = data.episodes.slice(slot, 1).to_pylist()[0]
        return self.read_window(spec, episode, index - int(data.ends[slot] - data.counts[slot]), epoch=epoch, **options)

    def read_window(
        self, spec: SourceSpec, episode: dict, window_index: int, *,
        epoch: int = 0, media_policy: str = "causal_first", augment: bool = False,
    ) -> Window | Drop:
        if media_policy not in {"causal_first", "legacy_first", "none"}:
            raise ValueError(f"unknown media policy {media_policy!r}")
        if episode["data_role"] != "training" or episode["training_eligible"] is not True:
            raise CatalogSchemaError("window request is outside the reproduction training filter")
        key = WindowKey(spec.manifest_digest, spec.position, episode["episode_index"], window_index, epoch)
        duration, fps = float(episode["duration_seconds"]), float(episode["fps"])
        if not math.isfinite(duration) or duration <= 0 or not math.isfinite(fps) or fps <= 0:
            raise CatalogSchemaError("episode duration and fps must be finite and positive")
        if not 0 <= window_index < math.ceil(duration / DURATION - 1e-9):
            raise IndexError(window_index)
        start = window_index * DURATION
        end = min(start + DURATION, duration)
        if spec.max_row_group_bytes not in self._by_limits:
            self._by_limits[spec.max_row_group_bytes] = BoundedRows(max_row_group_bytes=spec.max_row_group_bytes)
        reader = self._by_limits[spec.max_row_group_bytes]
        rows = reader.episode_rows(resolve_path(spec.root, episode["data_path"]), episode, use_state=True)
        domain = self.registry.domains[episode["action_domain"]]
        if episode["embodiment_name"] != domain.embodiment or episode["action_space"] != domain.action_space:
            raise CatalogSchemaError("episode action domain has inconsistent semantics")
        action = _action_window(rows, start, end, fps, domain, key)
        if isinstance(action, Drop):
            return action
        state, state_mask, state_dt = select_state(rows, start, domain.state)
        caption = reader.caption(resolve_path(spec.root, episode["caption_path"]), episode["caption_index"])
        command = caption.get("source_task_description")
        if not isinstance(command, str) or not command.strip():
            raise CatalogSchemaError("source task description is absent or empty")

        image = None
        camera_valid = layout = ()
        loader_meta = {"window_start_s": start, "window_end_s": end}
        if media_policy != "none":
            from .media import FirstFrameReader

            if self._media is None:
                self._media = FirstFrameReader()
            frame = self._media.decode_first_frame(spec, episode, rows, start, end=end, policy=media_policy)
            if not any(frame.valid):
                return Drop("no_camera_observation", key, {"views": frame.clocks})
            image, camera_valid, layout = frame.image, frame.valid, frame.layout
            loader_meta["views"] = frame.clocks
            if augment:
                image = self._media.augment(frame, spec, key)
        return Window(
            key=key,
            command=command,
            embodiment=domain.embodiment,
            domain=domain.name,
            hz=fps,
            state=state,
            state_mask=state_mask,
            state_dt=state_dt,
            actions=action[0],
            dim_mask=action[1],
            control_mask=action[2],
            time_s=action[3],
            temporal=action[4],
            valid=action[5],
            loss_mask=action[6],
            norm_id=domain.index,
            spec_hash=self.registry.spec_hash,
            image=image,
            camera_valid=camera_valid,
            layout=layout,
            loader_meta=loader_meta,
        )

    def close(self):
        if self._media is not None:
            self._media.close()
        for rows in self._by_limits.values():
            for reader in rows.handles.values():
                reader.close()
        self._by_limits.clear()
        self._metadata.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
